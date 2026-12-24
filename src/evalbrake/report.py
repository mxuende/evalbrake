"""Render a finished run as JSON for machines and Markdown for pull requests."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import __version__
from .gate import Gate
from .models import Outcome
from .runner import RunResult

_MAX_OUTPUT = 2000
_MAX_LISTED = 10


def to_dict(result: RunResult, gate: Gate) -> dict[str, Any]:
    """Everything needed to audit or reproduce the verdict, as plain JSON types."""
    metrics = []
    for m in gate.metrics:
        state = {k: _finite(v) for k, v in asdict(m.state()).items()}
        metrics.append({**state, "verdict": m.verdict.value, "trace": [list(t) for t in m.trace]})
    return {
        "version": __version__,
        "verdict": result.verdict.value,
        "stop_reason": result.stop_reason,
        "suite_size": result.suite_size,
        "cases_used": len(result.committed),
        "cases_started": result.dispatched,
        "cost_usd": result.cost_usd,
        "discarded_cost_usd": result.discarded_cost_usd,
        "elapsed_s": result.elapsed_s,
        "seed": result.seed,
        "alpha": gate.alpha,
        "estimand": gate.estimand,
        "metrics": metrics,
        "cases": [
            {
                "id": p.case.id,
                "baseline": _outcome(p.baseline),
                "candidate": _outcome(p.candidate),
            }
            for p in result.committed
        ],
    }


def to_markdown(report: Mapping[str, Any]) -> str:
    """A short summary that fits in a pull request comment."""
    metrics = report["metrics"]
    confidence = (
        f"{100 * (1 - 2 * report['alpha']):g}% interval" if len(metrics) == 1 else "Interval"
    )
    lines = [
        f"### evalbrake: {report['verdict'].upper()}",
        "",
        f"| Metric | Baseline | Candidate | Difference | {confidence} | Allowed drop | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        lines.append(
            f"| {_escape(m['name'])} | {_pct(m['baseline_mean'])} | {_pct(m['candidate_mean'])} "
            f"| {_points(m['diff'])} | {_points(m['ci_low'])} to {_points(m['ci_high'])} "
            f"| {100 * m['margin']:g} pts | {m['verdict']} |"
        )
    used, size = report["cases_used"], report["suite_size"]
    lines += [
        "",
        f"Used {used} of {size} cases ({(size - used) / size:.0%} skipped), "
        f"${report['cost_usd']:.2f} spent. Stopped: {report['stop_reason']}. "
        f"Seed {report['seed']}.",
    ]
    for m in metrics:
        name = m["name"]
        delta = {
            c["id"]: c["candidate"]["scores"][name] - c["baseline"]["scores"][name]
            for c in report["cases"]
        }
        worse = [i for i, d in delta.items() if d < 0]
        better = [i for i, d in delta.items() if d > 0]
        lines += [
            "",
            f"**{_escape(name)}**: worse on {_listing(worse)}; better on {_listing(better)}",
        ]
    return "\n".join(lines) + "\n"


def write_reports(report: Mapping[str, Any], out_dir: str | Path) -> None:
    """Write report.json and report.md into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    (out / "report.json").write_text(body + "\n", encoding="utf-8")
    (out / "report.md").write_text(to_markdown(report), encoding="utf-8")


def _finite(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _outcome(o: Outcome) -> dict[str, Any]:
    output = None if o.output is None else o.output[:_MAX_OUTPUT]
    return {"scores": dict(o.scores), "output": output, "cost_usd": o.cost_usd, "cached": o.cached}


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:+.1f}"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\r", " ").replace("\n", " ")


def _listing(ids: list[str]) -> str:
    if not ids:
        return "0"
    shown = ", ".join(f"`{_escape(i)}`" for i in ids[:_MAX_LISTED])
    return f"{len(ids)} ({shown}{', ...' if len(ids) > _MAX_LISTED else ''})"
