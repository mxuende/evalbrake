"""Command line: ``evalbrake run`` and ``evalbrake replay``.

Exit codes: 0 pass, 1 fail, 2 inconclusive, 3 anything that prevented a verdict. A crash
must never look like a regression, so nothing else may exit with 1.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import secrets
import sys
import traceback
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Any, TextIO

from .config import SideConfig, load_config
from .evaluator import (
    build_evaluator,
    load_cases,
    load_recorded,
    load_recorded_runs,
    recorded_evaluator,
)
from .gate import ESTIMANDS, Gate, Metric, Verdict
from .models import Case, Evaluate
from .report import to_dict, to_markdown, write_reports
from .runner import CaseError, PairedOutcome, run_gate
from .scorers import Scorer
from .store import OutcomeCache, rerun_scope


def _force_utf8(stream: TextIO) -> None:
    if sys.platform == "win32" and isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8", errors="replace")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalbrake")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="compare two systems, stopping once the verdict is proven"
    )
    run.add_argument("config")
    run.add_argument("--out", default=None, help="write report.json and report.md here")
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--quiet", action="store_true")
    replay = commands.add_parser(
        "replay", help="show where a finished comparison would have stopped"
    )
    replay.add_argument("baseline", help='JSONL of {"id", "scores": {metric: 0..1}, "cost_usd"?}')
    replay.add_argument("candidate")
    replay.add_argument("--metric", action="append", required=True, metavar="NAME[:MARGIN]")
    replay.add_argument("--alpha", type=float, default=0.05)
    replay.add_argument("--estimand", default="suite", choices=ESTIMANDS)
    replay.add_argument(
        "--max-pairs", type=int, default=None, help="with --estimand reruns: most draws to use"
    )
    replay.add_argument("--seed", type=int, default=None)
    replay.add_argument("--out", default=None, help="write report.json and report.md here")
    return parser


class _Progress:
    def __init__(self, total: int, quiet: bool) -> None:
        self.total = total
        self.quiet = quiet
        self.tty = sys.stderr.isatty()
        self.n = 0
        self.next_percent = 10

    def on_commit(self, _paired: PairedOutcome) -> None:
        self.n += 1
        if self.quiet:
            return
        if self.tty:
            print(f"\rEvaluated {self.n}/{self.total}", end="", file=sys.stderr, flush=True)
            return
        percent = 100 * self.n / self.total if self.total else 100
        if percent >= self.next_percent:
            print(f"Evaluated {self.n}/{self.total}", file=sys.stderr, flush=True)
            while self.next_percent <= percent:
                self.next_percent += 10

    def finish(self) -> None:
        if self.tty and not self.quiet and self.n:
            print(file=sys.stderr)


_EXIT = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}


def _evaluator(
    side: SideConfig,
    scorers: Mapping[str, Scorer],
    specs: Mapping[str, Any],
    trials: int,
    cache: OutcomeCache | None,
    scope: str | None,
) -> Evaluate:
    if side.type == "recorded":
        if side.recorded_path is None:
            raise ValueError("recorded side has no path")
        return recorded_evaluator(side.recorded_path, reruns=scope is not None)
    if side.target is None:
        raise ValueError(f"side of type {side.type!r} has no target")
    return build_evaluator(side.target, scorers, specs, trials, cache, scope)


def _emit(report: dict[str, Any], out: str | None) -> None:
    markdown = to_markdown(report)
    print(markdown, end="")
    if out is not None:
        write_reports(report, out)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)


def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cases = load_cases(config.suite)
    metrics = [Metric(metric.name, metric.margin) for metric in config.metrics.values()]
    gate = Gate(
        metrics,
        len(cases),
        alpha=config.gate.alpha,
        estimand=config.gate.estimand,
        max_pairs=config.run.max_pairs,
    )
    seed = args.seed if args.seed is not None else config.run.seed
    if seed is None:
        seed = secrets.randbits(32)
    reruns = gate.estimand == "reruns"
    scopes = {s: rerun_scope(seed, s, cases) if reruns else None for s in ("baseline", "candidate")}
    scorers = {name: metric.scorer for name, metric in config.metrics.items()}
    specs = {name: metric.spec for name, metric in config.metrics.items()}
    progress = _Progress(gate.limit, quiet=args.quiet)
    try:
        with ExitStack() as stack:
            cache: OutcomeCache | None = None
            if config.run.cache is not None:
                cache = stack.enter_context(OutcomeCache(config.run.cache))
            trials = config.run.trials
            baseline, candidate = (
                _evaluator(side, scorers, specs, trials, cache, scopes[name])
                for name, side in (("baseline", config.baseline), ("candidate", config.candidate))
            )
            result = asyncio.run(
                run_gate(
                    cases,
                    baseline,
                    candidate,
                    gate,
                    concurrency=config.run.concurrency,
                    lookahead=config.run.lookahead,
                    seed=seed,
                    budget_usd=config.run.budget_usd,
                    on_commit=progress.on_commit,
                )
            )
    finally:
        progress.finish()
    _emit(to_dict(result, gate), args.out)
    return _EXIT[result.verdict]


def _parse_metric(text: str) -> Metric:
    name, sep, margin_text = text.partition(":")
    if not name:
        raise ValueError(f"invalid metric {text!r}")
    if sep:
        try:
            margin = float(margin_text)
        except ValueError:
            raise ValueError(f"invalid margin in metric {text!r}") from None
    else:
        margin = 0.02
    return Metric(name, margin)


def _replay(args: argparse.Namespace) -> int:
    metrics = [_parse_metric(text) for text in args.metric]
    reruns = args.estimand == "reruns"
    load = load_recorded_runs if reruns else load_recorded
    ids = [set(load(path)) for path in (args.baseline, args.candidate)]
    if ids[0] != ids[1]:
        unmatched = sorted(ids[0] ^ ids[1])
        shown = ", ".join(unmatched[:5])
        raise ValueError(f"{len(unmatched)} case ids appear in only one file: {shown}")
    cases = [Case(case_id, None) for case_id in sorted(ids[0])]
    gate = Gate(
        metrics, len(cases), alpha=args.alpha, estimand=args.estimand, max_pairs=args.max_pairs
    )
    result = asyncio.run(
        run_gate(
            cases,
            recorded_evaluator(args.baseline, reruns),
            recorded_evaluator(args.candidate, reruns),
            gate,
            seed=args.seed,
        )
    )
    _emit(to_dict(result, gate), args.out)
    return _EXIT[result.verdict]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return an exit code instead of raising."""
    _force_utf8(sys.stdout)
    _force_utf8(sys.stderr)
    try:
        args = _parser().parse_args(argv)
    except SystemExit as stop:  # argparse exits with 2, which means inconclusive here
        return 3 if stop.code else 0
    try:
        return _run(args) if args.command == "run" else _replay(args)
    except (CaseError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
    except Exception:
        traceback.print_exc()
    return 3
