"""Turn targets, scorers, trials and a cache into an Evaluate function."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .models import Case, Evaluate, Outcome
from .runner import RunsExhausted
from .scorers import Scorer
from .store import OutcomeCache, cache_key
from .targets import Target


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def build_evaluator(
    target: Target,
    scorers: Mapping[str, Scorer],
    scorer_specs: Any,
    trials: int,
    cache: OutcomeCache | None,
    scope: str | None = None,
) -> Evaluate:
    """Evaluate one case over ``trials`` concurrent runs, averaging its scores.

    ``scope`` keeps reruns apart in the cache, see :func:`evalbrake.store.rerun_scope`.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not scorers:
        raise ValueError("at least one scorer is required")

    async def run_trial(case: Case, index: int) -> Outcome:
        key = cache_key(target.fingerprint, scorer_specs, case, index, scope)
        if cache is not None:
            hit = cache.get(key)
            if hit is not None:
                return hit
        reply = await target(case)
        scores = {name: float(scorer(reply.text, case)) for name, scorer in scorers.items()}
        outcome = Outcome(
            scores=scores,
            output=reply.text,
            cost_usd=reply.cost_usd,
            latency_s=reply.latency_s,
            cached=False,
        )
        if cache is not None:
            cache.put(key, outcome)
        return outcome

    async def evaluate(case: Case) -> Outcome:
        async with asyncio.TaskGroup() as group:
            running = [group.create_task(run_trial(case, i)) for i in range(trials)]
        outcomes = [task.result() for task in running]
        count = len(outcomes)
        return Outcome(
            scores={name: sum(o.scores[name] for o in outcomes) / count for name in scorers},
            output=outcomes[0].output,
            cost_usd=sum(o.cost_usd for o in outcomes if not o.cached),
            latency_s=max(o.latency_s for o in outcomes),
            cached=all(o.cached for o in outcomes),
        )

    return evaluate


def _rows(
    path: Path, repeats: bool = False, hint: str = ""
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (location, id, row) for each JSONL line, rejecting malformed ids.

    Repeated ids are rejected too, unless ``repeats`` says they are several runs.
    """
    seen: set[str] = set()
    # Not splitlines(): JSON strings may contain U+2028, which it treats as a line break.
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected a JSON object")
        if "id" not in row:
            raise ValueError(f"{where}: missing 'id'")
        if isinstance(row["id"], bool) or not isinstance(row["id"], str | int):
            raise ValueError(f"{where}: id must be a string or integer")
        case_id = str(row["id"])
        if case_id in seen and not repeats:
            raise ValueError(f"{where}: duplicate id {case_id!r}{hint}")
        seen.add(case_id)
        yield where, case_id, row


def load_recorded(path: str | Path) -> dict[str, Outcome]:
    """Load outcomes recorded earlier, one per case, keyed by case id."""
    return {case_id: runs[0] for case_id, runs in _recorded(path, repeats=False).items()}


def load_recorded_runs(path: str | Path) -> dict[str, list[Outcome]]:
    """Load recorded outcomes with any number of lines (runs) per case, in file order."""
    return _recorded(path, repeats=True)


def _recorded(path: str | Path, repeats: bool) -> dict[str, list[Outcome]]:
    outcomes: dict[str, list[Outcome]] = {}
    hint = " (several runs per case need the estimand 'reruns')"
    for where, case_id, row in _rows(Path(path), repeats, hint):
        scores = row.get("scores")
        if not isinstance(scores, dict):
            raise ValueError(f"{where}: 'scores' must be an object")
        for name, value in scores.items():
            if not _is_number(value):
                raise ValueError(f"{where}: score {name!r} must be a finite number")
        cost, output = row.get("cost_usd", 0.0), row.get("output")
        if not _is_number(cost):
            raise ValueError(f"{where}: 'cost_usd' must be a finite number")
        if output is not None and not isinstance(output, str):
            raise ValueError(f"{where}: 'output' must be a string or null")
        clean = {name: float(value) for name, value in scores.items()}
        outcome = Outcome(clean, output, float(cost), cached=True)
        outcomes.setdefault(case_id, []).append(outcome)
    return outcomes


def recorded_evaluator(path: str | Path, reruns: bool = False) -> Evaluate:
    """Serve outcomes from a recorded JSONL file, keyed by case id.

    With ``reruns``, a file may hold several runs per case. The k-th draw of a case gets its
    k-th run, so no run is used twice, and drawing a case too often raises RunsExhausted.
    """
    file_path = Path(path)
    recorded = _recorded(file_path, repeats=reruns)

    async def evaluate(case: Case) -> Outcome:
        if case.id not in recorded:
            raise KeyError(f"case {case.id!r} not found in recorded file {file_path}")
        runs, index = recorded[case.id], case.run or 0
        if index >= len(runs):
            raise RunsExhausted(f"all {len(runs)} recorded runs of case {case.id!r} are used")
        return runs[index]

    return evaluate


def load_cases(path: str | Path) -> list[Case]:
    """Load a JSONL suite, reporting the file and line of any problem."""
    cases = []
    for where, case_id, row in _rows(Path(path)):
        if "input" not in row:
            raise ValueError(f"{where}: missing 'input'")
        meta = row.get("meta") or {}
        if not isinstance(meta, dict):
            raise ValueError(f"{where}: 'meta' must be an object")
        cases.append(Case(case_id, row["input"], row.get("expected"), meta))
    return cases


__all__ = [
    "build_evaluator",
    "load_cases",
    "load_recorded",
    "load_recorded_runs",
    "recorded_evaluator",
]
