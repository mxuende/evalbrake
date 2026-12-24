"""Turn targets, scorers, trials and a cache into an Evaluate function."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .models import Case, Evaluate, Outcome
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
) -> Evaluate:
    """Evaluate one case over ``trials`` concurrent runs, averaging its scores."""
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not scorers:
        raise ValueError("at least one scorer is required")

    async def run_trial(case: Case, index: int) -> Outcome:
        key = cache_key(target.fingerprint, scorer_specs, case, index)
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


def _rows(path: Path) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (location, id, row) for each JSONL line, rejecting malformed or repeated ids."""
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
        if case_id in seen:
            raise ValueError(f"{where}: duplicate id {case_id!r}")
        seen.add(case_id)
        yield where, case_id, row


def load_recorded(path: str | Path) -> dict[str, Outcome]:
    """Load outcomes recorded earlier, keyed by case id."""
    outcomes: dict[str, Outcome] = {}
    for where, case_id, row in _rows(Path(path)):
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
        outcomes[case_id] = Outcome(
            {name: float(value) for name, value in scores.items()}, output, float(cost), cached=True
        )
    return outcomes


def recorded_evaluator(path: str | Path) -> Evaluate:
    """Serve outcomes from a recorded JSONL file, keyed by case id."""
    file_path = Path(path)
    outcomes = load_recorded(file_path)

    async def evaluate(case: Case) -> Outcome:
        try:
            return outcomes[case.id]
        except KeyError:
            raise KeyError(f"case {case.id!r} not found in recorded file {file_path}") from None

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


__all__ = ["build_evaluator", "load_cases", "load_recorded", "recorded_evaluator"]
