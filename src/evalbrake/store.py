"""SQLite cache of per-trial outcomes, keyed by everything that determines them."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from .models import Case, Outcome

_VERSION = 1


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def cache_key(
    target_fingerprint: str,
    scorer_specs: Any,
    case: Case,
    trial: int,
    scope: str | None = None,
) -> str:
    """Hash the target, scorers, case and trial into one cache key.

    ``scope`` ties the outcome to one side of one comparison and to one draw of the case,
    see :func:`rerun_scope`.
    """
    material: list[Any] = [target_fingerprint, scorer_specs, _content(case), trial]
    if scope is not None:
        if case.run is None:
            raise ValueError("a scoped cache key needs a case drawn by the runner")
        material += [scope, case.run]
    return hashlib.sha256(_canonical(material).encode("utf-8")).hexdigest()


def rerun_scope(seed: int, side: str, cases: Sequence[Case]) -> str:
    """Name one side of one "reruns" comparison.

    Reruns are only informative if they are new. Within this scope an interrupted or
    undecided comparison continues where it stopped, because the same seed repeats the same
    draws. Any other seed, side or suite shares nothing with it. The side matters even when
    both systems are identical: a result must never be compared with itself.
    """
    suite = hashlib.sha256(_canonical([_content(c) for c in cases]).encode("utf-8")).hexdigest()
    return f"reruns:{seed}:{side}:{suite}"


def _content(case: Case) -> list[Any]:
    return [case.id, case.input, case.expected, case.meta]


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


class OutcomeCache:
    """A small persistent cache so reruns only pay for new cases."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS outcomes (key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> Outcome | None:
        try:
            row = self._conn.execute(
                "SELECT payload FROM outcomes WHERE key = ?", (key,)
            ).fetchone()
        except sqlite3.Error:
            return None
        if row is None:
            return None
        try:
            data = json.loads(row[0])
        except (json.JSONDecodeError, TypeError):
            return None
        return _decode(data)

    def put(self, key: str, outcome: Outcome) -> None:
        payload = json.dumps(
            {
                "version": _VERSION,
                "scores": outcome.scores,
                "output": outcome.output,
                "cost_usd": outcome.cost_usd,
                "latency_s": outcome.latency_s,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO outcomes (key, payload) VALUES (?, ?)", (key, payload)
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> OutcomeCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _decode(data: Any) -> Outcome | None:
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        return None
    scores = data.get("scores")
    if not isinstance(scores, dict):
        return None
    clean_scores: dict[str, float] = {}
    for name, value in scores.items():
        if not isinstance(name, str) or not _is_number(value):
            return None
        clean_scores[name] = float(value)
    output = data.get("output")
    if output is not None and not isinstance(output, str):
        return None
    cost = data.get("cost_usd", 0.0)
    latency = data.get("latency_s", 0.0)
    if not _is_number(cost) or not _is_number(latency):
        return None
    return Outcome(
        scores=clean_scores,
        output=output,
        cost_usd=float(cost),
        latency_s=float(latency),
        cached=True,
    )


__all__ = ["OutcomeCache", "cache_key", "rerun_scope"]
