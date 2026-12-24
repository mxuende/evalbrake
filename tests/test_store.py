"""Behaviour tests for the SQLite outcome cache."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from evalbrake.models import Case, Outcome
from evalbrake.store import OutcomeCache, cache_key


def test_round_trip_marks_cached(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "cache.sqlite"
    with OutcomeCache(path) as cache:
        assert cache.get("missing") is None
        cache.put(
            "k",
            Outcome({"accuracy": 1.0}, output="yes", cost_usd=0.5, latency_s=1.2, cached=False),
        )
        got = cache.get("k")
    assert got is not None
    assert got.scores == {"accuracy": 1.0}
    assert got.output == "yes"
    assert got.cost_usd == 0.5
    assert got.latency_s == 1.2
    assert got.cached is True


def test_corrupt_and_unknown_rows_are_misses(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite"
    with OutcomeCache(path) as cache:
        cache.put("k", Outcome({"a": 1.0}))
        conn = sqlite3.connect(path)
        conn.execute("UPDATE outcomes SET payload = 'not json' WHERE key = 'k'")
        conn.execute(
            "INSERT INTO outcomes (key, payload) VALUES (?, ?)",
            ("unknown", '{"version": 999, "scores": {}}'),
        )
        conn.commit()
        conn.close()
        assert cache.get("k") is None
        assert cache.get("unknown") is None


def test_cache_key_covers_all_inputs() -> None:
    case = Case("1", {"q": "x"}, expected="a", meta={"m": 1})
    base = cache_key("fp", {"accuracy": {"scorer": "exact"}}, case, 0)
    assert base == cache_key("fp", {"accuracy": {"scorer": "exact"}}, case, 0)
    assert base != cache_key("other", {"accuracy": {"scorer": "exact"}}, case, 0)
    assert base != cache_key("fp", {"accuracy": {"scorer": "numeric"}}, case, 0)
    assert base != cache_key("fp", {"accuracy": {"scorer": "exact"}}, case, 1)
    assert base != cache_key(
        "fp", {"accuracy": {"scorer": "exact"}}, Case("1", {"q": "y"}, "a", {"m": 1}), 0
    )
    assert base != cache_key(
        "fp", {"accuracy": {"scorer": "exact"}}, Case("1", {"q": "x"}, "b", {"m": 1}), 0
    )
    assert base != cache_key(
        "fp", {"accuracy": {"scorer": "exact"}}, Case("1", {"q": "x"}, "a", {"m": 2}), 0
    )
