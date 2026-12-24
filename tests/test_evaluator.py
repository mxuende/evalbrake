"""Behaviour tests for evaluators, recorded outcomes and suite loading."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evalbrake.evaluator import build_evaluator, load_cases, recorded_evaluator
from evalbrake.models import Case, Outcome
from evalbrake.scorers import exact
from evalbrake.store import OutcomeCache, cache_key
from evalbrake.targets import Reply


class FakeTarget:
    fingerprint = "fake-target"

    def __init__(self, text: str = "ok", cost: float = 0.25, latency: float = 0.5) -> None:
        self.text = text
        self.cost = cost
        self.latency = latency
        self.calls = 0

    async def __call__(self, case: Case) -> Reply:
        self.calls += 1
        await asyncio.sleep(0)
        return Reply(self.text, cost_usd=self.cost, latency_s=self.latency)


def test_trials_mean_cost_latency_output_and_cache(tmp_path: Path) -> None:
    target = FakeTarget("ok", cost=0.25, latency=0.5)
    specs = {"accuracy": {"scorer": "exact"}}
    case = Case("1", "q", expected="ok")
    cache_path = tmp_path / "cache.sqlite"
    with OutcomeCache(cache_path) as cache:
        evaluate = build_evaluator(target, {"accuracy": exact()}, specs, 2, cache)
        first = asyncio.run(evaluate(case))
        assert first.scores == {"accuracy": 1.0}
        assert first.cost_usd == pytest.approx(0.5)
        assert first.latency_s == 0.5
        assert first.output == "ok"
        assert first.cached is False
        assert target.calls == 2

        second = asyncio.run(evaluate(case))
        assert second.cached is True
        assert second.cost_usd == 0.0
        assert second.scores == {"accuracy": 1.0}
        assert target.calls == 2


def test_partial_cache_cost_counts_only_uncached(tmp_path: Path) -> None:
    target = FakeTarget("ok", cost=0.25, latency=0.5)
    specs = {"accuracy": {"scorer": "exact"}}
    case = Case("1", "q", expected="ok")
    with OutcomeCache(tmp_path / "cache.sqlite") as cache:
        key0 = cache_key(target.fingerprint, specs, case, 0)
        cache.put(
            key0,
            Outcome(
                {"accuracy": 0.0},
                output="cached",
                cost_usd=99.0,
                latency_s=3.0,
                cached=False,
            ),
        )
        evaluate = build_evaluator(target, {"accuracy": exact()}, specs, 2, cache)
        result = asyncio.run(evaluate(case))
    assert result.cached is False
    assert result.cost_usd == pytest.approx(0.25)
    assert result.scores == {"accuracy": 0.5}
    assert result.output == "cached"
    assert result.latency_s == 3.0
    assert target.calls == 1


def test_recorded_evaluator(tmp_path: Path) -> None:
    path = tmp_path / "recorded.jsonl"
    path.write_text(
        json.dumps({"id": 1, "scores": {"accuracy": 0.5}, "cost_usd": 0.1, "output": "hi"}) + "\n",
        encoding="utf-8",
    )
    evaluate = recorded_evaluator(path)
    outcome = asyncio.run(evaluate(Case("1", "q")))
    assert outcome.scores == {"accuracy": 0.5}
    assert outcome.cost_usd == 0.1
    assert outcome.output == "hi"
    assert outcome.cached is True
    with pytest.raises(KeyError, match=r"missing.*recorded.jsonl"):
        asyncio.run(evaluate(Case("missing", "q")))


def test_recorded_duplicate_ids_raise(tmp_path: Path) -> None:
    path = tmp_path / "recorded.jsonl"
    path.write_text(
        '{"id": "1", "scores": {"a": 1}}\n{"id": 1, "scores": {"a": 0}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        recorded_evaluator(path)


def test_load_cases(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": 1, "input": "a", "expected": "A"}\n'
        "\n"
        '{"id": "two", "input": {"x": 2}, "meta": {"k": "v"}}\n',
        encoding="utf-8",
    )
    cases = load_cases(path)
    assert [c.id for c in cases] == ["1", "two"]
    assert cases[0].expected == "A"
    assert cases[1].meta == {"k": "v"}


def test_load_cases_errors_name_file_and_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1", "input": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        load_cases(bad)
    duplicate = tmp_path / "dupes.jsonl"
    duplicate.write_text('{"id": 1, "input": "a"}\n{"id": "1", "input": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"dupes\.jsonl:2.*duplicate"):
        load_cases(duplicate)


def test_jsonl_strings_may_contain_unicode_line_separators(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    path.write_text('{"id": 1, "input": "a\u2028b"}\n', encoding="utf-8")
    assert load_cases(path)[0].input == "a\u2028b"
