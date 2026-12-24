import asyncio
import random

import pytest

from evalbrake import Case, CaseError, Gate, Metric, Outcome, Verdict, run_gate


def suite(n: int) -> list[Case]:
    return [Case(str(i), i) for i in range(n)]


async def always_right(case: Case) -> Outcome:
    return Outcome({"acc": 1.0}, cached=True)


def go(cases, baseline, candidate, margin=0.02, **kwargs):
    gate = Gate([Metric("acc", margin)], len(cases))
    return asyncio.run(run_gate(cases, baseline, candidate, gate, **kwargs))


def test_commits_in_shuffled_order_even_when_completion_order_differs() -> None:
    finished: list[str] = []

    async def jittery(case: Case) -> Outcome:
        await asyncio.sleep(random.Random(case.id).random() / 100)
        finished.append(case.id)
        return Outcome({"acc": 1.0})

    cases = suite(40)
    result = go(cases, always_right, jittery, margin=0.0, seed=7, concurrency=8)
    expected = [c.id for c in cases]
    random.Random(7).shuffle(expected)
    committed = [p.case.id for p in result.committed]
    assert committed == expected[: len(committed)]
    assert finished[: len(committed)] != committed  # otherwise this test proves nothing


def test_bias_that_completion_order_would_cause() -> None:
    """Fast cases all improve and slow ones all regress: the full suite is a clear FAIL.

    Taking results as they finish would see 60 straight wins and PASS.
    """

    async def candidate(case: Case) -> Outcome:
        fast = case.input < 60
        await asyncio.sleep(0 if fast else 0.03)
        return Outcome({"acc": float(fast)})

    async def baseline(case: Case) -> Outcome:
        return Outcome({"acc": float(case.input >= 60)}, cached=True)

    wrong = 0
    for seed in range(10):
        result = go(suite(200), baseline, candidate, seed=seed, concurrency=200)
        wrong += result.verdict is not Verdict.FAIL
    assert wrong <= 2


def test_stops_dispatching_and_cancels_once_decided() -> None:
    cancelled = 0

    async def broken(case: Case) -> Outcome:
        nonlocal cancelled
        try:
            await asyncio.sleep(0.001 * (1 + case.input % 3))
        except asyncio.CancelledError:
            cancelled += 1
            raise
        return Outcome({"acc": 0.0}, cost_usd=1.0)

    result = go(suite(500), always_right, broken, concurrency=4, lookahead=8)
    used = len(result.committed)
    assert result.verdict is Verdict.FAIL
    assert result.stop_reason == "verdict proven"
    assert result.dispatched <= used + 7
    assert cancelled > 0
    assert used <= result.cost_usd <= result.dispatched
    assert result.cost_usd == used + result.discarded_cost_usd


def test_concurrency_limit_is_respected() -> None:
    running = peak = 0

    async def candidate(case: Case) -> Outcome:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.001)
        running -= 1
        return Outcome({"acc": 1.0})

    go(suite(60), always_right, candidate, concurrency=5, lookahead=20)
    assert peak == 5


def test_an_evaluation_error_aborts_with_the_case_id() -> None:
    async def flaky(case: Case) -> Outcome:
        if case.id == "3":
            raise TimeoutError("upstream gave up")
        return Outcome({"acc": 1.0})

    with pytest.raises(CaseError, match=r"case '3'.*upstream gave up"):
        go(suite(5), always_right, flaky, margin=0.0)


def test_budget_ends_inconclusive_with_a_valid_interval() -> None:
    async def fine(case: Case) -> Outcome:
        return Outcome({"acc": 1.0}, cost_usd=0.5)

    result = go(suite(300), always_right, fine, budget_usd=5.0, concurrency=2)
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "budget" in result.stop_reason
    assert 5.0 <= result.cost_usd <= 5.0 + 0.5 * 4


def test_cached_outcomes_cost_nothing() -> None:
    async def cached(case: Case) -> Outcome:
        return Outcome({"acc": 1.0}, cost_usd=9.0, cached=True)

    assert go(suite(30), cached, cached).cost_usd == 0


def test_each_run_gets_a_fresh_recorded_seed() -> None:
    seeds = {go(suite(5), always_right, always_right).seed for _ in range(5)}
    assert len(seeds) == 5


@pytest.mark.parametrize(
    ("cases", "kwargs", "message"),
    [
        ([Case("a", 1), Case("a", 2)], {}, "unique"),
        (suite(3), {"concurrency": 0}, "concurrency"),
        (suite(3), {"concurrency": 4, "lookahead": 2}, "lookahead"),
    ],
)
def test_invalid_runs_are_rejected(cases, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        go(cases, always_right, always_right, **kwargs)
