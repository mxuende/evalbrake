"""The statistical guarantee, checked exactly where possible instead of by simulation."""

import math
from itertools import combinations_with_replacement, permutations

import numpy as np
import pytest

from evalbrake.stats.betting import WealthProcess

ALPHA = 0.2


def ever_crosses(scores: tuple[float, ...], m: float, n: int | None) -> tuple[bool, bool]:
    """Does the evidence ever claim "mean above m" / "mean below m"?"""
    w = WealthProcess(m, n)
    up = down = False
    for x in scores:
        w.update(x)
        up |= bool(w.log_up()[0] >= math.log(1 / ALPHA))
        down |= bool(w.log_down()[0] >= math.log(1 / ALPHA))
    return up, down


@pytest.mark.parametrize("suite", list(combinations_with_replacement((0.0, 0.5, 1.0), 6)))
def test_exact_error_rate_over_every_ordering(suite: tuple[float, ...]) -> None:
    """For each possible 6-case suite, enumerate all 720 shuffles.

    With m equal to the true mean both claims are false, so neither may be made, at any
    time, in more than an alpha share of the orderings.
    """
    claims = [ever_crosses(order, float(np.mean(suite)), 6) for order in permutations(suite)]
    assert np.mean([up for up, _ in claims]) <= ALPHA
    assert np.mean([down for _, down in claims]) <= ALPHA


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
def test_expected_wealth_is_one_under_the_null(p: float) -> None:
    """The martingale property itself, by exact enumeration of 8 Bernoulli draws."""
    up = down = 0.0
    for bits in range(2**8):
        draws = [float(bits >> i & 1) for i in range(8)]
        w = WealthProcess(p, None)
        for x in draws:
            w.update(x)
        weight = math.prod(p if x else 1 - p for x in draws)
        up += weight * math.exp(w.log_up()[0])
        down += weight * math.exp(w.log_down()[0])
    assert up == pytest.approx(1)
    assert down == pytest.approx(1)


def test_suite_mode_knows_when_the_rest_cannot_matter() -> None:
    w = WealthProcess(0.5, 10)
    for _ in range(5):
        w.update(1.0)
    assert math.isfinite(w.log_up()[0])  # five zeros could still follow: mean exactly 0.5
    w.update(1.0)
    assert w.log_up()[0] == math.inf  # six ones of ten: above 0.5 whatever happens next


def test_suite_mode_beats_population_mode_on_the_same_data() -> None:
    rng = np.random.default_rng(0)
    scores = rng.permutation([1.0] * 65 + [0.0] * 35)[:80]
    suite, population = WealthProcess(0.5, 100), WealthProcess(0.5, None)
    for x in scores:
        suite.update(x)
        population.update(x)
    assert suite.log_up()[0] > population.log_up()[0]


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan])
def test_scores_outside_the_unit_interval_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        WealthProcess(0.5, None).update(bad)


def test_more_scores_than_cases_is_an_error() -> None:
    w = WealthProcess(0.5, 1)
    w.update(1.0)
    with pytest.raises(ValueError, match="more scores"):
        w.update(1.0)
