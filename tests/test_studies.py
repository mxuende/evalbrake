"""The study's fast replay must be the same procedure as the production gate."""

import sys
from pathlib import Path

import numpy as np
import pytest

from evalbrake import Gate, Metric, Verdict

sys.path.insert(0, str(Path(__file__).parents[1] / "studies"))
from engine import bet, completion_order


@pytest.mark.parametrize("finite", [True, False])
@pytest.mark.parametrize("margin", [0.0, 0.02, 0.05])
def test_fast_replay_matches_the_gate(finite: bool, margin: float) -> None:
    rng = np.random.default_rng(5)
    rows = []
    for shift in np.linspace(-0.15, 0.15, 12):  # clear regressions through clear wins
        p = np.array([0.1 - min(shift, 0), 0.0, 0.1 + max(shift, 0)])
        p[1] = 1 - p.sum()
        rows.append(rng.choice([-1, 0, 1], size=500, p=p))
    fast = bet(np.array(rows), np.array(margin), finite=finite)
    for i, diffs in enumerate(rows):
        gate = Gate([Metric("m", margin)], 500, estimand="suite" if finite else "population")
        while gate.verdict is Verdict.RUNNING:
            d = float(diffs[gate.n])
            gate.observe({"m": max(-d, 0.0)}, {"m": max(d, 0.0)})
        assert gate.n == fast.n[i]
        assert (gate.verdict is Verdict.PASS) == fast.passed[i]
        assert (gate.verdict is Verdict.FAIL) == fast.failed[i]


def test_completion_order_of_a_worker_pool() -> None:
    assert completion_order(np.array([5, 1, 1, 1]), workers=2).tolist() == [1, 2, 3, 0]
    assert completion_order(np.array([5, 1, 3]), workers=1).tolist() == [0, 1, 2]
