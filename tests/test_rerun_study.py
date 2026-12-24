"""Tests for the rerun study and its independent crosscheck."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from evalbrake import Gate, Metric, Verdict
from evalbrake.gate import MetricGate
from evalbrake.stats.betting import STAKES

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load(ROOT / "reruns" / "study.py", "_rerun_study_for_tests")
crosscheck = _load(ROOT / "reruns" / "crosscheck.py", "_rerun_crosscheck_for_tests")


def _ordered_pair_counts(k: int) -> list[tuple[int, int]]:
    return [(int(a < k), int(b < k)) for a in range(5) for b in range(5) if a != b]


def _brute_drop_chance(solved: list[int], least: int) -> float:
    options = [_ordered_pair_counts(k) for k in solved]
    hit = sum(
        sum(first for first, _ in combo) - sum(second for _, second in combo) >= least
        for combo in itertools.product(*options)
    )
    return hit / 20 ** len(solved)


def _run_rerun_distribution(solved: list[int]) -> dict[tuple[int, int], float]:
    fixed = sum(1 for k in solved if k == 5)
    dist: dict[tuple[int, int], float] = {(fixed, fixed): 1.0}
    for k in solved:
        if not 0 < k < 5:
            continue
        new: dict[tuple[int, int], float] = {}
        for (first, second), prob in dist.items():
            for add_first, add_second in _ordered_pair_counts(k):
                key = (first + add_first, second + add_second)
                new[key] = new.get(key, 0.0) + prob / 20
        dist = new
    return dist


def _brute_flip_chance(baseline: list[int], candidate: list[int], margin: float) -> float:
    tasks = 89
    dist_b = _run_rerun_distribution(baseline)
    dist_c = _run_rerun_distribution(candidate)
    bf = np.array([key[0] for key in dist_b], dtype=float)
    bs = np.array([key[1] for key in dist_b], dtype=float)
    pb = np.array(list(dist_b.values()), dtype=float)
    cf = np.array([key[0] for key in dist_c], dtype=float)
    cs = np.array([key[1] for key in dist_c], dtype=float)
    pc = np.array(list(dist_c.values()), dtype=float)
    fail_first = 100 * (cf[None, :] - bf[:, None]) < -margin * tasks
    fail_second = 100 * (cs[None, :] - bs[:, None]) < -margin * tasks
    return float((pb[:, None] * pc[None, :] * (fail_first != fail_second)).sum())


def _verdict_code(verdict: Verdict) -> int:
    if verdict is Verdict.PASS:
        return 1
    if verdict is Verdict.FAIL:
        return -1
    return 0


def test_two_suites_never_uses_the_same_run_twice() -> None:
    rng = np.random.default_rng(20261224)
    solved = np.zeros((1, 1, 5), dtype=np.int8)
    solved[0, 0, 0] = 1
    first, second = study.two_suites(solved, rng, 500)
    assert not np.any((first == 1) & (second == 1))
    assert set(np.unique(first)) <= {0, 1}
    assert set(np.unique(second)) <= {0, 1}

    all_solved = np.ones((2, 3, 5), dtype=np.int8)
    first_all, second_all = study.two_suites(all_solved, rng, 50)
    assert np.all(first_all == 3)
    assert np.all(second_all == 3)


def test_below_counts_drops_in_whole_tasks() -> None:
    change = np.array([-1, -2])
    assert study.below(change, 89, 2).tolist() == [False, True]


def test_flips_hand_computed_example() -> None:
    first = np.array([[5, 3], [5, 3], [5, 3], [5, 3]])
    second = np.array([[5, 5], [5, 3], [5, 3], [5, 3]])
    got = study.flips(first, second, 10, 2)
    expected = np.array([[0.0, 0.25], [0.0, 0.0]])
    assert got == pytest.approx(expected)


def test_bets_agrees_with_gate_for_reruns() -> None:
    rng = np.random.default_rng(20261224)
    cap, margin = 150, 0.02
    streams = [
        np.full(cap, -1, dtype=int),
        np.full(cap, 1, dtype=int),
        np.zeros(cap, dtype=int),
    ]
    for _ in range(57):
        p_up = rng.uniform(0, 0.45)
        p_down = rng.uniform(0, 0.45)
        p_zero = 1.0 - p_up - p_down
        streams.append(rng.choice([-1, 0, 1], size=cap, p=[p_down, p_zero, p_up]))
    x = np.array(streams)
    verdicts, used = study.bets(x, np.full(len(x), margin), [cap])[cap]
    outcomes = set()
    for i, stream in enumerate(x):
        gate = Gate([Metric("solved", margin)], 89, estimand="reruns", max_pairs=cap)
        while gate.verdict is Verdict.RUNNING:
            d = int(stream[gate.n])
            gate.observe({"solved": float(max(-d, 0))}, {"solved": float(max(d, 0))})
        code = _verdict_code(gate.verdict)
        assert code == int(verdicts[i])
        assert gate.n == int(used[i])
        outcomes.add(code)
    assert outcomes == {-1, 0, 1}


def test_forecast_formula_matches_metric_gate() -> None:
    margin, alpha, n = 0.02, 0.05, 40
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(30):
        d = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3])
        metric_gate = MetricGate(Metric("solved", margin), None, alpha, alpha)
        for value in d:
            diff = int(value)
            metric_gate.observe(float(max(-diff, 0)), float(max(diff, 0)))
        if metric_gate.verdict is not Verdict.RUNNING:
            continue
        forecast = metric_gate.forecast()
        assert forecast is not None
        score = (d + 1) / 2
        m = (1 - margin) / 2
        best = max(
            max(
                np.log1p(s * (score / m - 1)).sum(),
                np.log1p(s * ((1 - score) / (1 - m) - 1)).sum(),
            )
            for s in STAKES
        )
        if best <= 0:
            continue
        expected = n * np.log(STAKES.size / alpha) / best
        assert forecast == pytest.approx(expected, rel=1e-9)
        checked += 1
    assert checked > 0


@pytest.mark.parametrize(
    ("solved", "least"),
    [
        ([1, 2, 3], 1),
        ([1, 2, 3], 2),
        ([4, 4, 4], 2),
        ([0, 5, 3], 1),
        ([2, 2, 2], 3),
    ],
)
def test_drop_chance_matches_enumeration(solved: list[int], least: int) -> None:
    expected = _brute_drop_chance(solved, least)
    assert crosscheck.drop_chance(solved, least) == pytest.approx(expected, abs=1e-12)


def test_flip_chances_matches_enumeration_on_sparse_variation() -> None:
    baseline = [0] * 89
    candidate = [0] * 89
    baseline[0:3] = [1, 2, 4]
    candidate[3:5] = [2, 3]
    baseline[20:22] = [5, 5]
    candidate[22:25] = [5, 5, 5]
    solved = {"a": baseline, "b": candidate}
    margins = (0, 2, 5)
    got = crosscheck.flip_chances(solved, margins)
    for margin in margins:
        assert got[margin][0, 0] == pytest.approx(0.0)
        assert got[margin][1, 1] == pytest.approx(0.0)
        assert got[margin][0, 1] == pytest.approx(
            _brute_flip_chance(baseline, candidate, float(margin))
        )
        assert got[margin][1, 0] == pytest.approx(
            _brute_flip_chance(candidate, baseline, float(margin))
        )


def test_fit_beta_recovers_known_distribution() -> None:
    rng = np.random.default_rng(20261224)
    a, b = 2.0, 5.0
    p = rng.beta(a, b, size=2000)
    k = rng.binomial(5, p)
    a_hat, b_hat = study.fit_beta(k, 5)
    mean = a_hat / (a_hat + b_hat)
    concentration = a_hat + b_hat
    assert mean == pytest.approx(a / (a + b), abs=0.03)
    assert concentration == pytest.approx(a + b, rel=0.3)


def test_rounds_fails_after_first_complete_round_and_counts_pairs() -> None:
    tasks, most = 10, 10
    d = np.full((1, tasks, most), -1.0)
    margin = np.array([0.02])
    result = study.rounds(d, margin, [5 * tasks, 10 * tasks])
    for cap in (5 * tasks, 10 * tasks):
        verdict, used = result[cap]
        assert verdict.tolist() == [-1]
        assert used.tolist() == [tasks]

    rng = np.random.default_rng(20261224)
    random_d = rng.integers(-1, 2, size=(5, 7, most)).astype(float)
    margins = np.full(5, 0.02)
    for cap in (3 * 7, 5 * 7, 10 * 7):
        _, used = study.rounds(random_d, margins, [cap])[cap]
        assert np.all(used % 7 == 0)


def test_published_numbers_are_consistent() -> None:
    results = json.loads((ROOT / "reruns" / "results.json").read_text(encoding="utf-8"))
    assert results["systems"] == 66
    assert results["tasks"] == 89
    crosscheck_path = ROOT / "reruns" / "crosscheck.json"
    if crosscheck_path.exists():
        published: dict[str, Any] = json.loads(crosscheck_path.read_text(encoding="utf-8"))
        assert published["mismatches"] == []
