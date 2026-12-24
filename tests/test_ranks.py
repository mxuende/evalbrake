"""The leaderboard analysis on data whose right answer is known."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parents[1] / "ranks"))
import analyze
from analyze import Board


def board(score, dates=None, cluster=None) -> Board:
    score = np.array(score, dtype=float)
    names = [f"s{i}" for i in range(len(score))]
    groups = [] if cluster is None else [f"g{c}" for c in range(max(cluster) + 1)]
    return Board(
        "toy",
        "Toy",
        "MIT",
        "0",
        names,
        dates or [None] * len(score),
        score,
        np.ones_like(score),
        None if cluster is None else np.array(cluster),
        groups,
        {},
    )


def first(k: int, n: int = 100) -> list[int]:
    return [1] * k + [0] * (n - k)


@pytest.mark.parametrize(("wins", "losses"), [(5, 0), (12, 3), (40, 38), (3, 9)])
def test_sign_flip_is_the_exact_mcnemar_test_for_pass_fail(wins, losses) -> None:
    d = np.array([1.0] * wins + [-1.0] * losses + [0.0] * 50)
    expected = binomtest(wins, wins + losses, alternative="greater").pvalue
    assert analyze.sign_flip(d) == pytest.approx(expected)


def test_sign_flip_on_fractional_scores_by_enumeration() -> None:
    d = np.array([0.4, -0.2, 0.6, 1 / 3, -1.0, 0.2])
    flips = [
        sum(s * abs(x) for s, x in zip(signs, d, strict=True))
        for signs in np.array(np.meshgrid(*[[1, -1]] * 6)).T.reshape(-1, 6)
    ]
    expected = np.mean([f >= d.sum() - 1e-9 for f in flips])
    assert analyze.sign_flip(d) == pytest.approx(expected)


def test_records_use_the_best_of_each_day_and_ignore_the_first() -> None:
    b = board(
        [first(10), first(30), first(20), first(30), first(25), first(31)],
        dates=["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"],
    )
    assert analyze.record_history(b) == [(1, 0), (5, 1)]  # a tie on 01-03 breaks nothing
    assert analyze.record_history(b, per_day=False) == [(2, 0), (1, 2), (5, 1)]


def test_small_steps_add_up_to_confirmed_progress() -> None:
    """Six records of three points each: none is separated from the last, yet progress is real."""
    b = board([first(10 + 3 * i) for i in range(7)], [f"2025-01-0{i + 1}" for i in range(7)])
    r = analyze.records(b)
    assert len(r["events"]) == 6
    assert r["separated"] == 0
    assert r["confirmed_steps"] == 3  # five cases without a loss are needed: p = 1/32


def test_verdicts_distinguish_equal_from_unresolved() -> None:
    big = 5000
    one_more = board([first(2500, big), first(2501, big)])
    assert analyze.compare(one_more, 1, 0)["verdict"] == "practically equal"
    noisy = board([first(10, 40), [0] * 25 + [1] * 12 + [0] * 3])
    assert analyze.compare(noisy, 1, 0)["verdict"] == "unresolved"


def test_holm_matches_a_hand_computed_example() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert analyze.holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_ranking_separates_clear_groups_and_nothing_within_them(monkeypatch) -> None:
    monkeypatch.setattr(analyze, "CHECK_RUNS", 60)
    rng = np.random.default_rng(0)
    p = [0.8] * 3 + [0.5] * 3 + [0.2] * 3
    b = board([rng.random(600) < q for q in p])
    r = analyze.ranking(b, np.random.default_rng(1))
    assert [s["tier"] for s in r["systems"]] == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert [(s["best"], s["worst"]) for s in r["systems"]] == [(1, 3)] * 3 + [(4, 6)] * 3 + [
        (7, 9)
    ] * 3
    assert r["could_be_first"] == 3
    assert r["simultaneous_error"] <= 10 / 60  # 5% nominal; more has probability 0.0003


def test_bootstrap_rarely_separates_identical_systems() -> None:
    """Under the complete null, any rejection is an error: at most about 5% of the time."""
    rng = np.random.default_rng(3)
    errors = sum(
        analyze.MaxT((rng.random((8, 200)) < 0.5).astype(float), 400, rng).rejected().any()
        for _ in range(200)
    )
    assert errors <= 20  # 10 expected; more than 20 has probability 0.001


def test_clustered_errors_are_larger_when_clusters_agree() -> None:
    d = np.repeat([1.0, -1.0, 1.0, -1.0, 1.0, 0.0], 20)
    clusters = np.repeat(range(6), 20)
    assert analyze.standard_error(d, clusters) > 3 * analyze.standard_error(d)


def test_rerun_noise_recovers_a_known_split() -> None:
    rng = np.random.default_rng(4)
    p = rng.choice([0.2, 0.8], size=(20, 2000))
    b = board(rng.binomial(5, p) / 5)
    b.tries = np.full((20, 2000), 5)
    noise = analyze.rerun_noise(b)
    # run variance 0.16/5 against a total of 0.09 + 0.16/5
    assert noise["median_rerun_share"] == pytest.approx(0.032 / 0.122, rel=0.05)


def test_rounded_shares_are_restored() -> None:
    thirds = np.array([analyze.unrounded(p) for p in (0.333333, 0.666667, 1, 0.25)])
    assert analyze.sign_flip(thirds) == 1 / 16
