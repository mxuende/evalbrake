import numpy as np
import pytest

from evalbrake import Gate, Metric, Verdict


def play(diffs, margin=0.0, *, size=None, estimand="suite", alpha=0.05):
    """Feed differences to a one-metric gate until it decides."""
    gate = Gate([Metric("acc", margin)], size or len(diffs), alpha, estimand)
    for d in diffs:
        gate.observe({"acc": max(-d, 0.0)}, {"acc": max(d, 0.0)})
        if gate.verdict is not Verdict.RUNNING:
            break
    return gate


def test_clear_regression_fails_early() -> None:
    gate = play([-1.0, 0.0] * 100, margin=0.02)
    assert gate.verdict is Verdict.FAIL
    assert gate.n < 40


def test_clear_improvement_passes_early() -> None:
    gate = play([1.0, 0.0] * 100, margin=0.02)
    assert gate.verdict is Verdict.PASS
    assert gate.n < 40


def test_a_drop_of_exactly_the_margin_passes_and_one_case_more_fails() -> None:
    """Decided by the last case; float rounding must not flip it."""
    rng = np.random.default_rng(3)
    wrong = {Verdict.PASS: 0, Verdict.FAIL: 0}
    for _ in range(60):
        at_margin = rng.permutation([-1.0] * 2 + [0.0] * 98)
        beyond = rng.permutation([-1.0] * 3 + [0.0] * 97)
        wrong[Verdict.PASS] += play(at_margin, 0.02).verdict is not Verdict.PASS
        wrong[Verdict.FAIL] += play(beyond, 0.02).verdict is not Verdict.FAIL
    assert wrong[Verdict.PASS] <= 6
    assert wrong[Verdict.FAIL] <= 6


def test_suite_mode_always_ends_in_a_verdict() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        diffs = rng.choice([-1.0, 0.0, 1.0], size=30, p=[0.1, 0.8, 0.1])
        assert play(diffs).verdict in (Verdict.PASS, Verdict.FAIL)


def test_population_mode_may_be_inconclusive() -> None:
    assert play([0.0, 0.0, 1.0, -1.0], estimand="population").verdict is Verdict.INCONCLUSIVE


def test_interval_agrees_with_verdict_and_ends_exact() -> None:
    rng = np.random.default_rng(2)
    diffs = rng.choice([-1.0, 0.0, 1.0], size=200, p=[0.15, 0.8, 0.05])
    gate = Gate([Metric("acc", 0.02)], 200)
    for d in diffs:
        before = gate.metrics[0].state()
        gate.observe({"acc": max(-d, 0.0)}, {"acc": max(d, 0.0)})
        now = gate.metrics[0].state()
        assert before.ci_low <= now.ci_low + 1e-12  # evidence only accumulates
        assert now.ci_high <= before.ci_high + 1e-12
        if now.n < 200:
            assert (now.verdict is Verdict.FAIL) == (now.ci_high <= -0.02 + 1e-9)
            assert (now.verdict is Verdict.PASS) == (now.ci_low >= -0.02 - 1e-9)
    assert now.ci_low == now.ci_high == pytest.approx(diffs.mean())


def test_one_failing_metric_fails_the_gate_but_passing_needs_all() -> None:
    gate = Gate([Metric("good"), Metric("bad")], 100)
    for _ in range(100):
        gate.observe({"good": 0.0, "bad": 1.0}, {"good": 1.0, "bad": 0.0})
        if gate.verdict is not Verdict.RUNNING:
            break
    assert gate.verdict is Verdict.FAIL

    gate = Gate([Metric("good"), Metric("flat")], 100)
    for _ in range(30):
        gate.observe({"good": 0.0, "flat": 1.0}, {"good": 1.0, "flat": 1.0})
    assert gate.metrics[0].verdict is Verdict.PASS
    assert gate.verdict is Verdict.RUNNING


def test_failing_needs_more_evidence_when_more_metrics_are_watched() -> None:
    def cases_to_fail(extra: int) -> int:
        gate = Gate([Metric("bad"), *(Metric(f"m{i}") for i in range(extra))], 500)
        while gate.verdict is Verdict.RUNNING:
            flat = {f"m{i}": 1.0 for i in range(extra)}
            step = {"bad": float(gate.n % 2)}
            gate.observe({"bad": 1.0, **flat}, {**step, **flat})
        return gate.n

    assert cases_to_fail(9) > cases_to_fail(0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metrics": []}, "at least one metric"),
        ({"metrics": [Metric("a"), Metric("a")]}, "unique"),
        ({"alpha": 0.0}, "alpha"),
        ({"estimand": "vibes"}, "estimand"),
        ({"suite_size": 0}, "empty"),
    ],
)
def test_invalid_gates_are_rejected(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        Gate(**{"metrics": [Metric("a")], "suite_size": 10, **kwargs})


def test_missing_metric_leaves_the_gate_untouched() -> None:
    gate = Gate([Metric("a"), Metric("b")], 10)
    with pytest.raises(ValueError, match="candidate outcome has no score named 'b'"):
        gate.observe({"a": 1.0, "b": 1.0}, {"a": 1.0})
    assert gate.n == 0
    assert gate.metrics[0].state().n == 0
