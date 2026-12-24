"""Tests for the 'reruns' estimand: sampling, limits, caching, replay and reports."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

import evalbrake.cli as cli
from evalbrake import Case, Gate, Metric, Outcome, Verdict, run_gate
from evalbrake.config import ConfigError, load_config
from evalbrake.evaluator import recorded_evaluator
from evalbrake.report import to_dict, to_markdown
from evalbrake.runner import RunsExhausted, draw_with_replacement
from evalbrake.store import cache_key, rerun_scope


def _suite(n: int) -> list[Case]:
    return [Case(str(i), i) for i in range(n)]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _write_module(tmp_path: Path, source: str) -> str:
    name = f"rerun_mod_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    return name


def _counter_source(counter: Path) -> str:
    return (
        "import threading\n"
        "from pathlib import Path\n"
        f"COUNTER = Path({str(counter)!r})\n"
        "LOCK = threading.Lock()\n"
        "def _record(side):\n"
        "    with LOCK:\n"
        "        with COUNTER.open('a', encoding='utf-8') as handle:\n"
        "            handle.write(side + '\\n')\n"
        "def baseline(case):\n"
        "    _record('baseline')\n"
        "    return 'yes'\n"
        "def candidate(case):\n"
        "    _record('candidate')\n"
        "    return 'yes'\n"
    )


def _write_rerun_config(
    tmp_path: Path,
    module: str,
    *,
    max_pairs: int = 4,
    ids: list[str] | None = None,
    baseline_fn: str = "baseline",
    candidate_fn: str = "candidate",
) -> Path:
    ids = ids or ["a", "b", "c"]
    rows = [{"id": case_id, "input": "x", "expected": "yes"} for case_id in ids]
    _write_jsonl(tmp_path / "cases.jsonl", rows)
    config = {
        "suite": "cases.jsonl",
        "baseline": {"type": "python", "call": f"{module}:{baseline_fn}"},
        "candidate": {"type": "python", "call": f"{module}:{candidate_fn}"},
        "metrics": {"accuracy": {"scorer": "exact", "margin": 0.0}},
        "gate": {"alpha": 0.05, "estimand": "reruns"},
        "run": {"concurrency": 2, "cache": "cache.sqlite", "max_pairs": max_pairs},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _run_cli(config: Path, out: Path, seed: int, capsys: pytest.CaptureFixture[str]) -> int:
    code = cli.main(["run", str(config), "--seed", str(seed), "--out", str(out), "--quiet"])
    capsys.readouterr()
    return code


def _report(out: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((out / "report.json").read_text(encoding="utf-8"))
    return report


def _outcomes(report: dict[str, Any]) -> list[tuple[str, int, float, float]]:
    return [
        (
            case["id"],
            case["run"],
            case["baseline"]["scores"]["accuracy"],
            case["candidate"]["scores"]["accuracy"],
        )
        for case in report["cases"]
    ]


def test_draw_with_replacement_counts_runs_and_extends_prefix() -> None:
    cases = _suite(3)
    draws = draw_with_replacement(cases, 12, seed=5)
    counts: Counter[str] = Counter()
    for case in draws:
        assert case.run == counts[case.id]
        counts[case.id] += 1
    assert len(counts) == 3
    longer = draw_with_replacement(cases, 20, seed=5)
    assert longer[:12] == draws
    assert draw_with_replacement(cases, 12, seed=6) != draws
    assert all(case.run is None for case in cases)


def test_reruns_limit_defaults_overrides_and_inconclusive() -> None:
    assert Gate([Metric("acc")], 4, estimand="reruns").limit == 20
    assert Gate([Metric("acc")], 4, estimand="reruns", max_pairs=7).limit == 7
    for estimand in ("suite", "population"):
        with pytest.raises(ValueError, match="max_pairs"):
            Gate([Metric("acc")], 4, estimand=estimand, max_pairs=3)
    with pytest.raises(ValueError, match="max_pairs"):
        Gate([Metric("acc")], 4, estimand="reruns", max_pairs=0)
    gate = Gate([Metric("acc", 0.0)], 3, estimand="reruns", max_pairs=6)
    for _ in range(5):
        assert gate.observe({"acc": 0.0}, {"acc": 0.0}) is Verdict.RUNNING
    assert gate.observe({"acc": 0.0}, {"acc": 0.0}) is Verdict.INCONCLUSIVE
    assert gate.verdict is Verdict.INCONCLUSIVE


def test_forecast_none_until_reruns_data_and_positive_when_worse() -> None:
    assert Gate([Metric("acc")], 4, estimand="suite").forecast() is None
    gate = Gate([Metric("acc", 0.02)], 4, estimand="reruns")
    assert gate.forecast() is None
    for i in range(4):
        candidate = 0.0 if i % 2 == 0 else 1.0
        gate.observe({"acc": 1.0}, {"acc": candidate})
        assert gate.verdict is Verdict.RUNNING
        forecast = gate.forecast()
        assert forecast is not None and forecast > gate.n


def test_error_control_on_the_boundary_with_heterogeneous_cases() -> None:
    baseline_rates = [
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.05,
        0.25,
        0.75,
        0.85,
    ]
    candidate_rates = [1.0 - rate for rate in baseline_rates]
    margin = sum(baseline_rates) / 20 - sum(candidate_rates) / 20
    assert 0.0 < margin < 0.1
    rng = random.Random(20241224)
    wrong_pass = wrong_fail = 0
    for _ in range(200):
        gate = Gate([Metric("acc", margin)], 20, alpha=0.05, estimand="reruns", max_pairs=200)
        verdict = Verdict.RUNNING
        for _ in range(200):
            index = rng.randrange(20)
            baseline = float(rng.random() < baseline_rates[index])
            candidate = float(rng.random() < candidate_rates[index])
            verdict = gate.observe({"acc": baseline}, {"acc": candidate})
            if verdict is not Verdict.RUNNING:
                break
        wrong_pass += verdict is Verdict.PASS
        wrong_fail += verdict is Verdict.FAIL
    assert wrong_pass <= 18
    assert wrong_fail <= 18


def test_run_gate_reruns_commits_schedule_order_with_repeats() -> None:
    cases = _suite(3)
    seed = 7
    expected = draw_with_replacement(cases, 7, seed)
    slow_key = (expected[0].id, expected[0].run or 0)
    seen: dict[str, list[tuple[str, int]]] = {"baseline": [], "candidate": []}
    finished: list[tuple[str, int]] = []

    def make(side: str) -> Callable[[Case], Awaitable[Outcome]]:
        async def evaluate(case: Case) -> Outcome:
            key = (case.id, case.run or 0)
            await asyncio.sleep(0.02 if key == slow_key else 0.001)
            seen[side].append(key)
            if side == "candidate":
                finished.append(key)
            return Outcome({"acc": 0.0}, cached=True)

        return evaluate

    gate = Gate([Metric("acc", 0.0)], len(cases), estimand="reruns", max_pairs=7)
    result = asyncio.run(
        run_gate(cases, make("baseline"), make("candidate"), gate, seed=seed, concurrency=4)
    )
    committed = [(p.case.id, p.case.run or 0) for p in result.committed]
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "limit" in result.stop_reason and "7" in result.stop_reason
    assert committed == [(c.id, c.run or 0) for c in expected]
    assert len(set(committed)) == 7
    assert len({case_id for case_id, _ in committed}) < 7
    assert finished[: len(committed)] != committed
    for side in ("baseline", "candidate"):
        assert Counter(seen[side]) == Counter(committed)
        assert len(seen[side]) == len(set(seen[side]))


def test_run_gate_reruns_stop_reason_is_verdict_proven() -> None:
    cases = _suite(4)

    async def high(case: Case) -> Outcome:
        return Outcome({"acc": 1.0}, cached=True)

    async def low(case: Case) -> Outcome:
        return Outcome({"acc": 0.0}, cached=True)

    gate = Gate([Metric("acc", 0.02)], len(cases), estimand="reruns")
    result = asyncio.run(run_gate(cases, high, low, gate, seed=1))
    assert result.verdict is Verdict.FAIL
    assert result.stop_reason == "verdict proven"


def test_interval_narrows_for_population_and_reruns() -> None:
    for estimand in ("population", "reruns"):
        gate = Gate([Metric("acc", 0.02)], 400, estimand=estimand)
        for i in range(300):
            if i % 2 == 0:
                gate.observe({"acc": 0.0}, {"acc": 1.0})
            else:
                gate.observe({"acc": 1.0}, {"acc": 0.0})
        state = gate.metrics[0].state()
        assert state.ci_low > -1.0
        assert state.ci_high < 1.0


def test_cache_key_legacy_and_scoped_rerun_identity() -> None:
    specs = {"accuracy": {"scorer": "exact"}}
    case = Case("1", {"q": "x"}, expected="a", meta={"m": 1}, run=2)
    plain = cache_key("fp", specs, case, 0)
    material = ["fp", specs, ["1", {"q": "x"}, "a", {"m": 1}], 0]
    canonical = json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    assert plain == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert cache_key("fp", specs, Case("1", {"q": "x"}, "a", {"m": 1}, run=0), 0) == plain
    assert cache_key("fp", specs, Case("1", {"q": "x"}, "a", {"m": 1}), 0) == plain

    cases = [Case("1", "x"), Case("2", "y")]
    scope = rerun_scope(1, "baseline", cases)
    scoped = cache_key("fp", specs, Case("1", "x", run=0), 0, scope=scope)
    assert scoped != cache_key("fp", specs, Case("1", "x", run=1), 0, scope=scope)
    assert scoped != cache_key(
        "fp", specs, Case("1", "x", run=0), 0, scope=rerun_scope(2, "baseline", cases)
    )
    assert scoped != cache_key(
        "fp", specs, Case("1", "x", run=0), 0, scope=rerun_scope(1, "candidate", cases)
    )
    other_suite = [Case("1", "x"), Case("2", "z")]
    assert scoped != cache_key(
        "fp", specs, Case("1", "x", run=0), 0, scope=rerun_scope(1, "baseline", other_suite)
    )
    with pytest.raises(ValueError, match="runner"):
        cache_key("fp", specs, Case("1", "x"), 0, scope=scope)


def test_cli_reruns_same_seed_makes_no_new_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    counter = tmp_path / "calls.txt"
    module = _write_module(tmp_path, _counter_source(counter))
    config = _write_rerun_config(tmp_path, module, max_pairs=4)
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    assert _run_cli(config, out1, 11, capsys) == 2
    calls = counter.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 8
    first = _report(out1)
    assert _run_cli(config, out2, 11, capsys) == 2
    assert len(counter.read_text(encoding="utf-8").splitlines()) == len(calls)
    assert _outcomes(_report(out2)) == _outcomes(first)


def test_cli_reruns_another_seed_makes_new_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    counter = tmp_path / "calls.txt"
    module = _write_module(tmp_path, _counter_source(counter))
    config = _write_rerun_config(tmp_path, module, max_pairs=4)
    assert _run_cli(config, tmp_path / "out1", 11, capsys) == 2
    before = len(counter.read_text(encoding="utf-8").splitlines())
    assert before == 8
    assert _run_cli(config, tmp_path / "out2", 12, capsys) == 2
    after = len(counter.read_text(encoding="utf-8").splitlines())
    assert after == before + 8


def test_cli_reruns_raising_max_pairs_reuses_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    counter = tmp_path / "calls.txt"
    module = _write_module(tmp_path, _counter_source(counter))
    short_config = _write_rerun_config(tmp_path, module, max_pairs=4)
    out_short = tmp_path / "short"
    assert _run_cli(short_config, out_short, 11, capsys) == 2
    short = _report(out_short)
    assert len(short["cases"]) == 4
    assert len(counter.read_text(encoding="utf-8").splitlines()) == 8
    long_config = _write_rerun_config(tmp_path, module, max_pairs=8)
    out_long = tmp_path / "long"
    assert _run_cli(long_config, out_long, 11, capsys) == 2
    long = _report(out_long)
    assert len(long["cases"]) == 8
    assert _outcomes(long)[:4] == _outcomes(short)
    assert len(counter.read_text(encoding="utf-8").splitlines()) == 16


def test_cli_reruns_identical_sides_do_not_share_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (
        "import random\ndef answer(case):\n    return 'yes' if random.random() < 0.5 else 'no'\n"
    )
    module = _write_module(tmp_path, source)
    config = _write_rerun_config(
        tmp_path,
        module,
        max_pairs=24,
        ids=[f"c{i}" for i in range(8)],
        baseline_fn="answer",
        candidate_fn="answer",
    )
    out = tmp_path / "out"
    code = _run_cli(config, out, 11, capsys)
    assert code in (0, 1, 2)
    report = _report(out)
    pairs = [
        (case["baseline"]["scores"]["accuracy"], case["candidate"]["scores"]["accuracy"])
        for case in report["cases"]
    ]
    assert any(baseline != candidate for baseline, candidate in pairs)


def test_recorded_evaluator_reruns_serves_runs_and_exhausts(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "runs.jsonl",
        [{"id": "a", "scores": {"accuracy": score}} for score in (0.1, 0.2, 0.3)]
        + [{"id": "b", "scores": {"accuracy": 0.9}}],
    )
    evaluate = recorded_evaluator(path, reruns=True)
    for k, expected in enumerate((0.1, 0.2, 0.3)):
        outcome = asyncio.run(evaluate(Case("a", None, run=k)))
        assert outcome.scores == {"accuracy": expected}
    assert asyncio.run(evaluate(Case("b", None, run=0))).scores == {"accuracy": 0.9}
    with pytest.raises(RunsExhausted):
        asyncio.run(evaluate(Case("a", None, run=3)))


def test_recorded_evaluator_duplicates_need_reruns(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "dup.jsonl",
        [{"id": "a", "scores": {"accuracy": 0.1}}, {"id": "a", "scores": {"accuracy": 0.2}}],
    )
    with pytest.raises(ValueError, match="reruns"):
        recorded_evaluator(path)


def test_cli_replay_reruns_uses_recorded_runs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rows = [{"id": "a", "scores": {"accuracy": 0.5}}] * 2
    base = _write_jsonl(tmp_path / "base.jsonl", rows)
    cand = _write_jsonl(tmp_path / "cand.jsonl", rows)
    code = cli.main(
        [
            "replay",
            str(base),
            str(cand),
            "--metric",
            "accuracy:0",
            "--estimand",
            "reruns",
            "--seed",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "recorded runs" in out and "are used" in out


def test_cli_replay_reruns_fails_clear_regression(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [{"id": str(i), "scores": {"accuracy": 1.0}} for i in range(20) for _ in range(10)],
    )
    cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [{"id": str(i), "scores": {"accuracy": 0.0}} for i in range(20) for _ in range(10)],
    )
    code = cli.main(
        [
            "replay",
            str(base),
            str(cand),
            "--metric",
            "accuracy",
            "--estimand",
            "reruns",
            "--seed",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out


def _config_with_run(tmp_path: Path, estimand: str, run: dict[str, object]) -> Path:
    _write_jsonl(tmp_path / "cases.jsonl", [{"id": "1", "input": "x"}])
    config = {
        "suite": "cases.jsonl",
        "baseline": {"type": "command", "argv": ["python", "-c", "print('x')"]},
        "candidate": {"type": "command", "argv": ["python", "-c", "print('x')"]},
        "metrics": {"accuracy": {"scorer": "exact", "margin": 0.0}},
        "gate": {"estimand": estimand},
        "run": run,
    }
    path = tmp_path / "bad_config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_config_rejects_invalid_rerun_settings(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="trials"):
        load_config(_config_with_run(tmp_path, "reruns", {"trials": 2}))
    with pytest.raises(ConfigError, match="max_pairs"):
        load_config(_config_with_run(tmp_path, "suite", {"max_pairs": 4}))
    with pytest.raises(ConfigError, match="max_pairs"):
        load_config(_config_with_run(tmp_path, "reruns", {"max_pairs": 0}))


def test_reruns_report_states_undecided_and_suite_report_omits_rerun_fields() -> None:
    cases = _suite(2)

    async def flat(case: Case) -> Outcome:
        return Outcome({"acc": 0.5}, cached=True)

    async def ones(case: Case) -> Outcome:
        return Outcome({"acc": 1.0}, cached=True)

    rerun_gate = Gate([Metric("acc", 0.0)], len(cases), estimand="reruns", max_pairs=4)
    result = asyncio.run(run_gate(cases, flat, flat, rerun_gate, seed=1))
    assert result.verdict is Verdict.INCONCLUSIVE
    report = to_dict(result, rerun_gate)
    markdown = to_markdown(report)
    assert "Undecided: this is not evidence that the systems are equal" in markdown
    assert f"Used {report['cases_used']} pairs of runs" in markdown
    assert f"covering {report['cases_covered']} of 2 cases" in markdown
    assert report["max_pairs"] == 4
    assert report["cases_covered"] >= 1
    assert "forecast_pairs" in report

    suite_gate = Gate([Metric("acc", 0.02)], len(cases))
    suite_result = asyncio.run(run_gate(cases, ones, ones, suite_gate, seed=1))
    assert suite_result.verdict is Verdict.PASS
    suite_report = to_dict(suite_result, suite_gate)
    suite_markdown = to_markdown(suite_report)
    assert "pairs of runs" not in suite_markdown
    assert "max_pairs" not in suite_report
    assert "forecast_pairs" not in suite_report
