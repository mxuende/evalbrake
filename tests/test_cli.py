"""End-to-end tests of the command line through ``main``."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
import yaml

import evalbrake.cli as cli


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _recorded(tmp_path: Path, name: str, scores: list[float]) -> Path:
    return _write_jsonl(
        tmp_path / name,
        [{"id": str(i), "scores": {"accuracy": score}} for i, score in enumerate(scores)],
    )


def _replay(tmp_path: Path, baseline: list[float], candidate: list[float], *extra: str) -> int:
    base = _recorded(tmp_path, "base.jsonl", baseline)
    cand = _recorded(tmp_path, "cand.jsonl", candidate)
    return cli.main(["replay", str(base), str(cand), "--metric", "accuracy", "--seed", "1", *extra])


def test_replay_exit_codes(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert _replay(tmp_path, [1.0] * 4, [1.0] * 4) == 0
    assert "PASS" in capsys.readouterr().out
    assert _replay(tmp_path, [1.0] * 4, [0.0] * 4) == 1
    assert "FAIL" in capsys.readouterr().out
    assert _replay(tmp_path, [1.0] * 5, [1.0] * 5, "--estimand", "population") == 2
    assert "INCONCLUSIVE" in capsys.readouterr().out


def test_usage_error_returns_3(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["not-a-command"]) == 3
    assert "usage" in capsys.readouterr().err.lower()


def test_unmatched_ids_return_3_naming_id(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            {"id": "1", "scores": {"accuracy": 1.0}},
            {"id": "2", "scores": {"accuracy": 1.0}},
        ],
    )
    cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [
            {"id": "1", "scores": {"accuracy": 1.0}},
            {"id": "3", "scores": {"accuracy": 1.0}},
        ],
    )
    code = cli.main(["replay", str(base), str(cand), "--metric", "accuracy", "--seed", "1"])
    assert code == 3
    err = capsys.readouterr().err
    assert "2" in err and "3" in err


def test_unexpected_exception_returns_3_never_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    async def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("surprise")

    monkeypatch.setattr(cli, "run_gate", boom)
    assert _replay(tmp_path, [1.0] * 4, [1.0] * 4) == 3
    captured = capsys.readouterr()
    assert "surprise" in captured.err
    assert "PASS" not in captured.out


def _write_run_config(
    tmp_path: Path,
    module: str,
    baseline_fn: str = "baseline",
    candidate_fn: str = "candidate",
    ids: list[str] | None = None,
) -> Path:
    ids = ids or ["a", "b", "c", "d"]
    _write_jsonl(
        tmp_path / "cases.jsonl",
        [{"id": case_id, "input": "x", "expected": "yes"} for case_id in ids],
    )
    config = {
        "suite": "cases.jsonl",
        "baseline": {"type": "python", "call": f"{module}:{baseline_fn}"},
        "candidate": {"type": "python", "call": f"{module}:{candidate_fn}"},
        "metrics": {"accuracy": {"scorer": "exact", "margin": 0.02}},
        "gate": {"alpha": 0.05, "estimand": "suite"},
        "run": {"concurrency": 2, "seed": 7, "cache": "cache.sqlite"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_run_end_to_end_python_target_and_cache(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    module_name = f"cli_target_{uuid.uuid4().hex}"
    (tmp_path / f"{module_name}.py").write_text(
        "from evalbrake.targets import Reply\n"
        "def baseline(case):\n"
        "    return Reply('yes', cost_usd=0.25)\n"
        "def candidate(case):\n"
        "    return Reply('yes', cost_usd=0.5)\n",
        encoding="utf-8",
    )
    config = _write_run_config(tmp_path, module_name)
    out = tmp_path / "report"

    code = cli.main(["run", str(config), "--out", str(out), "--quiet"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "### evalbrake: PASS" in printed
    assert "| Metric | Baseline | Candidate |" in printed
    assert "| accuracy |" in printed
    assert "$3.00 spent" in printed
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    assert report["metrics"][0]["name"] == "accuracy"
    assert report["metrics"][0]["baseline_mean"] == pytest.approx(1.0)
    assert report["metrics"][0]["candidate_mean"] == pytest.approx(1.0)
    assert len(report["cases"]) == 4
    assert report["cost_usd"] == pytest.approx(3.0)
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert markdown == printed
    assert "### evalbrake: PASS" in markdown

    again = tmp_path / "again"
    code = cli.main(["run", str(config), "--out", str(again), "--quiet"])
    assert code == 0
    printed_again = capsys.readouterr().out
    assert "$0.00 spent" in printed_again
    cached = json.loads((again / "report.json").read_text(encoding="utf-8"))
    assert cached["cost_usd"] == 0.0
    assert all(
        case["baseline"]["cached"] and case["candidate"]["cached"] for case in cached["cases"]
    )


def test_target_that_raises_returns_3_naming_case(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    module_name = f"cli_bad_{uuid.uuid4().hex}"
    (tmp_path / f"{module_name}.py").write_text(
        "def baseline(case):\n"
        "    return 'yes'\n"
        "def candidate(case):\n"
        "    raise RuntimeError('kaput')\n",
        encoding="utf-8",
    )
    config = _write_run_config(tmp_path, module_name, ids=["case-42"])
    code = cli.main(["run", str(config), "--quiet"])
    assert code == 3
    err = capsys.readouterr().err
    assert "case-42" in err
    assert "kaput" in err


def test_github_step_summary_is_appended(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("existing\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert _replay(tmp_path, [1.0] * 4, [1.0] * 4) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("existing\n")
    assert "### evalbrake: PASS" in text
    assert "| Metric |" in text
    assert capsys.readouterr().out in text


def test_case_id_with_pipe_and_newline_is_escaped(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    weird = "bad|id\nnext"
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [{"id": weird, "scores": {"accuracy": 1.0}}],
    )
    cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [{"id": weird, "scores": {"accuracy": 0.0}}],
    )
    code = cli.main(["replay", str(base), str(cand), "--metric", "accuracy", "--seed", "1"])
    assert code == 1
    out = capsys.readouterr().out
    assert "bad|id" not in out
    assert "bad\\|id next" in out
    table_lines = [line for line in out.splitlines() if line.startswith("|")]
    assert len(table_lines) == 3
    assert all(line.count("|") == 8 for line in table_lines)
    worse_lines = [line for line in out.splitlines() if "worse on" in line]
    assert len(worse_lines) == 1
    assert "`bad\\|id next`" in worse_lines[0]
