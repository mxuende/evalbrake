"""Behaviour tests for YAML configuration loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evalbrake.config import ConfigError, load_config


def _write(path: Path, data: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _minimal(tmp_path: Path, **overrides: object) -> dict[str, object]:
    (tmp_path / "cases.jsonl").write_text('{"id": "1", "input": "x"}\n', encoding="utf-8")
    data: dict[str, object] = {
        "suite": "cases.jsonl",
        "baseline": {
            "type": "openai",
            "model": "m",
            "base_url": "http://localhost:8000/v1",
            "prompt": "Answer: {{input}}",
        },
        "candidate": {
            "type": "command",
            "argv": ["python", "-c", "print('hi')"],
        },
        "metrics": {"accuracy": {"scorer": "numeric", "margin": 0.02}},
    }
    data.update(overrides)
    return data


def test_load_config_resolves_relative_paths_and_prompt_file(tmp_path: Path) -> None:
    sub = tmp_path / "conf"
    (sub / "prompts").mkdir(parents=True)
    (sub / "prompts" / "p.txt").write_text("Say {{input}}", encoding="utf-8")
    (sub / "cases.jsonl").write_text('{"id": "1", "input": "x"}\n', encoding="utf-8")
    data = {
        "suite": "cases.jsonl",
        "baseline": {
            "type": "openai",
            "model": "m",
            "base_url": "http://x/v1",
            "prompt": "file:prompts/p.txt",
        },
        "candidate": {
            "type": "recorded",
            "path": "cand.jsonl",
        },
        "metrics": {"accuracy": {"scorer": "exact", "margin": 0.05}},
        "gate": {"alpha": 0.1, "estimand": "population"},
        "run": {"concurrency": 2, "trials": 3, "cache": "cache.sqlite"},
    }
    (sub / "cand.jsonl").write_text(
        json.dumps({"id": "1", "scores": {"accuracy": 1.0}}) + "\n", encoding="utf-8"
    )
    path = _write(sub / "config.yaml", data)
    config = load_config(path)
    assert config.suite == (sub / "cases.jsonl").resolve()
    assert config.baseline.type == "openai"
    assert config.baseline.target is not None
    assert config.candidate.type == "recorded"
    assert config.candidate.recorded_path == (sub / "cand.jsonl").resolve()
    assert config.metrics["accuracy"].margin == 0.05
    assert config.metrics["accuracy"].scorer("1.0", _case()) == 1.0
    assert config.gate.alpha == 0.1
    assert config.gate.estimand == "population"
    assert config.run.concurrency == 2
    assert config.run.trials == 3
    assert config.run.cache == (sub / "cache.sqlite").resolve()
    assert config.run.lookahead is None
    assert config.run.seed is None
    assert config.run.budget_usd is None


def _case() -> object:
    from evalbrake.models import Case

    return Case("1", "x", expected=1.0)


def test_unknown_keys_name_key_and_valid_keys(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", _minimal(tmp_path, bogus=1))
    with pytest.raises(ConfigError, match=r"unknown key 'bogus'.*valid keys"):
        load_config(path)
    data = _minimal(tmp_path)
    data["run"] = {"bogus": 1}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match=r"unknown key 'bogus'.*cache"):
        load_config(path)
    data = _minimal(tmp_path)
    data["baseline"] = {"type": "command", "argv": ["x"], "bogus": 1}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match=r"unknown key 'bogus'.*timeout_s"):
        load_config(path)
    data = _minimal(tmp_path)
    data["metrics"] = {"accuracy": {"scorer": "numeric", "bogus": 1}}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match=r"unknown key 'bogus'.*tolerance"):
        load_config(path)


def test_recorded_side_must_contain_metric_names(tmp_path: Path) -> None:
    data = _minimal(
        tmp_path,
        candidate={"type": "recorded", "path": "cand.jsonl"},
    )
    (tmp_path / "cand.jsonl").write_text(
        json.dumps({"id": "1", "scores": {"other": 1.0}}) + "\n", encoding="utf-8"
    )
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match=r"missing metric.*accuracy"):
        load_config(path)


def test_invalid_values_raise_config_error(tmp_path: Path) -> None:
    data = _minimal(tmp_path)
    data["gate"] = {"alpha": 0.9}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="alpha"):
        load_config(path)
    data = _minimal(tmp_path)
    data["run"] = {"lookahead": 1, "concurrency": 4}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="lookahead"):
        load_config(path)
    data = _minimal(tmp_path)
    data["baseline"] = {"type": "openai", "model": "m", "base_url": "u", "prompt": "file:nope"}
    path = _write(tmp_path / "c.yaml", data)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(path)


def test_python_side_and_cwd_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = tmp_path / "side_target.py"
    module.write_text("def answer(case):\n    return 'ok'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    data = _minimal(tmp_path, baseline={"type": "python", "call": "side_target:answer"})
    path = _write(tmp_path / "c.yaml", data)
    config = load_config(path)
    assert config.baseline.type == "python"
    assert config.baseline.target is not None


def test_editing_a_python_scorer_changes_the_cache_identity(tmp_path: Path) -> None:
    """Otherwise a fixed scorer would keep serving the scores of the broken one."""
    data = _minimal(tmp_path)
    data["metrics"] = {"m": {"scorer": "python", "call": "scorer_under_edit:score"}}
    config = _write(tmp_path / "c.yaml", data)
    source = tmp_path / "scorer_under_edit.py"
    source.write_text("def score(output):\n    return 1.0\n", encoding="utf-8")
    before = load_config(config).metrics["m"].spec
    source.write_text("def score(output):\n    return 0.0\n", encoding="utf-8")
    assert load_config(config).metrics["m"].spec != before
