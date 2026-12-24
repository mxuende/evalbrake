"""Load and validate the YAML configuration into frozen objects."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ._imports import load_callable
from .evaluator import load_recorded, load_recorded_runs
from .gate import ESTIMANDS
from .scorers import Scorer, build_scorer
from .targets import CommandTarget, OpenAITarget, PythonTarget, Target


class ConfigError(ValueError):
    """A configuration file is invalid."""


@dataclass(frozen=True)
class GateConfig:
    alpha: float = 0.05
    estimand: str = "suite"


@dataclass(frozen=True)
class RunConfig:
    concurrency: int = 8
    lookahead: int | None = None
    trials: int = 1
    seed: int | None = None
    budget_usd: float | None = None
    cache: Path | None = None
    max_pairs: int | None = None


@dataclass(frozen=True)
class MetricConfig:
    name: str
    margin: float
    spec: dict[str, Any]
    scorer: Scorer


@dataclass(frozen=True)
class SideConfig:
    type: str
    target: Target | None = None
    recorded_path: Path | None = None


@dataclass(frozen=True)
class Config:
    suite: Path
    baseline: SideConfig
    candidate: SideConfig
    metrics: dict[str, MetricConfig]
    gate: GateConfig
    run: RunConfig


_ROOT_KEYS = {"suite", "baseline", "candidate", "metrics", "gate", "run"}
_SIDE_KEYS = {
    "openai": {
        "type",
        "model",
        "base_url",
        "prompt",
        "api_key_env",
        "system",
        "temperature",
        "max_tokens",
        "timeout_s",
        "max_retries",
        "price_in",
        "price_out",
        "extra",
    },
    "command": {"type", "argv", "timeout_s"},
    "python": {"type", "call"},
    "recorded": {"type", "path"},
}


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_keys(data: Mapping[str, Any], valid: set[str], where: str) -> None:
    unknown = sorted(set(data) - valid)
    if unknown:
        key = unknown[0]
        raise ConfigError(f"unknown key {key!r} in {where}; valid keys: {', '.join(sorted(valid))}")


def _expect_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    return value


def _expect_str(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")
    return value


def _expect_number(value: Any, where: str) -> float:
    if not _is_number(value):
        raise ConfigError(f"{where} must be a finite number")
    return float(value)


def _expect_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    return value


def _resolve(base: Path, value: str, where: str) -> Path:
    if not value:
        raise ConfigError(f"{where} must not be empty")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _parse_metrics(raw: Any) -> dict[str, MetricConfig]:
    if "metrics" not in raw:
        raise ConfigError("missing required key 'metrics'")
    data = _expect_mapping(raw["metrics"], "metrics")
    if not data:
        raise ConfigError("metrics must not be empty")
    metrics: dict[str, MetricConfig] = {}
    for name, value in data.items():
        if not isinstance(name, str) or not name:
            raise ConfigError("metric names must be non-empty strings")
        where = f"metric {name!r}"
        item = _expect_mapping(value, where)
        margin_raw = item.get("margin", 0.02)
        margin = _expect_number(margin_raw, f"{where}.margin")
        if not 0.0 <= margin < 1.0:
            raise ConfigError(f"{where}.margin must be in [0, 1)")
        spec = {key: val for key, val in item.items() if key != "margin"}
        try:
            scorer = build_scorer(spec)
            if spec["scorer"] == "python":  # part of the cache key, see load_callable
                spec["source_sha256"] = load_callable(spec["call"])[1]
        except ValueError as error:
            raise ConfigError(f"{where}: {error}") from error
        metrics[name] = MetricConfig(name, margin, spec, scorer)
    return metrics


def _parse_gate(raw: Any) -> GateConfig:
    data = _expect_mapping(raw if raw is not None else {}, "gate")
    _check_keys(data, {"alpha", "estimand"}, "gate")
    alpha = _expect_number(data.get("alpha", 0.05), "gate.alpha")
    if not 0.0 < alpha < 0.5:
        raise ConfigError("gate.alpha must be in (0, 0.5)")
    estimand = _expect_str(data.get("estimand", "suite"), "gate.estimand")
    if estimand not in ESTIMANDS:
        raise ConfigError(f"gate.estimand must be one of: {', '.join(ESTIMANDS)}")
    return GateConfig(alpha=alpha, estimand=estimand)


def _parse_run(raw: Any, base: Path, estimand: str) -> RunConfig:
    data = _expect_mapping(raw if raw is not None else {}, "run")
    _check_keys(
        data,
        {"concurrency", "lookahead", "trials", "seed", "budget_usd", "cache", "max_pairs"},
        "run",
    )
    concurrency = _expect_int(data.get("concurrency", 8), "run.concurrency")
    if concurrency < 1:
        raise ConfigError("run.concurrency must be at least 1")
    lookahead_raw = data.get("lookahead")
    lookahead: int | None
    if lookahead_raw is None:
        lookahead = None
    else:
        lookahead = _expect_int(lookahead_raw, "run.lookahead")
        if lookahead < concurrency:
            raise ConfigError("run.lookahead must be at least run.concurrency")
    trials = _expect_int(data.get("trials", 1), "run.trials")
    if trials < 1:
        raise ConfigError("run.trials must be at least 1")
    max_pairs_raw = data.get("max_pairs")
    max_pairs = None if max_pairs_raw is None else _expect_int(max_pairs_raw, "run.max_pairs")
    if max_pairs is not None and max_pairs < 1:
        raise ConfigError("run.max_pairs must be at least 1")
    if estimand == "reruns" and trials > 1:
        raise ConfigError("run.trials must be 1 with gate.estimand 'reruns', which repeats cases")
    if estimand != "reruns" and max_pairs is not None:
        raise ConfigError("run.max_pairs only applies to gate.estimand 'reruns'")
    seed_raw = data.get("seed")
    seed = None if seed_raw is None else _expect_int(seed_raw, "run.seed")
    budget_raw = data.get("budget_usd")
    budget: float | None = None
    if budget_raw is not None:
        budget = _expect_number(budget_raw, "run.budget_usd")
        if budget < 0:
            raise ConfigError("run.budget_usd must not be negative")
    cache_raw = data.get("cache", ".evalbrake/cache.sqlite")
    cache: Path | None
    if cache_raw is None:
        cache = None
    else:
        cache = _resolve(base, _expect_str(cache_raw, "run.cache"), "run.cache")
    return RunConfig(
        concurrency=concurrency,
        lookahead=lookahead,
        trials=trials,
        seed=seed,
        budget_usd=budget,
        cache=cache,
        max_pairs=max_pairs,
    )


def _parse_side(
    raw: Any, side: str, base: Path, metric_names: set[str], estimand: str
) -> SideConfig:
    data = _expect_mapping(raw, side)
    if "type" not in data:
        raise ConfigError(f"{side}: missing required key 'type'")
    kind = _expect_str(data["type"], f"{side}.type")
    if kind not in _SIDE_KEYS:
        valid = ", ".join(sorted(_SIDE_KEYS))
        raise ConfigError(f"{side}.type must be one of: {valid}")
    _check_keys(data, _SIDE_KEYS[kind], side)

    if kind == "openai":
        for key in ("model", "base_url", "prompt"):
            if key not in data:
                raise ConfigError(f"{side}: missing required key {key!r}")
        model = _expect_str(data["model"], f"{side}.model")
        base_url = _expect_str(data["base_url"], f"{side}.base_url")
        prompt = _expect_str(data["prompt"], f"{side}.prompt")
        if prompt.startswith("file:"):
            prompt_path = _resolve(base, prompt[len("file:") :], f"{side}.prompt")
            try:
                prompt = prompt_path.read_text(encoding="utf-8")
            except OSError as error:
                raise ConfigError(f"{side}.prompt: cannot read {prompt_path}: {error}") from error
        system_raw = data.get("system")
        system = None if system_raw is None else _expect_str(system_raw, f"{side}.system")
        api_key_env = _expect_str(data.get("api_key_env", "OPENAI_API_KEY"), f"{side}.api_key_env")
        temperature = _expect_number(data.get("temperature", 0.0), f"{side}.temperature")
        max_tokens = _expect_int(data.get("max_tokens", 512), f"{side}.max_tokens")
        if max_tokens < 1:
            raise ConfigError(f"{side}.max_tokens must be at least 1")
        timeout_s = _expect_number(data.get("timeout_s", 120), f"{side}.timeout_s")
        if timeout_s <= 0:
            raise ConfigError(f"{side}.timeout_s must be positive")
        max_retries = _expect_int(data.get("max_retries", 5), f"{side}.max_retries")
        if max_retries < 0:
            raise ConfigError(f"{side}.max_retries must not be negative")
        price_in = _expect_number(data.get("price_in", 0.0), f"{side}.price_in")
        price_out = _expect_number(data.get("price_out", 0.0), f"{side}.price_out")
        if price_in < 0 or price_out < 0:
            raise ConfigError(f"{side}: prices must not be negative")
        extra_raw = data.get("extra")
        extra: dict[str, Any] | None
        if extra_raw is None:
            extra = None
        elif isinstance(extra_raw, Mapping):
            extra = dict(extra_raw)
        else:
            raise ConfigError(f"{side}.extra must be a mapping")
        target: Target = OpenAITarget(
            model=model,
            base_url=base_url,
            prompt=prompt,
            api_key_env=api_key_env,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            price_in=price_in,
            price_out=price_out,
            extra=extra,
        )
        return SideConfig(type=kind, target=target)

    if kind == "command":
        if "argv" not in data:
            raise ConfigError(f"{side}: missing required key 'argv'")
        argv_raw = data["argv"]
        if (
            not isinstance(argv_raw, list)
            or not argv_raw
            or not all(isinstance(item, str) for item in argv_raw)
        ):
            raise ConfigError(f"{side}.argv must be a non-empty list of strings")
        timeout_s = _expect_number(data.get("timeout_s", 300), f"{side}.timeout_s")
        if timeout_s <= 0:
            raise ConfigError(f"{side}.timeout_s must be positive")
        return SideConfig(
            type=kind,
            target=CommandTarget(list(argv_raw), timeout_s=timeout_s),
        )

    if kind == "python":
        if "call" not in data:
            raise ConfigError(f"{side}: missing required key 'call'")
        call = _expect_str(data["call"], f"{side}.call")
        try:
            target = PythonTarget(call)
        except Exception as error:
            raise ConfigError(f"{side}.call: {error}") from error
        return SideConfig(type=kind, target=target)

    if "path" not in data:
        raise ConfigError(f"{side}: missing required key 'path'")
    path = _resolve(base, _expect_str(data["path"], f"{side}.path"), f"{side}.path")
    try:
        if estimand == "reruns":
            runs = load_recorded_runs(path)
        else:
            runs = {case_id: [outcome] for case_id, outcome in load_recorded(path).items()}
    except (ValueError, OSError) as error:
        raise ConfigError(f"{side}.path: {error}") from error
    for case_id, outcomes in runs.items():
        missing = sorted({name for o in outcomes for name in metric_names - set(o.scores)})
        if missing:
            raise ConfigError(
                f"{side} recorded file {path} has outcome {case_id!r} missing metric(s): "
                + ", ".join(missing)
            )
    return SideConfig(type=kind, recorded_path=path)


def load_config(path: str | Path) -> Config:
    """Read a YAML config and resolve all paths relative to it."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read config {config_path}: {error}") from error
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid YAML in {config_path}: {error}") from error
    if loaded is None:
        raise ConfigError(f"config {config_path} is empty")
    root = _expect_mapping(loaded, "config")
    _check_keys(root, _ROOT_KEYS, "config")
    base = config_path.resolve().parent
    if str(base) not in sys.path:  # so "module:function" finds files next to the config
        sys.path.insert(0, str(base))

    for key in ("suite", "baseline", "candidate", "metrics"):
        if key not in root:
            raise ConfigError(f"missing required key {key!r} in config")
    suite = _resolve(base, _expect_str(root["suite"], "suite"), "suite")
    metrics = _parse_metrics(root)
    metric_names = set(metrics)
    gate = _parse_gate(root.get("gate"))
    run = _parse_run(root.get("run"), base, gate.estimand)
    baseline = _parse_side(root["baseline"], "baseline", base, metric_names, gate.estimand)
    candidate = _parse_side(root["candidate"], "candidate", base, metric_names, gate.estimand)
    return Config(
        suite=suite,
        baseline=baseline,
        candidate=candidate,
        metrics=metrics,
        gate=gate,
        run=run,
    )


__all__ = [
    "Config",
    "ConfigError",
    "GateConfig",
    "MetricConfig",
    "RunConfig",
    "SideConfig",
    "load_config",
]
