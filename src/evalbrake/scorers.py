"""Turn target output into a score in [0, 1] so the gate can compare systems."""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from ._imports import load_callable
from .models import Case

Scorer = Callable[[str, Case], float]

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
# A minus sign counts only when it cannot be a hyphen ("7-8"), and commas only when they
# separate thousands ("1,2,3" is a list).
_NUMBER = re.compile(
    r"(?:(?<![\w.)])[-+])?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+"
)


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def exact(ignore_case: bool = True) -> Scorer:
    """Compare the stripped answer with the stripped expected value."""

    def score(output: str, case: Case) -> float:
        got = output.strip()
        want = _text(case.expected).strip()
        if ignore_case:
            got, want = got.casefold(), want.casefold()
        return 1.0 if got == want else 0.0

    return score


def contains(ignore_case: bool = True) -> Scorer:
    """Check whether the expected text appears in the answer."""

    def score(output: str, case: Case) -> float:
        got = output
        want = _text(case.expected)
        if ignore_case:
            got, want = got.casefold(), want.casefold()
        return 1.0 if want in got else 0.0

    return score


def regex(pattern: str) -> Scorer:
    """Compare group 1 of the last regex match with the expected text."""
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise ValueError(f"invalid regex {pattern!r}: {error}") from error
    if compiled.groups < 1:
        raise ValueError(f"regex {pattern!r} must contain a capturing group")

    def score(output: str, case: Case) -> float:
        matches = list(compiled.finditer(output))
        if not matches:
            return 0.0
        group = matches[-1].group(1)
        if group is None:
            return 0.0
        return 1.0 if group.strip().casefold() == _text(case.expected).strip().casefold() else 0.0

    return score


def _parse_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"expected a number, got {value!r}")
    if isinstance(value, int | float):
        return float(value)
    text = _text(value).strip().replace(",", "").replace("$", "")
    try:
        return float(text)
    except ValueError as error:
        raise ValueError(f"expected a number, got {value!r}") from error


def numeric(tolerance: float = 1e-6) -> Scorer:
    """Compare the last number in the answer with the expected number."""

    def score(output: str, case: Case) -> float:
        matches = list(_NUMBER.finditer(output))
        if not matches:
            return 0.0
        found = float(matches[-1].group(0).replace(",", ""))
        want = _parse_number(case.expected)
        return 1.0 if abs(found - want) <= tolerance else 0.0

    return score


def json_field(field: str) -> Scorer:
    """Compare one field of a JSON answer, allowing a fenced code block."""

    def score(output: str, case: Case) -> float:
        text = output.strip()
        fenced = _FENCE.search(text)
        if fenced is not None:
            text = fenced.group(1).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return 0.0
        if not isinstance(parsed, dict) or field not in parsed:
            return 0.0
        return 1.0 if parsed[field] == case.expected else 0.0

    return score


def python(call: str) -> Scorer:
    """Call a user function returning a bool or a score in [0, 1]."""
    fn, _ = load_callable(call)
    try:
        parameters = inspect.signature(fn).parameters.values()
        positional = [
            p
            for p in parameters
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        one_arg = len(positional) == 1
    except (TypeError, ValueError):
        one_arg = False

    def score(output: str, case: Case) -> float:
        raw = fn(output) if one_arg else fn(output, case)
        if isinstance(raw, bool):
            return 1.0 if raw else 0.0
        if not isinstance(raw, int | float):
            raise ValueError(f"python scorer {call!r} returned {raw!r}, expected bool or float")
        value = float(raw)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"python scorer {call!r} returned {raw!r}, expected a score in [0, 1]")
        return value

    return score


_FACTORIES: dict[str, tuple[Callable[..., Scorer], frozenset[str]]] = {
    "exact": (exact, frozenset({"ignore_case"})),
    "contains": (contains, frozenset({"ignore_case"})),
    "regex": (regex, frozenset({"pattern"})),
    "numeric": (numeric, frozenset({"tolerance"})),
    "json_field": (json_field, frozenset({"field"})),
    "python": (python, frozenset({"call"})),
}


def build_scorer(spec: Mapping[str, Any]) -> Scorer:
    """Construct a scorer from a config metric mapping."""
    kind = spec.get("scorer")
    if not isinstance(kind, str) or kind not in _FACTORIES:
        valid = ", ".join(sorted(_FACTORIES))
        raise ValueError(f"unknown scorer {kind!r}; valid scorers: {valid}")
    factory, allowed = _FACTORIES[kind]
    keys = set(spec) - {"scorer", "margin"}
    unknown = sorted(keys - allowed)
    if unknown:
        valid = ", ".join(sorted(allowed))
        raise ValueError(f"unknown key {unknown[0]!r} for scorer {kind!r}; valid keys: {valid}")
    kwargs = {key: spec[key] for key in keys}
    try:
        return factory(**kwargs)
    except TypeError as error:
        raise ValueError(f"invalid arguments for scorer {kind!r}: {error}") from error


__all__ = [
    "Scorer",
    "build_scorer",
    "contains",
    "exact",
    "json_field",
    "numeric",
    "python",
    "regex",
]
