"""Plain data passed between the evaluator, the runner, the gate and the reports."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Case:
    """One item of an eval suite."""

    id: str
    input: Any
    expected: Any = None
    meta: dict[str, Any] = field(default_factory=dict)
    #: How often this case was drawn before in this comparison. Set by the runner when the
    #: estimand is "reruns", where every draw needs a new run; None otherwise.
    run: int | None = None


@dataclass(frozen=True)
class Outcome:
    """What one system did on one case. Every score lies in [0, 1], higher is better."""

    scores: dict[str, float]
    output: str | None = None
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False


#: Runs one system on one case. Raises if no trustworthy outcome could be obtained.
Evaluate = Callable[[Case], Coroutine[Any, Any, Outcome]]
