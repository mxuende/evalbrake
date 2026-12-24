"""The regression gate: turns a stream of paired scores into PASS or FAIL.

For every metric let ``d`` be candidate score minus baseline score, averaged over
the suite. The gate decides between

* FAIL: ``d < -margin``, the candidate is worse by more than you tolerate
* PASS: ``d >= -margin``

and stops as soon as either is proven. ``alpha`` bounds each kind of mistake: the
chance of ever failing a candidate that should pass, and the chance of ever passing
one that should fail. Both hold no matter how often, or when, you look.

What "averaged over the suite" means depends on the estimand:

* ``suite`` (default): the scores one full run gives. Exact for that run, but another
  full run of the same two systems may give another verdict.
* ``reruns``: the long-run mean score on these cases, the average over endlessly many
  runs. Every step draws one case uniformly at random, *with* replacement, and runs both
  systems on it afresh. Let ``b_i`` and ``c_i`` be the long-run means on case ``i``. Given
  everything seen so far, the next difference has mean ``average(c_i - b_i) = d``: the
  draw ignores the past, and a fresh run has the same mean whatever happened before.
  Betting against ``d = -margin`` is then a fair game at every step, and Ville's
  inequality bounds the chance that it ever pays 1/alpha by alpha. Cases may differ in
  any way and need not be independent. What is assumed: the long-run means do not change
  during the comparison, and new runs do not depend on old results.
* ``population``: the mean over an endless supply of cases like these.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .stats.betting import WealthProcess

_EPS = 1e-9
ESTIMANDS = ("suite", "reruns", "population")
DEFAULT_RERUNS = 5  # default limit for "reruns", in multiples of the suite

_GRID = 401  # resolution of the confidence interval: 0.5 percentage points


class Verdict(StrEnum):
    RUNNING = "running"
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Metric:
    name: str
    margin: float = 0.02

    def __post_init__(self) -> None:
        if not 0 <= self.margin < 1:
            raise ValueError(f"margin for {self.name!r} must be in [0, 1)")


@dataclass(frozen=True)
class MetricState:
    """Everything known about one metric after ``n`` cases."""

    name: str
    margin: float
    verdict: Verdict
    n: int
    baseline_mean: float
    candidate_mean: float
    diff: float
    ci_low: float
    ci_high: float
    decided_at: int | None


class MetricGate:
    """Sequential test of one metric. Use :class:`Gate` unless you need just one."""

    def __init__(
        self, metric: Metric, population: int | None, alpha_pass: float, alpha_fail: float
    ) -> None:
        self.metric = metric
        self.population = population
        self._log_pass = math.log(1 / alpha_pass)
        self._log_fail = math.log(1 / alpha_fail)
        # Differences in [-1, 1] are rescaled to [0, 1]. The threshold is a member of
        # the grid, so the interval and the verdict can never contradict each other.
        self._threshold = (1 - metric.margin) / 2
        self._grid = np.union1d(np.linspace(0, 1, _GRID), [self._threshold])
        self._at = int(np.searchsorted(self._grid, self._threshold))
        self._wealth = WealthProcess(self._grid, population)
        self._low, self._high = 0.0, 1.0
        self._baseline = self._candidate = 0.0
        self.verdict = Verdict.RUNNING
        self.decided_at: int | None = None
        self.trace: list[tuple[int, float, float, float]] = []

    def observe(self, baseline: float, candidate: float) -> Verdict:
        for score in (baseline, candidate):
            if not -_EPS <= score <= 1 + _EPS:
                raise ValueError(f"{self.metric.name}: score {score!r} is outside [0, 1]")
        w = self._wealth
        w.update((candidate - baseline + 1) / 2)
        self._baseline += baseline
        self._candidate += candidate

        above = w.log_up() >= self._log_pass  # mean proven above this grid point
        below = w.log_down() >= self._log_fail  # mean proven below this grid point
        # Intersecting over time is legitimate: the guarantee covers all n at once.
        first_open = int(np.argmin(above)) if not above.all() else above.size
        if first_open > 0:
            self._low = max(self._low, float(self._grid[first_open - 1]))
        last_open = int(np.argmin(below[::-1])) if not below.all() else below.size
        if last_open > 0:
            self._high = min(self._high, float(self._grid[below.size - last_open]))

        done = self.population is not None and w.n == self.population
        if done:
            self._low = self._high = w.total / w.n
        if self.verdict is Verdict.RUNNING:
            if above[self._at]:
                self._decide(Verdict.PASS)
            elif below[self._at]:
                self._decide(Verdict.FAIL)
            elif done:  # every case has been seen, so there is nothing left to infer
                regressed = w.total / w.n < self._threshold - _EPS
                self._decide(Verdict.FAIL if regressed else Verdict.PASS)
        self.trace.append((w.n, 2 * w.total / w.n - 1, 2 * self._low - 1, 2 * self._high - 1))
        return self.verdict

    def _decide(self, verdict: Verdict) -> None:
        self.verdict = verdict
        self.decided_at = self._wealth.n

    def state(self) -> MetricState:
        n = self._wealth.n
        mean = (lambda total: total / n) if n else (lambda total: math.nan)
        return MetricState(
            name=self.metric.name,
            margin=self.metric.margin,
            verdict=self.verdict,
            n=n,
            baseline_mean=mean(self._baseline),
            candidate_mean=mean(self._candidate),
            diff=mean(self._candidate - self._baseline),
            ci_low=2 * self._low - 1,
            ci_high=2 * self._high - 1,
            decided_at=self.decided_at,
        )

    def forecast(self) -> float | None:
        """Rough number of draws in total until a verdict, if the pace so far holds."""
        if self.verdict is not Verdict.RUNNING:
            return self.decided_at
        return self._wealth.draws_needed(self._at, self._log_pass, self._log_fail)


class Gate:
    """Sequential test of one or more metrics on the same stream of cases.

    The candidate passes only if every metric passes, which needs no multiplicity
    correction. It fails if any metric fails, which does: that side is tested at
    ``alpha / number of metrics``.

    Args:
        metrics: what to guard, each with its own tolerated drop.
        suite_size: number of cases in the suite.
        alpha: bound on each kind of wrong verdict.
        estimand: ``"suite"`` predicts the verdict of the full run of this suite;
            ``"reruns"`` compares long-run mean scores on this suite, for systems whose
            results change from run to run; ``"population"`` generalises to unseen cases
            like these. The last two are harder questions and may end INCONCLUSIVE.
        max_pairs: only for ``"reruns"``: give up after this many draws. Default: five
            times the suite. The limit never affects the guarantee.
    """

    def __init__(
        self,
        metrics: Sequence[Metric],
        suite_size: int,
        alpha: float = 0.05,
        estimand: str = "suite",
        max_pairs: int | None = None,
    ) -> None:
        if not metrics:
            raise ValueError("a gate needs at least one metric")
        if len({m.name for m in metrics}) != len(metrics):
            raise ValueError("metric names must be unique")
        if not 0 < alpha < 0.5:
            raise ValueError("alpha must be in (0, 0.5)")
        if estimand not in ESTIMANDS:
            raise ValueError(f"estimand must be one of: {', '.join(ESTIMANDS)}")
        if suite_size < 1:
            raise ValueError("the suite is empty")
        if max_pairs is not None and estimand != "reruns":
            raise ValueError("max_pairs only applies to the estimand 'reruns'")
        if max_pairs is not None and max_pairs < 1:
            raise ValueError("max_pairs must be at least 1")
        self.suite_size = suite_size
        self.alpha = alpha
        self.estimand = estimand
        #: Most pairs of outcomes this gate will look at.
        self.limit = suite_size
        if estimand == "reruns":
            self.limit = DEFAULT_RERUNS * suite_size if max_pairs is None else max_pairs
        self.n = 0
        population = suite_size if estimand == "suite" else None
        self.metrics = [MetricGate(m, population, alpha, alpha / len(metrics)) for m in metrics]

    def observe(self, baseline: Mapping[str, float], candidate: Mapping[str, float]) -> Verdict:
        """Absorb one case and return the current verdict."""
        for m in self.metrics:
            for side, scores in (("baseline", baseline), ("candidate", candidate)):
                if m.metric.name not in scores:
                    raise ValueError(f"{side} outcome has no score named {m.metric.name!r}")
        for m in self.metrics:
            m.observe(baseline[m.metric.name], candidate[m.metric.name])
        self.n += 1
        return self.verdict

    @property
    def verdict(self) -> Verdict:
        verdicts = {m.verdict for m in self.metrics}
        if Verdict.FAIL in verdicts:
            return Verdict.FAIL
        if verdicts == {Verdict.PASS}:
            return Verdict.PASS
        return Verdict.INCONCLUSIVE if self.n >= self.limit else Verdict.RUNNING

    def forecast(self) -> int | None:
        """Rough number of draws in total until every metric is decided.

        Only for ``"reruns"``, where more draws are always possible. None if at least one
        metric gives no indication yet. A forecast, not a bound: see docs/rerun-report.md
        for how far off it was on real data.
        """
        if self.estimand != "reruns" or not self.n:
            return None
        needs = [m.forecast() for m in self.metrics]
        known = [n for n in needs if n is not None]
        return math.ceil(max(known)) if len(known) == len(needs) else None
