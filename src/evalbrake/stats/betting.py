"""Anytime-valid inference for the mean of a bounded score, by betting.

The question a regression gate asks is "is the mean paired difference below the
allowed margin?". Checking a classical p-value after every case and stopping at
the first p < 0.05 breaks its guarantee. This module replaces the p-value with a
*wealth process*: a fair bet against the null hypothesis. If the null is true the
bettor cannot expect to get rich, and Ville's inequality bounds the probability
that wealth *ever* reaches 1/alpha by alpha. Looking after every case is free.

Construction (Waudby-Smith & Ramdas, "Estimating means of bounded random
variables by betting", JRSS-B 2024). For observations x in [0, 1] and a
hypothesised mean m::

    up_t(m)   = mean_j prod_i (1 + c_j * (x_i / m_i - 1))              large if mean > m
    down_t(m) = mean_j prod_i (1 + c_j * ((1 - x_i) / (1 - m_i) - 1))  large if mean < m

``c_j`` is the fraction of wealth staked. Averaging over a fixed grid of
fractions means there is nothing to tune, and an average of martingales is a
martingale.

What is ``m_i``? If cases are draws from an endless population, ``m_i = m``. An
eval suite is not endless: it has N cases, visited in random order *without
replacement*. If the suite mean is m and the first i-1 scores sum to S, the
remaining cases must average::

    m_i = (N * m - S) / (N - i + 1)

Using that conditional mean targets the quantity people actually want early
stopping to preserve, the verdict of the full run, and the evidence becomes
exact as the last cases arrive. It also needs no i.i.d. assumption about the
cases: the only randomness used is the shuffle, which we control.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["STAKES", "WealthProcess"]

Floats = NDArray[np.float64]

#: Fractions of wealth staked per case; one sub-bettor per entry.
STAKES = np.array([0.01, 0.03, 0.08, 0.2, 0.4, 0.65, 0.9])

_EPS = 1e-9


class WealthProcess:
    """Evidence about the mean of [0, 1] scores, for one or many null means.

    Args:
        means: hypothesised mean(s) ``m`` to bet against.
        population: number of cases in the suite when sampling without
            replacement, or ``None`` to generalise to an infinite population.
    """

    def __init__(self, means: float | Floats, population: int | None) -> None:
        self.means = np.atleast_1d(np.asarray(means, dtype=float))
        if np.any((self.means < 0) | (self.means > 1)):
            raise ValueError("hypothesised means must lie in [0, 1]")
        if population is not None and population < 1:
            raise ValueError("population must be a positive number of cases")
        self.population = population
        self.n = 0
        self.total = 0.0
        shape = (self.means.size, STAKES.size)
        self._log_up = np.zeros(shape)
        self._log_down = np.zeros(shape)

    def _null_mean(self) -> Floats:
        """Mean the *next* case must have if each hypothesis is true."""
        if self.population is None:
            return self.means
        owed: Floats = self.population * self.means - self.total
        return owed / (self.population - self.n)

    def update(self, x: float) -> None:
        """Absorb one score."""
        if not -_EPS <= x <= 1 + _EPS:  # also rejects NaN
            raise ValueError(f"score {x!r} is outside [0, 1]")
        x = min(max(float(x), 0.0), 1.0)
        if self.population is not None and self.n >= self.population:
            raise ValueError("more scores than cases in the suite")
        m = self._null_mean()
        self._log_up += _log_bet(x, m)
        self._log_down += _log_bet(1.0 - x, 1.0 - m)
        self.n += 1
        self.total += x

    def log_up(self) -> Floats:
        """Log evidence that the mean is *above* each hypothesis."""
        return self._with_certainty(self._log_up, direction=+1)

    def log_down(self) -> Floats:
        """Log evidence that the mean is *below* each hypothesis."""
        return self._with_certainty(self._log_down, direction=-1)

    def draws_needed(self, at: int, log_up: float, log_down: float) -> float | None:
        """Forecast the total draws until wealth at grid point ``at`` reaches a threshold.

        Assumes the best sub-bettor keeps its average pace. It must reach the threshold
        times the number of stakes, because wealth is the average over the stakes. None if
        no sub-bettor is ahead.
        """
        needs = [
            self.n * (threshold + np.log(STAKES.size)) / best
            for threshold, best in (
                (log_up, self._log_up[at].max()),
                (log_down, self._log_down[at].max()),
            )
            if best > 0
        ]
        return float(min(needs)) if needs else None

    def _with_certainty(self, log_wealth: Floats, direction: int) -> Floats:
        out = _log_mean_exp(log_wealth)
        if self.population is None:
            # Scores of [0, 1] average 0 (or 1) only if all of them are 0 (or 1). The bets
            # cannot see this, because they sit out at these two means.
            if direction > 0:
                contradicted = (self.means <= _EPS) & (self.total > _EPS)
            else:
                contradicted = (self.means >= 1 - _EPS) & (self.total < self.n - _EPS)
            return np.where(contradicted, np.inf, out)
        # Scores still owed if the hypothesis is true. A negative debt, or one the
        # remaining cases cannot pay, contradicts it with certainty.
        owed = self.population * self.means - self.total
        left = self.population - self.n
        contradicted = owed < -_EPS if direction > 0 else owed > left + _EPS
        return np.where(contradicted, np.inf, out)


def _log_bet(x: float, m: Floats) -> Floats:
    """Log payoff of staking each fraction on "scores run above m"."""
    # m <= 0 means the hypothesis is contradicted or allows only zeros; the
    # certainty check covers both, so the bet sits out instead of dividing by 0.
    safe = np.where(m > _EPS, m, 1.0)
    payoff = np.where(m > _EPS, x / safe - 1.0, 0.0)
    log_payoff: Floats = np.log1p(STAKES[None, :] * payoff[:, None])
    return log_payoff


def _log_mean_exp(a: Floats) -> Floats:
    top = a.max(axis=1)
    mean: Floats = top + np.log(np.exp(a - top[:, None]).mean(axis=1))
    return mean
