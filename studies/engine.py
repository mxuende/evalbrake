"""Vectorised replays of the gate, so millions of case evaluations take seconds.

``tests/test_studies.py`` checks that this fast path and the production gate stop at
the same case with the same verdict.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evalbrake.stats.betting import STAKES

DATA = Path(__file__).parent / "data" / "swebench_verified.json"
EPS = 1e-9


@dataclass(frozen=True)
class Entry:
    name: str
    passed: np.ndarray
    cost: np.ndarray | None
    calls: np.ndarray | None

    @property
    def model(self) -> str:
        return self.name.split("_")[-1]


def load() -> tuple[list[Entry], list[Entry]]:
    """All usable leaderboard entries, and the same-scaffold ones with cost data.

    An entry with zero resolved instances or with instances missing upstream is an
    upload problem, not a measurement, and is left out.
    """
    everything, priced = [], []
    for e in json.loads(DATA.read_text(encoding="utf-8"))["entries"]:
        if e["resolved"] == 0 or e.get("missing"):
            continue
        entry = Entry(
            e["name"],
            np.array([int(b) for b in e["bits"]]),
            np.array(e["cost"]) if "cost" in e else None,
            np.array(e["calls"]) if "calls" in e else None,
        )
        everything.append(entry)
        if entry.cost is not None:
            priced.append(entry)
    return everything, priced


@dataclass(frozen=True)
class Stops:
    n: np.ndarray  #: cases used by each replay
    passed: np.ndarray  #: verdict was PASS
    failed: np.ndarray  #: verdict was FAIL


def bet(
    diffs: np.ndarray, margin: np.ndarray, *, finite: bool = True, alpha: float = 0.05
) -> Stops:
    """Replay the gate on ``diffs[replay, case]``, each row in the order it was committed."""
    reps, size = diffs.shape
    m0 = (1 - np.broadcast_to(margin, reps)) / 2
    x = (diffs + 1) / 2
    log_up = np.zeros((reps, STAKES.size))
    log_down = np.zeros((reps, STAKES.size))
    total = np.zeros(reps)
    stop = np.full(reps, size)
    verdict = np.zeros(reps, dtype=int)
    need = np.log(1 / alpha)
    for i in range(size):
        m = (size * m0 - total) / (size - i) if finite else m0
        xi = x[:, i]
        for log_w, value, mean in ((log_up, xi, m), (log_down, 1 - xi, 1 - m)):
            ok = mean > EPS
            payoff = np.where(ok, value / np.where(ok, mean, 1.0) - 1, 0.0)
            log_w += np.log1p(STAKES * payoff[:, None])
        total += xi
        up = np.log(np.exp(log_up).mean(axis=1)) >= need
        down = np.log(np.exp(log_down).mean(axis=1)) >= need
        if finite:
            owed = size * m0 - total
            up |= owed < -EPS
            down |= owed > size - i - 1 + EPS
            if i == size - 1:
                up |= owed <= EPS
                down |= owed > EPS
        new = verdict == 0
        stop[new & (up | down)] = i + 1
        verdict[new & up] = 1
        verdict[new & down & ~up] = -1
    return Stops(stop, verdict == 1, verdict == -1)


def peek(diffs: np.ndarray, margin: np.ndarray, *, z: float = 1.645, first: int = 20) -> Stops:
    """What people do by hand: a paired z-test after every case, stop once p < 0.05."""
    reps, size = diffs.shape
    n = np.arange(1, size + 1)
    mean = diffs.cumsum(axis=1) / n
    var = (diffs.astype(float) ** 2).cumsum(axis=1) / n - mean**2
    se = np.sqrt(np.maximum(var, 0) / n)
    gap = mean + np.broadcast_to(margin, reps)[:, None]
    looks = (n >= first) & (se > 0)
    up, down = looks & (gap > z * se), looks & (gap < -z * se)
    hit = up | down
    first_hit = np.where(hit.any(axis=1), hit.argmax(axis=1), size - 1)
    rows = np.arange(reps)
    full = gap[:, -1] >= -EPS
    decided = hit.any(axis=1)
    passed = np.where(decided, up[rows, first_hit], full)
    return Stops(first_hit + 1, passed, ~passed)


def completion_order(duration: np.ndarray, workers: int) -> np.ndarray:
    """Order in which cases finish when ``workers`` pull them from a queue in index order."""
    busy: list[tuple[float, int]] = []
    done: list[int] = []
    for case, d in enumerate(duration):
        now = 0.0
        if len(busy) == workers:
            now, finished = heapq.heappop(busy)
            done.append(finished)
        heapq.heappush(busy, (now + float(d), case))
    return np.array(done + [heapq.heappop(busy)[1] for _ in range(len(busy))])
