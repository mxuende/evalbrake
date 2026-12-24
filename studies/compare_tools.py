"""Run evalbrake, evalsig and wald on identical streams, through their public APIs.

    uv run --group compare python studies/compare_tools.py

Two questions are asked, because the tools were built for different ones:

* population: "is the candidate worse on cases like these?" Streams are drawn with
  replacement. This is the question evalsig and wald answer.
* suite: "what will the full run of these 500 cases say?" Streams are shuffles. Only
  evalbrake's default mode uses the fact that the suite is finite, so an advantage here
  is by design and says nothing about the quality of the other two.

All tools get alpha = 0.05 and see one case at a time. evalsig and wald report evidence in
one direction per test, so each runs one test for "worse" and one for "not worse", as its
documentation suggests. evalsig keeps its default warm-up of 30 cases and wald its default
betting strategy.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import permutations
from pathlib import Path

import numpy as np
from engine import EPS, bet, load
from evalsig.inference.sequential import sequential_gate
from scipy.stats import binomtest
from wald import EProcess

HERE = Path(__file__).parent
SEED = 4242
STREAMS = 1_000
MARGIN = 0.02

Tool = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def evalbrake(finite: bool) -> Tool:
    def run(diffs: np.ndarray, margins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stops = bet(diffs, margins, finite=finite)
        return stops.n, stops.passed.astype(int) - stops.failed.astype(int)

    return run


def one_by_one(first_alarm: Callable[[np.ndarray, float, str], int | None]) -> Tool:
    """Lift "when do you first report evidence in this direction?" to a two-sided gate."""

    def run(diffs: np.ndarray, margins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = diffs.shape[1]
        used, verdict = np.full(len(diffs), size), np.zeros(len(diffs), dtype=int)
        for i, (row, margin) in enumerate(zip(diffs.astype(float), margins, strict=True)):
            up, down = (first_alarm(row, float(margin), side) for side in ("greater", "less"))
            if up is not None or down is not None:
                used[i] = min(up or size + 1, down or size + 1)
                verdict[i] = 1 if (up or size + 1) < (down or size + 1) else -1
        return used, verdict

    return run


def evalsig_alarm(row: np.ndarray, margin: float, side: str) -> int | None:
    out = sequential_gate(row + margin, alpha=0.05, alternative=side)
    return out.n_pairs if out.stopped else None


def wald_alarm(row: np.ndarray, margin: float, side: str) -> int | None:
    test = EProcess(null_mean=(1 - margin) / 2, alpha=0.05, side=side)
    status = test.update_until_reject(((row + 1) / 2).tolist())
    return status.n if status.rejected else None


TOOLS: dict[str, Tool] = {
    "evalbrake (suite)": evalbrake(True),
    "evalbrake (population)": evalbrake(False),
    "evalsig 0.1.2": one_by_one(evalsig_alarm),
    "wald 0.5.1": one_by_one(wald_alarm),
}


def main() -> None:
    rng = np.random.default_rng(SEED)
    _, models = load()
    pairs = [
        (b.passed - a.passed)
        for a, b in permutations(models, 2)
        if abs(a.passed.mean() - b.passed.mean()) <= 0.10
    ]
    worse = [d for d in pairs if d.mean() < 0]

    def streams(pool: list[np.ndarray], replace: bool) -> tuple[np.ndarray, np.ndarray]:
        picked = [pool[i] for i in rng.integers(len(pool), size=STREAMS)]
        rows = np.array([d[rng.choice(500, 500, replace=replace)] for d in picked])
        return rows, np.array([d.mean() for d in picked])

    results: dict[str, list[dict]] = {}
    for question, replace in (("population", True), ("suite", False)):
        on_margin, true = streams(worse, replace)
        typical, effect = streams(pairs, replace)
        rows = []
        for name, tool in TOOLS.items():
            if question == "population" and "suite" in name:
                continue
            _, at_margin = tool(on_margin, -true)
            used, verdict = tool(typical, np.full(STREAMS, MARGIN))
            should_pass = effect >= -MARGIN - EPS
            wrong = np.where(should_pass, verdict == -1, verdict == 1)
            alarms = int((at_margin == -1).sum())
            ci = binomtest(alarms, STREAMS).proportion_ci()
            rows.append(
                {
                    "tool": name,
                    "false_alarm_on_margin": alarms / STREAMS,
                    "false_alarm_ci": [float(ci.low), float(ci.high)],
                    "decided": float((verdict != 0).mean()),
                    "wrong": float(wrong.mean()),
                    "mean_cases": float(used.mean()),
                }
            )
            print(question, rows[-1])
        results[question] = rows
    out = HERE / "compare_tools.json"
    body = {"seed": SEED, "streams": STREAMS, "margin": MARGIN, "results": results}
    out.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
