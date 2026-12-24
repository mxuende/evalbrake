"""Reproduce every number in docs/study.md. Takes about five minutes; then run write_up.py.

uv run python studies/run_study.py
"""

from __future__ import annotations

import json
from itertools import pairwise, permutations
from pathlib import Path

import numpy as np
from engine import EPS, Entry, Stops, bet, completion_order, load, peek
from scipy.stats import binomtest

HERE = Path(__file__).parent
SEED = 20261224
REPLAYS = 20_000
SHUFFLES = 40
MARGIN = 0.02
IN_FLIGHT = 15  # lookahead of 16 (concurrency 8), minus the case just committed
WORKERS = (8, 32, 128, 500)
BUCKETS = (-1.0, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 1.0)


def rate(hits: np.ndarray) -> dict[str, float]:
    """A proportion with its 95% Clopper-Pearson interval."""
    k, n = int(hits.sum()), int(hits.size)
    ci = binomtest(k, n).proportion_ci()
    return {"rate": k / n, "low": float(ci.low), "high": float(ci.high)}


def error_rates(models: list[Entry], rng: np.random.Generator) -> list[dict]:
    """How often does each method reach a verdict the full suite contradicts?

    The hardest honest test: per pair of real models the margin is set so that the
    full-suite verdict is decided by a single case. ``wrong_fail`` puts the candidate
    exactly on the allowed margin (it should pass), ``wrong_pass`` one case beyond it.
    """
    pairs = [
        (a, b) for a, b in permutations(models, 2) if 0 < a.passed.mean() - b.passed.mean() <= 0.10
    ]
    rows = []
    for error in ("wrong_fail", "wrong_pass"):
        for workers in WORKERS:
            shuffled = np.empty((REPLAYS, 500), dtype=np.int8)
            finished = np.empty_like(shuffled)
            margin = np.empty(REPLAYS)
            for r in range(REPLAYS):
                a, b = pairs[rng.integers(len(pairs))]
                order = rng.permutation(500)
                d = (b.passed - a.passed)[order]
                shuffled[r] = d
                finished[r] = d[completion_order(b.calls[order], workers)]
                margin[r] = -d.mean() - (error == "wrong_pass") / 500
            for method, stops in (
                ("evalbrake", bet(shuffled, margin)),
                ("evalbrake, completion order", bet(finished, margin)),
                ("p-value peeking", peek(shuffled, margin)),
                ("p-value peeking, completion order", peek(finished, margin)),
            ):
                wrong = stops.failed if error == "wrong_fail" else stops.passed
                rows.append({"error": error, "workers": workers, "method": method, **rate(wrong)})
    return rows


def savings(models: list[Entry], rng: np.random.Generator) -> dict:
    """Swap every model for every other one under a 2-point margin and count the bill."""
    pairs = list(permutations(models, 2))
    use = np.empty((len(pairs), SHUFFLES))
    spend, use_infinite = np.empty_like(use), np.empty_like(use)
    undecided = np.empty_like(use)
    correct = np.empty_like(use, dtype=bool)
    gap = np.array([b.passed.mean() - a.passed.mean() for a, b in pairs])
    for p, (a, b) in enumerate(pairs):
        orders = np.array([rng.permutation(500) for _ in range(SHUFFLES)])
        diffs = (b.passed - a.passed)[orders]
        stops: Stops = bet(diffs, np.array(MARGIN))
        infinite = bet(diffs, np.array(MARGIN), finite=False)
        paid = np.minimum(stops.n + IN_FLIGHT * (stops.n < 500), 500)
        bill = b.cost[orders].cumsum(axis=1)[np.arange(SHUFFLES), paid - 1]
        use[p] = stops.n / 500
        spend[p] = bill / b.cost.sum()
        use_infinite[p] = infinite.n / 500
        undecided[p] = ~(infinite.passed | infinite.failed)
        correct[p] = stops.passed == (gap[p] >= -MARGIN - EPS)

    def summary(mask: np.ndarray) -> dict:
        return {
            "pairs": int(mask.sum()),
            "median_cases": float(np.median(use[mask])),
            "mean_cases": float(use[mask].mean()),
            "mean_spend": float(spend[mask].mean()),
            "agreement": float(correct[mask].mean()),
            "population_undecided": float(undecided[mask].mean()),
            "population_mean_cases": float(use_infinite[mask].mean()),
        }

    buckets = [
        {"from": lo, "to": hi, **summary((gap >= lo - EPS) & (gap < hi - EPS))}
        for lo, hi in pairwise(BUCKETS)
    ]
    full = np.array([b.cost.sum() for _, b in pairs])
    return {
        "buckets": buckets,
        "all": summary(np.ones(len(pairs), dtype=bool)),
        "close": summary(np.abs(gap) <= 0.05 + EPS),
        "full_bill_usd": float(full.sum()),
        "stopped_bill_usd": float((spend.mean(axis=1) * full).sum()),
    }


def leaderboard(entries: list[Entry]) -> dict:
    """Which leaderboard gaps are distinguishable from noise? Exact McNemar, two-sided."""

    def p_value(a: Entry, b: Entry) -> float:
        wins, losses = int((a.passed > b.passed).sum()), int((a.passed < b.passed).sum())
        return 1.0 if wins + losses == 0 else float(binomtest(wins, wins + losses).pvalue)

    top = entries[:50]
    leader = [p_value(top[0], e) for e in entries[1:]]
    adjacent = [p_value(a, b) for a, b in pairwise(top)]
    tied = [i for i, p in enumerate(leader) if p >= 0.05]
    return {
        "entries": len(entries),
        "leader": top[0].name,
        "adjacent_top50_pairs": len(adjacent),
        "adjacent_top50_significant": sum(p < 0.05 for p in adjacent),
        "tied_with_leader": len(tied),
        "lowest_tied_rank": tied[-1] + 2,
        "lowest_tied_gap": float(top[0].passed.mean() - entries[tied[-1] + 1].passed.mean()),
    }


def slow_cases_fail(models: list[Entry]) -> dict:
    corr = [float(np.corrcoef(m.calls, m.passed)[0, 1]) for m in models]
    fast = [m.passed[np.argsort(m.calls, kind="stable")[:125]].mean() for m in models]
    slow = [m.passed[np.argsort(m.calls, kind="stable")[-125:]].mean() for m in models]
    return {
        "models": len(models),
        "negative": sum(c < 0 for c in corr),
        "median_correlation": float(np.median(corr)),
        "fastest_quarter_pass_rate": float(np.mean(fast)),
        "slowest_quarter_pass_rate": float(np.mean(slow)),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    entries, models = load()
    results = {
        "seed": SEED,
        "replays": REPLAYS,
        "slow_cases_fail": slow_cases_fail(models),
        "error_rates": error_rates(models, rng),
        "savings": savings(models, rng),
        "leaderboard": leaderboard(entries),
    }
    out = HERE / "results.json"
    out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
