"""Answer the questions fixed in PROTOCOL.md and write ranks/results.json.

uv run python ranks/analyze.py
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import date
from fractions import Fraction
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
SEED = 20261225
ALPHA = 0.05
EQUAL = 0.02  # "practically equal" means within two points
DRAWS = 4_000
#: Records dated before a board existed were filled in later and never stood as records.
LAUNCHED = {
    "swebench-test": "2023-10-10",
    "swebench-lite": "2024-03-19",
    "swebench-verified": "2024-08-13",
    "multi-swe-bench": "2025-04-03",
    "terminal-bench": "2025-11-07",
}
#: First day on which a record counts in the public history; see deviation 8 of the protocol.
PUBLIC_SINCE = LAUNCHED | {"terminal-bench": "2026-02-06"}  # the day after its first known leader
CHECK_RUNS, CHECK_DRAWS = 400, 1_000


@dataclass
class Board:
    key: str
    title: str
    licence: str | None
    commit: str
    names: list[str]
    dates: list[str | None]
    score: np.ndarray  #: systems x items, share of tries that passed
    tries: np.ndarray
    cluster: np.ndarray | None  #: cluster index of every item
    cluster_names: list[str]
    excluded: dict[str, str]
    items: list[str] = field(default_factory=list)
    published: list[str | None] = field(default_factory=list)

    @cached_property
    def mean(self) -> np.ndarray:
        return self.score.mean(axis=1)

    @cached_property
    def order(self) -> list[int]:
        return sorted(range(len(self.names)), key=lambda i: (-self.mean[i], self.names[i]))


@cache
def unrounded(stored: float) -> float:
    """Undo the rounding of the data files: 0.333333 is one third."""
    return float(Fraction(stored).limit_denominator(60))


def load_boards() -> list[Board]:
    boards = []
    for path in sorted((HERE / "data").rglob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        size = len(d["items"])
        tries = np.array([np.broadcast_to(s["tries"], size) for s in d["systems"]])
        cluster = d["cluster_of"]
        boards.append(
            Board(
                path.stem,
                d["title"],
                d["licence"],
                d["commit"],
                [s["name"] for s in d["systems"]],
                [s["date"] for s in d["systems"]],
                np.array([[unrounded(p) for p in s["passes"]] for s in d["systems"]]) / tries,
                tries,
                None if cluster is None else np.array(cluster),
                d["clusters"] or [],
                d["excluded"],
                d["items"],
                [s["published"] for s in d["systems"]],
            )
        )
    return boards


# --- paired tests ---------------------------------------------------------------------------


def sign_flip(d: np.ndarray) -> float:
    """Exact one-sided p-value for "the mean difference is positive".

    Under the null each item's difference is as likely to favour either system. For pass/fail
    data this is the exact McNemar test. Differences are put on an integer grid so that
    the null distribution of their sum can be built by convolution.
    """
    d = d[np.abs(d) > 1e-12]
    if d.size == 0:
        return 1.0
    if np.ptp(np.abs(d)) < 1e-12:  # pass/fail data: the number of wins is binomial
        return float(stats.binom.sf(int((d > 0).sum()) - 1, d.size, 0.5))
    for scale in range(1, 5041):
        steps = np.rint(d * scale)
        if np.abs(d * scale - steps).max() < 1e-6:
            break
    else:
        raise ValueError("differences do not share a common denominator")
    sizes = np.abs(steps).astype(int)
    reach = int(sizes.sum())
    ways = np.zeros(2 * reach + 1)
    ways[reach] = 1.0
    for s in sizes:
        ways = 0.5 * (np.roll(ways, s) + np.roll(ways, -s))
    return float(min(1.0, ways[reach + int(steps.sum()) :].sum()))


def standard_error(d: np.ndarray, cluster: np.ndarray | None = None) -> float:
    """Standard error of the mean of ``d``, allowing correlation within clusters."""
    if cluster is None:
        return float(d.std(ddof=1) / math.sqrt(d.size))
    sums = np.bincount(cluster, weights=d - d.mean())
    return float(math.sqrt(sums.size / (sums.size - 1) * (sums**2).sum()) / d.size)


# --- question 1: records --------------------------------------------------------------------


def record_history(board: Board, per_day: bool = True) -> list[tuple[int, int]]:
    """Pairs (new holder, replaced holder), in order."""
    dated = sorted(
        (i for i in range(len(board.names)) if board.dates[i]),
        key=lambda i: (
            board.dates[i],
            -board.mean[i] if per_day else board.mean[i],
            board.names[i],
        ),
    )
    events, holder, day = [], dated[0], board.dates[dated[0]]
    for i in dated[1:]:
        if per_day and board.dates[i] == day:
            continue  # the day's best came first
        day = board.dates[i]
        if board.mean[i] > board.mean[holder] + 1e-12:
            events.append((i, holder))
            holder = i
    return events


def compare(board: Board, new: int, old: int) -> dict[str, Any]:
    d = board.score[new] - board.score[old]
    gap, se = float(d.mean()), standard_error(d)
    p = sign_flip(d)
    low, high = gap - 1.645 * se, gap + 1.645 * se
    verdict = "separated" if p < ALPHA else "unresolved"
    if verdict == "unresolved" and low >= -EQUAL and high <= EQUAL:
        verdict = "practically equal"
    out: dict[str, Any] = {
        "date": board.dates[new],
        "new": board.names[new],
        "old": board.names[old],
        "new_score": float(board.mean[new]),
        "old_score": float(board.mean[old]),
        "gap": gap,
        "low": low,
        "high": high,
        "p": p,
        "verdict": verdict,
        "wins": int((d > 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
    }
    if board.cluster is not None:
        t = gap / max(standard_error(d, board.cluster), 1e-12)
        out["p_clustered"] = float(stats.t.sf(t, board.cluster.max()))
    return out


def confirmed_steps(board: Board, events: list[tuple[int, int]]) -> list[int]:
    """Records separated from the last confirmed record, not just from the previous one."""
    if not events:
        return []
    chain = [events[0][1]]
    for new, _ in events:
        if sign_flip(board.score[new] - board.score[chain[-1]]) < ALPHA:
            chain.append(new)
    return chain


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (p.size - np.arange(p.size)))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def drop_each_cluster(board: Board, events: list[tuple[int, int]]) -> dict[str, int]:
    """Separated records among the same events when one repository is left out."""
    counts = {}
    for c, name in enumerate(board.cluster_names):
        keep = board.cluster != c
        ps = [sign_flip((board.score[a] - board.score[b])[keep]) for a, b in events]
        counts[name] = sum(p < ALPHA for p in ps)
    return counts


def records(board: Board) -> dict[str, Any]:
    events = record_history(board)
    rows = [compare(board, new, old) for new, old in events]
    chain = confirmed_steps(board, events)
    every = record_history(board, per_day=False)
    every_p = [sign_flip(board.score[a] - board.score[b]) for a, b in every]
    p = np.array([r["p"] for r in rows])
    out: dict[str, Any] = {
        "events": rows,
        "separated": int((p < ALPHA).sum()),
        "separated_two_sided": int((2 * p < ALPHA).sum()),
        "separated_holm": int((holm(p) < ALPHA).sum()) if rows else 0,
        "practically_equal": sum(r["verdict"] == "practically equal" for r in rows),
        "confirmed_steps": len(chain) - 1 if chain else 0,
        "confirmed_chain": [
            {"name": board.names[i], "date": board.dates[i], "score": float(board.mean[i])}
            for i in chain
        ],
        "every_submission": {"records": len(every), "separated": sum(q < ALPHA for q in every_p)},
    }
    if board.key in LAUNCHED:
        live = [r for r in rows if r["date"] >= LAUNCHED[board.key]]
        out["since_launch"] = {
            "date": LAUNCHED[board.key],
            "records": len(live),
            "separated": sum(r["verdict"] == "separated" for r in live),
        }
    if board.cluster is not None:
        out["separated_clustered"] = sum(r["p_clustered"] < ALPHA for r in rows)
        out["separated_without_cluster"] = drop_each_cluster(board, events)
    return out


def public_history(board: Board) -> dict[str, Any]:
    """Records in the order in which entries became public, from the day the board was."""
    known = [seen or sent for seen, sent in zip(board.published, board.dates, strict=True)]
    public = replace(board, dates=known)
    since = PUBLIC_SINCE[board.key]
    events = [(a, b) for a, b in record_history(public) if known[a] >= since]
    rows = [compare(public, new, old) for new, old in events]
    chain = confirmed_steps(public, events)
    return {
        "since": since,
        "events": rows,
        "separated": sum(r["verdict"] == "separated" for r in rows),
        "separated_two_sided": sum(2 * r["p"] < ALPHA for r in rows),
        "practically_equal": sum(r["verdict"] == "practically equal" for r in rows),
        "confirmed_steps": max(0, len(chain) - 1),
        "confirmed_chain": [
            {"name": public.names[i], "date": known[i], "score": float(public.mean[i])}
            for i in chain
        ],
    }


# --- retest: does a verdict hold on other tasks? --------------------------------------------


def undated(name: str) -> str:
    return re.sub(r"^\d{8}_", "", name).lower()


def shared_systems(small: Board, large: Board, full_name: bool = False) -> list[tuple[int, int]]:
    """Entries of the same system on both boards: the same folder name, or the same name with
    another date in front. If several fit, the closest date wins."""

    def distance(name: str, other: str) -> int:
        days = [date.fromisoformat(f"{n[:4]}-{n[4:6]}-{n[6:8]}") for n in (name, other)]
        return abs((days[0] - days[1]).days)

    pairs: list[tuple[int, int]] = []
    for i, name in enumerate(small.names):
        fits = [other for other in large.names if undated(other) == undated(name)]
        if full_name:
            fits = [other for other in fits if other == name]
        if fits:
            pairs.append((i, large.names.index(min(fits, key=lambda other: distance(name, other)))))
    # Resubmissions of one system must not be paired with the same entry twice.
    best: dict[int, tuple[int, int]] = {}
    for i, j in pairs:
        if j not in best or distance(small.names[i], large.names[j]) < best[j][0]:
            best[j] = (distance(small.names[i], large.names[j]), i)
    return sorted((i, j) for j, (_, i) in best.items())


def share_ahead(rows: list[dict[str, Any]], weight: np.ndarray) -> float:
    w = np.array([weight[r["i"]] * weight[r["j"]] for r in rows], dtype=float)
    same = np.array([r["retest_gap"] > 0 for r in rows])
    return float(w[same].sum() / w.sum()) if w.sum() else math.nan


def summarise(rows: list[dict[str, Any]], systems: int, rng: np.random.Generator) -> dict[str, Any]:
    if not rows:
        return {"pairs": 0}
    without = [share_ahead(rows, np.arange(systems) != k) for k in range(systems)]
    draws = rng.multinomial(systems, np.full(systems, 1 / systems), size=DRAWS)
    shares = [share_ahead(rows, w) for w in draws]
    return {
        "pairs": len(rows),
        "same_order": sum(r["retest_gap"] > 0 for r in rows),
        "tied": sum(r["retest_gap"] == 0 for r in rows),
        "same_order_significant": sum(r["retest_p"] < ALPHA for r in rows),
        "reversed_significant": sum(r["reversed_p"] < ALPHA for r in rows),
        "share": share_ahead(rows, np.ones(systems)),
        "leave_one_out": [float(np.nanmin(without)), float(np.nanmax(without))],
        "interval": [float(q) for q in np.nanquantile(shares, [0.025, 0.975])],
        "median_gap": float(np.median([r["gap"] for r in rows])),
    }


def retest(
    small: Board,
    large: Board,
    full_name: bool = False,
    same_run: bool = False,
    two_sided: bool = False,
) -> dict[str, Any]:
    """Compare systems on the small board, then again on the items only the large one has."""
    common = [i for i in small.items if i in set(large.items)]
    at = {item: k for k, item in enumerate(large.items)}
    fresh = [k for item, k in at.items() if item not in set(small.items)]
    here = [small.items.index(i) for i in common]
    there = [at[i] for i in common]
    pairs, agreement = [], {}
    for i, j in shared_systems(small, large, full_name):
        agree = float((small.score[i, here] == large.score[j, there]).mean())
        if not same_run or agree >= 0.95:
            pairs.append((i, j))
            agreement[small.names[i]] = agree
    rows = []
    for a in range(len(pairs)):
        for b in range(a):
            high, low = (a, b) if small.mean[pairs[a][0]] > small.mean[pairs[b][0]] else (b, a)
            first = small.score[pairs[high][0]] - small.score[pairs[low][0]]
            if abs(first.mean()) < 1e-12:
                continue
            again = (large.score[pairs[high][1]] - large.score[pairs[low][1]])[fresh]
            p = sign_flip(first) * (2 if two_sided else 1)
            rows.append(
                {
                    "i": high,
                    "j": low,
                    "higher": small.names[pairs[high][0]],
                    "lower": small.names[pairs[low][0]],
                    "gap": float(first.mean()),
                    "p": p,
                    "retest_gap": float(again.mean()),
                    "retest_p": sign_flip(again),
                    "reversed_p": sign_flip(-again),
                }
            )
    rng = np.random.default_rng(SEED)
    clear = [r for r in rows if r["p"] < ALPHA]
    close = [r for r in rows if r["p"] >= ALPHA]
    return {
        "systems": len(pairs),
        "retest_items": len(fresh),
        "agreement": agreement,
        "separated": summarise(clear, len(pairs), rng),
        "not_separated": summarise(close, len(pairs), rng),
        "close_pairs": sorted(close, key=lambda r: r["p"]),
        "reversed_pairs": [r for r in clear if r["retest_gap"] <= 0],
    }


def retests(boards: dict[str, Board]) -> list[dict[str, Any]]:
    out = []
    for first, second in (("verified", "test"), ("lite", "test"), ("lite", "verified")):
        small, large = boards[f"swebench-{first}"], boards[f"swebench-{second}"]
        entry: dict[str, Any] = {"small": small.title, "large": large.title}
        entry["main"] = retest(small, large)
        for name, choice in (
            ("full folder name", {"full_name": True}),
            ("same run only", {"same_run": True}),
            ("two-sided", {"two_sided": True}),
        ):
            result = retest(small, large, **choice)
            entry.setdefault("sensitivity", {})[name] = {
                k: result[k] for k in ("systems", "separated", "not_separated")
            }
        out.append(entry)
    return out


# --- question 2: rank ranges ----------------------------------------------------------------


class MaxT:
    """Step-down max-T bootstrap over items for all pairwise differences (Romano and Wolf)."""

    def __init__(self, score: np.ndarray, draws: int, rng: np.random.Generator) -> None:
        systems, items = score.shape
        self.i, self.j = np.triu_indices(systems, 1)
        mean = score.mean(axis=1)
        cov = np.cov(score)
        var = np.diag(cov)[self.i] + np.diag(cov)[self.j] - 2 * cov[self.i, self.j]
        self.se = np.sqrt(np.maximum(var, 0) / items)
        self.gap = mean[self.i] - mean[self.j]
        self.usable = self.se > 1e-12
        weights = rng.multinomial(items, np.full(items, 1 / items), size=draws).T / items
        shift = (score @ weights - mean[:, None]).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.null = np.abs(shift[self.i] - shift[self.j]) / self.se[:, None].astype(np.float32)
            self.t = np.where(self.usable, np.abs(self.gap) / self.se, 0.0)
        self.null[~self.usable] = 0.0

    def critical(self, among: np.ndarray) -> float:
        return float(np.quantile(self.null[among].max(axis=0), 1 - ALPHA))

    def rejected(self) -> np.ndarray:
        open_ = np.ones(self.t.size, dtype=bool)
        while open_.any():
            found = open_ & (self.t > self.critical(open_))
            if not found.any():
                break
            open_ &= ~found
        return ~open_


def simultaneous_error(board: Board, rng: np.random.Generator) -> float:
    """How often do the simultaneous intervals miss, when this board is the truth?

    Samples of the same size are drawn from the board's own items, so the true differences and
    the dependence between systems are those of the real data.
    """
    items, misses = board.score.shape[1], 0
    for _ in range(CHECK_RUNS):
        sample = board.score[:, rng.integers(items, size=items)]
        boot = MaxT(sample, CHECK_DRAWS, rng)
        truth = board.mean[boot.i] - board.mean[boot.j]
        off = np.abs(boot.gap - truth) > boot.critical(boot.usable) * boot.se + 1e-12
        misses += bool(off.any())
    return misses / CHECK_RUNS


def exact_pairs(board: Board) -> np.ndarray:
    """Two-sided exact p-value for every pair, in the order of ``np.triu_indices``."""
    i, j = np.triu_indices(len(board.names), 1)
    one = [sign_flip(board.score[a] - board.score[b]) for a, b in zip(i, j, strict=True)]
    other = [sign_flip(board.score[b] - board.score[a]) for a, b in zip(i, j, strict=True)]
    return np.minimum(1.0, 2 * np.minimum(one, other))


def clustered_pairs(board: Board) -> np.ndarray:
    i, j = np.triu_indices(len(board.names), 1)
    groups = int(board.cluster.max()) + 1
    centred = board.score - board.mean[:, None]
    sums = np.array([centred[:, board.cluster == g].sum(axis=1) for g in range(groups)])
    var = groups / (groups - 1) * ((sums[:, i] - sums[:, j]) ** 2).sum(axis=0)
    se = np.maximum(np.sqrt(var) / board.score.shape[1], 1e-12)
    return 2 * stats.t.sf(np.abs(board.mean[i] - board.mean[j]) / se, groups - 1)


def rank_ranges(board: Board, differs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best rank, worst rank, and the matrix ``better[a, b]``: a is significantly better."""
    systems = len(board.names)
    i, j = np.triu_indices(systems, 1)
    better = np.zeros((systems, systems), dtype=bool)
    up = board.mean[i] > board.mean[j]
    better[i, j], better[j, i] = differs & up, differs & ~up
    return 1 + better.sum(axis=0), systems - better.sum(axis=1), better


def tiers(board: Board, better: np.ndarray) -> list[int]:
    """Tier number of each system, following ``board.order``."""
    out, tier, leader = [], 1, board.order[0]
    for s in board.order:
        if better[leader, s]:
            tier, leader = tier + 1, s
        out.append(tier)
    return out


def ranking(board: Board, rng: np.random.Generator) -> dict[str, Any]:
    error = simultaneous_error(board, rng)
    exact = holm(exact_pairs(board)) < ALPHA
    boot = MaxT(board.score, DRAWS, rng).rejected()
    method = "max-T bootstrap" if error <= 0.07 else "exact tests with Holm"
    best, worst, better = rank_ranges(board, boot if error <= 0.07 else exact)
    tier = tiers(board, better)
    neighbours = list(zip(board.order, board.order[1:], strict=False))
    gaps = [standard_error(board.score[a] - board.score[b]) for a, b in neighbours[:20]]
    out: dict[str, Any] = {
        "method": method,
        "simultaneous_error": error,
        "systems": [
            {
                "name": board.names[s],
                "score": float(board.mean[s]),
                "rank": r + 1,
                "best": int(best[s]),
                "worst": int(worst[s]),
                "tier": tier[r],
            }
            for r, s in enumerate(board.order)
        ],
        "tiers": tier[-1],
        "could_be_first": int((best == 1).sum()),
        "median_width": float(np.median(worst - best + 1)),
        "neighbours": len(neighbours),
        "neighbours_separated": int(sum(better[a, b] for a, b in neighbours)),
        "pairs_separated": float(better.sum() / (len(board.names) * (len(board.names) - 1) / 2)),
        "detectable_gap": float((1.96 + 0.8416) * np.median(gaps)),
    }
    alternatives = {"max-T bootstrap": boot, "exact tests with Holm": exact}
    if board.cluster is not None:
        alternatives["clustered with Holm"] = holm(clustered_pairs(board)) < ALPHA
    out["alternatives"] = {}
    for name, differs in alternatives.items():
        b, w, m = rank_ranges(board, differs)
        out["alternatives"][name] = {
            "could_be_first": int((b == 1).sum()),
            "median_width": float(np.median(w - b + 1)),
            "tiers": tiers(board, m)[-1],
            "neighbours_separated": int(sum(m[x, y] for x, y in neighbours)),
        }
    return out


def rerun_noise(board: Board) -> dict[str, float] | None:
    """Split the variance of a score into repeated runs and choice of tasks."""
    usable = (board.tries >= 2).all(axis=1)
    if not usable.any():
        return None
    p, k = board.score[usable], board.tries[usable]
    items = p.shape[1]
    run = (p * (1 - p) / (k - 1)).sum(axis=1) / items**2
    total = p.var(axis=1, ddof=1) / items
    return {
        "systems": int(usable.sum()),
        "median_rerun_sd": float(np.median(np.sqrt(run))),
        "median_total_sd": float(np.median(np.sqrt(total))),
        "median_rerun_share": float(np.median(run / total)),
    }


def main() -> None:
    results: dict[str, Any] = {"seed": SEED, "boards": {}}
    boards = load_boards()
    for board in boards:
        rng = np.random.default_rng([SEED, *board.key.encode()])
        dated = all(board.dates)
        results["boards"][board.key] = {
            "title": board.title,
            "licence": board.licence,
            "commit": board.commit,
            "systems": len(board.names),
            "items": board.score.shape[1],
            "clusters": len(board.cluster_names) or None,
            "excluded": len(board.excluded),
            "ranking": ranking(board, rng),
            "records": records(board) if dated else None,
            "public_history": public_history(board) if dated else None,
            "rerun_noise": rerun_noise(board),
        }
        print(f"done: {board.title}", flush=True)
    results["retests"] = retests({b.key: b for b in boards})
    text = json.dumps(results, indent=1)
    (HERE / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
