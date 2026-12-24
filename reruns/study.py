"""What a rerun changes, and what each way of testing costs. Rules: reruns/PROTOCOL.md.

    uv run python reruns/study.py

Reads reruns/data/runs.json, writes reruns/results.json. Takes a few minutes on a laptop.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

from evalbrake.stats.betting import STAKES

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "studies"))
from engine import bet  # noqa: E402

RUNS, ALPHA, Z = 5, 0.05, 1.6448536269514722
SEED = 20261224
REPEATS, DRAWS = 20_000, 2_000
MARGIN = 0.02
GAPS = {"under 2": (0, 2), "2 to 5": (2, 5), "5 to 10": (5, 10), "10 and more": (10, 101)}
DISTANCES = {"under 1": (0, 1), "1 to 3": (1, 3), "3 to 8": (3, 8), "8 to 18": (8, 18)}
PER_GROUP = 5_000

Floats = np.ndarray


# --- part A: real runs against real reruns --------------------------------------------------


def two_suites(solved: np.ndarray, rng: np.random.Generator, repeats: int) -> tuple[Any, Any]:
    """Tasks solved in a run and a rerun, each made of one run per task, never the same one."""
    systems, tasks, runs = solved.shape
    first, second = np.empty((2, repeats, systems), dtype=np.int32)
    row, column = np.ogrid[:systems, :tasks]
    for r in range(repeats):
        a = rng.integers(0, runs, (systems, tasks))
        b = (a + rng.integers(1, runs, (systems, tasks))) % runs
        first[r], second[r] = solved[row, column, a].sum(1), solved[row, column, b].sum(1)
    return first, second


def below(change: np.ndarray, tasks: int, points: float) -> np.ndarray:
    """Did the score fall by more than ``points``? In whole tasks, to avoid rounding."""
    return 100 * change < -points * tasks


def flips(first: np.ndarray, second: np.ndarray, tasks: int, margin: float) -> np.ndarray:
    """Share of repeats in which run and rerun disagree, for [baseline, candidate]."""
    count = np.zeros((first.shape[1],) * 2)
    for at in range(0, len(first), 500):
        a, b = first[at : at + 500], second[at : at + 500]
        fail_a = below(a[:, None, :] - a[:, :, None], tasks, margin)
        fail_b = below(b[:, None, :] - b[:, :, None], tasks, margin)
        count += (fail_a != fail_b).sum(0)
    return count / len(first)


def new_leader(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    top_a, top_b = (s == s.max(1, keepdims=True) for s in (first, second))
    noise = rng.random((2, *first.shape)) / 2
    pick_a, pick_b = (first + noise[0]).argmax(1), (second + noise[1]).argmax(1)
    return {
        "no shared leader": float((~(top_a & top_b).any(1)).mean()),
        "ties broken at random": float((pick_a != pick_b).mean()),
    }


def weighted(values: np.ndarray, use: np.ndarray, weight: np.ndarray) -> float:
    w = weight * use
    return float((values * w).sum() / w.sum()) if w.sum() else float("nan")


def intervals(
    values: np.ndarray, use: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> list[float]:
    """Resample groups of systems; a pair counts as often as both its systems were drawn."""
    size, out = groups.max() + 1, []
    for _ in range(DRAWS):
        w = np.bincount(rng.integers(0, size, size), minlength=size)[groups].astype(float)
        out.append(weighted(values, use, w if values.ndim == 1 else np.outer(w, w)))
    return [float(q) for q in np.nanquantile(out, [0.025, 0.975])]


def part_a(
    solved: np.ndarray, agents: np.ndarray, rng: np.random.Generator, full: bool = True
) -> dict[str, Any]:
    systems, tasks, _ = solved.shape
    first, second = two_suites(solved, rng, REPEATS)
    mean = 100 * solved.mean((1, 2))
    gap = np.abs(mean[None, :] - mean[:, None])
    other = ~np.eye(systems, dtype=bool)
    each = np.arange(systems)
    out: dict[str, Any] = {"systems": systems}
    out["self"] = {}
    for points in (0, 1, 2, 5):
        drop = below(second - first, tasks, points).mean(0)
        row: dict[str, Any] = {"share": float(drop.mean())}
        if full:
            row |= {
                "interval": intervals(drop, np.ones(systems), each, rng),
                "interval_by_agent": intervals(drop, np.ones(systems), agents, rng),
                "range": [float(drop.min()), float(np.median(drop)), float(drop.max())],
            }
        out["self"][str(points)] = row
    out["self_sd_points"] = float(np.median(100 * (second - first).std(0) / tasks / np.sqrt(2)))
    out["flips"] = {}
    for margin in (2, 0, 5) if full else (2,):
        share = flips(first, second, tasks, margin)
        rows = {}
        for name, (low, high) in {"at most 5": (0, 5 + 1e-9), **GAPS}.items():
            use = other & (gap >= low - 1e-9) & (gap < high - (1e-9 if name != "at most 5" else 0))
            row = {"pairs": int(use.sum()), "share": weighted(share, use, np.ones_like(share))}
            if full and margin == 2:
                row["interval"] = intervals(share, use, each, rng)
                row["interval_by_agent"] = intervals(share, use, agents, rng)
            rows[name] = row
        out["flips"][str(margin)] = rows
    out["leader"] = new_leader(first, second, rng)
    if full:
        without = [
            new_leader(np.delete(first, s, 1), np.delete(second, s, 1), rng)["no shared leader"]
            for s in range(systems)
        ]
        out["leader"]["one system left out"] = [min(without), max(without)]
        tops = (first == first.max(1, keepdims=True)).mean(0)
        out["leader"]["ever first"] = int((tops > 0).sum())
        out["leader"]["most often first"] = float(tops.max())
    return out


def gap_from_other_runs(solved: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Check 3: group pairs by the three runs that the verdicts did not use."""
    systems, tasks, _ = solved.shape
    total, flipped = 0, 0
    row, column = np.ogrid[:systems, :tasks]
    for _ in range(REPEATS // 10):
        order = rng.permuted(np.broadcast_to(np.arange(RUNS), solved.shape), axis=2)
        a, b, *rest = (solved[row, column, order[:, :, k]].sum(1) for k in range(RUNS))
        gap = np.abs(np.subtract.outer(sum(rest), sum(rest))) * 100 / tasks / len(rest)
        use = (gap <= 5) & ~np.eye(systems, dtype=bool)
        fail = [below(s[None, :] - s[:, None], tasks, 2) for s in (a, b)]
        total += use.sum()
        flipped += ((fail[0] != fail[1]) & use).sum()
    return {"at most 5": float(flipped / total)}


def by_time(solved: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Check 1: use the k-th run by start time as one suite run, instead of random runs."""
    systems, tasks, _ = solved.shape
    score = solved.sum(1).T  # [run, system]
    pairs = [(a, b) for a in range(RUNS) for b in range(RUNS) if a != b]
    first, second = (score[[p[k] for p in pairs]] for k in (0, 1))
    mean = 100 * solved.mean((1, 2))
    near = (np.abs(mean[None] - mean[:, None]) <= 5) & ~np.eye(systems, dtype=bool)
    share = flips(first, second, tasks, 2)
    drops = float(below(second - first, tasks, 2).mean())
    by_chance = []
    for _ in range(DRAWS):
        mixed = rng.permuted(solved, axis=2).sum(1).T
        a, b = (mixed[[p[k] for p in pairs]] for k in (0, 1))
        by_chance.append(below(b - a, tasks, 2).mean())
    chance = np.array(by_chance)
    ps = []
    for s in range(systems):
        shuffled = rng.permuted(np.broadcast_to(solved[s], (DRAWS, tasks, RUNS)), axis=2).sum(1)
        ps.append((1 + (shuffled.var(1) >= score[:, s].var() - 1e-9).sum()) / (1 + DRAWS))
    p = np.array(ps)
    adjusted = np.maximum.accumulate(np.sort(p) * (systems - np.arange(systems)))
    return {
        "self": {str(x): float(below(second - first, tasks, x).mean()) for x in (2, 5)},
        "self at 2, random order": [float(q) for q in np.quantile(chance, [0.025, 0.5, 0.975])],
        "self at 2, p two-sided": 2
        * min(float(np.mean(chance <= drops)), float(np.mean(chance >= drops))),
        "flips at most 5": weighted(share, near, np.ones_like(share)),
        "no shared leader": new_leader(first, second, rng)["no shared leader"],
        "mean score by run": [float(m) for m in 100 * score.mean(1) / tasks],
        "spread beyond chance": {
            "p under 0.05": int((p < 0.05).sum()),
            "after Holm": int((adjusted < 0.05).sum()),
            "expected by chance": 0.05 * systems,
        },
    }


def upload_intervals(ordered: np.ndarray, rng: np.random.Generator) -> dict[str, list[float]]:
    """Intervals for the k-th upload as one suite run; resamples systems, as in part A."""
    systems, tasks, _ = ordered.shape
    score = ordered.sum(1).T
    pairs = [(a, b) for a in range(RUNS) for b in range(RUNS) if a != b]
    first, second = (score[[p[k] for p in pairs]] for k in (0, 1))
    mean = 100 * ordered.mean((1, 2))
    near = (np.abs(mean[None] - mean[:, None]) <= 5) & ~np.eye(systems, dtype=bool)
    each = np.arange(systems)
    drop = below(second - first, tasks, 2).mean(0)
    return {
        "self at 2, interval": intervals(drop, np.ones(systems), each, rng),
        "flips interval": intervals(flips(first, second, tasks, 2), near, each, rng),
    }


# --- part B: a world with known pass rates --------------------------------------------------


def fit_beta(k: np.ndarray, n: int) -> tuple[float, float]:
    """Maximum likelihood beta-binomial for the solved counts of one system."""

    def loss(log_ab: np.ndarray) -> float:
        a, b = np.exp(log_ab)
        return -float((betaln(a + k, b + n - k) - betaln(a, b)).sum())

    best = minimize(loss, np.log([0.5, 0.5]), method="Nelder-Mead", options={"maxiter": 2000})
    a, b = np.exp(np.clip(best.x, -7, 7))
    return float(a), float(b)


World = Callable[[np.ndarray], np.ndarray]  #: system numbers -> pass rates [system, task]


def smoothed(solved: np.ndarray, rng: np.random.Generator) -> World:
    k = solved.sum(2)
    ab = np.array([fit_beta(row, RUNS) for row in k])

    def draw(who: np.ndarray) -> np.ndarray:
        a, b = ab[who, 0, None], ab[who, 1, None]
        return rng.beta(a + k[who], b + RUNS - k[who])

    return draw


def observed(solved: np.ndarray) -> World:
    share = solved.mean(2)
    return lambda who: share[who]


Verdicts = tuple[np.ndarray, np.ndarray]  #: +1 pass, -1 fail, 0 undecided; pairs of runs used


def bets(x: np.ndarray, margin: np.ndarray, caps: list[int]) -> dict[int, Verdicts]:
    """The betting rule of the new mode on differences drawn with replacement."""
    out = {cap: (np.zeros(len(x), int), np.full(len(x), cap)) for cap in caps}
    m0 = (1 - margin) / 2
    for at in range(0, len(x), 1000):
        part, m = x[at : at + 1000], m0[at : at + 1000, None]
        score = (part + 1) / 2
        up, down = np.full(part.shape, -np.inf), np.full(part.shape, -np.inf)
        for c in STAKES:
            np.logaddexp(up, np.log1p(c * (score / m - 1)).cumsum(1), out=up)
            np.logaddexp(down, np.log1p(c * ((1 - score) / (1 - m) - 1)).cumsum(1), out=down)
        need = np.log(STAKES.size / ALPHA)
        for cap, (verdict, used) in out.items():
            hit_up, hit_down = up[:, :cap] >= need, down[:, :cap] >= need
            first_up = np.where(hit_up.any(1), hit_up.argmax(1), cap)
            first_down = np.where(hit_down.any(1), hit_down.argmax(1), cap)
            verdict[at : at + 1000] = np.where(
                first_up < first_down, 1, np.where(first_down < first_up, -1, 0)
            )
            used[at : at + 1000] = np.minimum(np.minimum(first_up, first_down) + 1, cap)
    return out


def rounds(d: np.ndarray, margin: np.ndarray, caps: list[int]) -> dict[int, Verdicts]:
    """Look only after complete rounds, stakes 1/4 and 1/2: the published ARCI rule."""
    streams, tasks, most = d.shape
    up, down = np.full((2, streams, most), -np.inf)
    for q in (0.25, 0.5):
        for wealth, stake in ((up, q / (1 - margin)), (down, -q / (1 + margin))):
            bet_ = np.log1p(stake[:, None, None] * (d + margin[:, None, None])).sum(1).cumsum(1)
            np.logaddexp(wealth, bet_, out=wealth)
    need, out = np.log(2 / ALPHA), {}
    for cap in caps:
        k = cap // tasks
        hit_up, hit_down = up[:, :k] >= need - 1e-9, down[:, :k] >= need - 1e-9
        first_up = np.where(hit_up.any(1), hit_up.argmax(1), k)
        first_down = np.where(hit_down.any(1), hit_down.argmax(1), k)
        verdict = np.where(first_up < first_down, 1, np.where(first_down < first_up, -1, 0))
        out[cap] = (verdict, tasks * np.minimum(np.minimum(first_up, first_down) + 1, k))
    return out


def compare(
    b: np.ndarray, c: np.ndarray, margin: np.ndarray, rng: np.random.Generator
) -> dict[str, Verdicts]:
    """Every method on the same comparisons. ``b`` and ``c`` are true pass rates [stream, task]."""
    streams, tasks = b.shape
    # Ten complete rounds [stream, task, round]; fixed designs use the first ones.
    base = rng.random((streams, tasks, 10)) < b[:, :, None]
    cand = rng.random((streams, tasks, 10)) < c[:, :, None]
    d = cand.astype(np.int8) - base.astype(np.int8)
    out: dict[str, Verdicts] = {}
    for k in (1, 3, 5):
        edge = d[:, :, :k].sum((1, 2)) / k / tasks + margin
        cost = np.full(streams, k * tasks)
        out[f"{k} full run{'s' if k > 1 else ''}"] = (np.where(edge >= -1e-9, 1, -1), cost)
        if k > 1:
            var = base[:, :, :k].var(2, ddof=1) + cand[:, :, :k].var(2, ddof=1)
            se = np.maximum(np.sqrt(var.sum(1) / k) / tasks, 1e-12)
            out[f"{k} full runs, one test"] = (
                np.where(edge > Z * se, 1, np.where(edge < -Z * se, -1, 0)),
                cost,
            )
    order = rng.permuted(np.broadcast_to(np.arange(tasks), (streams, tasks)), axis=1)
    stops = bet(np.take_along_axis(d[:, :, 0], order, 1), margin, alpha=ALPHA)
    out["suite mode"] = (np.where(stops.passed, 1, -1), stops.n)
    x = redraw(b, c, 10 * tasks, rng)
    for cap, result in bets(x, margin, [3 * tasks, 5 * tasks, 10 * tasks]).items():
        out[f"reruns mode, up to {cap // tasks}x"] = result
    for cap, result in rounds(d.astype(float), margin, [5 * tasks, 10 * tasks]).items():
        out[f"complete rounds, up to {cap // tasks}x"] = result
    return out


def redraw(b: np.ndarray, c: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Differences for tasks drawn with replacement, each with a fresh run on both sides."""
    task = rng.integers(0, b.shape[1], (len(b), draws))
    pb, pc = np.take_along_axis(b, task, 1), np.take_along_axis(c, task, 1)
    return (rng.random(task.shape) < pc).astype(float) - (rng.random(task.shape) < pb)


def summary(
    results: dict[str, Verdicts],
    truth: np.ndarray,
    who: tuple[np.ndarray, ...],
    rng: np.random.Generator,
    on_line: bool = False,
) -> Any:
    """Shares over all comparisons; intervals resample systems, as in part A."""
    size = max(int(w.max()) for w in who) + 1
    weight = np.ones((DRAWS, len(truth)), dtype=np.float32)
    for row in weight:
        drawn = np.bincount(rng.integers(0, size, size), minlength=size)
        for w in who:
            row *= drawn[w]
    weight /= weight.sum(1, keepdims=True)

    def interval(event: np.ndarray) -> list[float]:
        return [float(q) for q in np.quantile(weight @ event.astype(np.float32), [0.025, 0.975])]

    out = {}
    for name, (verdict, used) in results.items():
        wrong = (verdict != 0) & (verdict != truth)
        decided = float((verdict != 0).mean())
        row = {
            "wrong": float(wrong.mean()),
            "wrong if decided": float(wrong.mean() / decided) if decided else None,
            "undecided": 1 - decided,
            "mean pairs": float(used.mean()),
            "median pairs": float(np.median(used)),
            "wrong interval": interval(wrong),
            "undecided interval": interval(verdict == 0),
        }
        if on_line:
            row = {"pass": float((verdict == 1).mean()), "fail": float((verdict == -1).mean())}
            row["undecided"] = 1 - decided
        out[name] = row
    return out


def draw_pairs(
    world: World, systems: int, wanted: Callable[[np.ndarray], np.ndarray], n: int, rng: Any
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """``n`` random ordered pairs whose true difference in points satisfies ``wanted``."""
    kept_b, kept_c, kept_i, kept_j, have = [], [], [], [], 0
    while have < n:
        i = rng.integers(0, systems, 4000)
        j = (i + rng.integers(1, systems, 4000)) % systems
        b, c = world(i), world(j)
        ok = wanted(100 * (c.mean(1) - b.mean(1)))
        kept_b.append(b[ok])
        kept_c.append(c[ok])
        kept_i.append(i[ok])
        kept_j.append(j[ok])
        have += int(ok.sum())
    b, c, i, j = (np.concatenate(kept)[:n] for kept in (kept_b, kept_c, kept_i, kept_j))
    return b, c, (i, j)


def part_b(world: World, systems: int, rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {"by distance": {}, "by gap": {}}
    margin = np.full(PER_GROUP, MARGIN)

    def run(wanted: Callable[[np.ndarray], np.ndarray]) -> Any:
        b, c, who = draw_pairs(world, systems, wanted, PER_GROUP, rng)
        truth = np.where(c.mean(1) - b.mean(1) >= -MARGIN, 1, -1)
        return summary(compare(b, c, margin, rng), truth, who, rng)

    for name, (low, high) in DISTANCES.items():
        out["by distance"][name] = run(
            lambda g, low=low, high=high: (abs(g + 2) >= low) & (abs(g + 2) < high)
        )
    for name, (low, high) in {**GAPS, "10 to 20": (10, 20)}.items():
        if name != "10 and more":
            out["by gap"][name] = run(
                lambda g, low=low, high=high: (abs(g) >= low) & (abs(g) < high)
            )
    one = rng.integers(0, systems, PER_GROUP)
    same, right = world(one), np.ones(PER_GROUP, int)
    out["nothing changed"] = summary(compare(same, same, margin, rng), right, (one,), rng)
    b, c, who = draw_pairs(world, systems, lambda g: (g < 0) & (g > -10), 2 * PER_GROUP, rng)
    line = b.mean(1) - c.mean(1)
    neither = np.zeros(len(b))
    out["on the line"] = summary(compare(b, c, line, rng), neither, who, rng, on_line=True)
    return out


def wider_margins(world: World, systems: int, rng: np.random.Generator) -> dict[str, Any]:
    """Clearing a system that did not change, for other tolerated drops."""
    one = rng.integers(0, systems, PER_GROUP)
    same, right = world(one), np.ones(PER_GROUP, int)
    keep = (
        "1 full run",
        "3 full runs, one test",
        "reruns mode, up to 5x",
        "reruns mode, up to 10x",
    )
    out = {}
    for points in (2, 3, 5, 10):
        margin = np.full(PER_GROUP, points / 100)
        rows = summary(compare(same, same, margin, rng), right, (one,), rng)
        out[str(points)] = {name: rows[name] for name in keep}
    return out


def forecasts(world: World, systems: int, rng: np.random.Generator) -> dict[str, Any]:
    """Undecided after five suites' worth: compare the forecast with what it then takes."""
    b, c, _ = draw_pairs(world, systems, lambda g: (abs(g + 2) >= 1) & (abs(g + 2) < 8), 2000, rng)
    n, most = 5 * b.shape[1], 100 * b.shape[1]
    ratios, unfinished, total, silent = [], 0, 0, 0
    for at in range(0, len(b), 250):
        x = redraw(b[at : at + 250], c[at : at + 250], most, rng)
        margin = np.full(len(x), MARGIN)
        result = bets(x, margin, [n, most])
        open_ = result[n][0] == 0
        score, m = (x[open_, :n] + 1) / 2, (1 - MARGIN) / 2
        best = np.max(
            [
                np.maximum(
                    np.log1p(s * (score / m - 1)).sum(1),
                    np.log1p(s * ((1 - score) / (1 - m) - 1)).sum(1),
                )
                for s in STAKES
            ],
            axis=0,
        )
        total += int(open_.sum())
        silent += int((best <= 0).sum())
        guess = n * np.log(STAKES.size / ALPHA) / np.where(best > 0, best, np.nan)
        verdict, used = (part[open_] for part in result[most])
        done = (verdict != 0) & (best > 0)
        unfinished += int(((verdict == 0) & (best > 0)).sum())
        ratios.append(used[done] / guess[done])
    ratio = np.concatenate(ratios)
    return {
        "undecided": total,
        "no forecast": silent,
        "still open at 100x": unfinished,
        "median actual / forecast": float(np.median(ratio)),
        "quartiles": [float(q) for q in np.quantile(ratio, [0.25, 0.75])],
        "more than twice the forecast": float((np.sum(ratio > 2) + unfinished) / (total - silent)),
    }


def recorded_life(tasks: int, rng: np.random.Generator) -> dict[str, float]:
    """Draws until a task comes up that has no unused recorded run left."""
    out = {}
    for runs in (3, 5, 10):
        lasts = []
        for _ in range(4000):
            seen = np.zeros(tasks, int)
            order = rng.integers(0, tasks, 12 * runs * tasks)
            for n, task in enumerate(order):
                if seen[task] == runs:
                    lasts.append(n)
                    break
                seen[task] += 1
        out[str(runs)] = float(np.median(lasts))
    return out


def disagreement(solved: np.ndarray, world: World) -> dict[str, float]:
    """Chance that two runs of one system on one task differ: in the data and in the world."""
    k = solved.sum(2)
    every = np.arange(len(solved))
    p = np.mean([world(every) for _ in range(50)], axis=0)
    pq = np.mean([(q := world(every)) * (1 - q) for _ in range(50)], axis=0)
    return {
        "data": float((2 * k * (RUNS - k) / RUNS / (RUNS - 1)).mean()),
        "world": float(2 * pq.mean()),
        "mean score in data": float(k.mean() / RUNS),
        "mean score in world": float(p.mean()),
    }


def main() -> None:
    data = json.loads((HERE / "data" / "runs.json").read_text(encoding="utf-8"))
    rows = data["systems"]
    marks = np.array([[list(t) for t in s["runs"]] for s in rows])
    solved, ungraded = (marks == "1").astype(np.int8), marks == "-"
    systems, tasks, _ = solved.shape
    prefix = [s["name"].split("__")[0] for s in rows]
    agents = np.array([sorted(set(prefix)).index(a) for a in prefix])
    streams = np.random.SeedSequence(SEED).spawn(12)
    rng = [np.random.default_rng(s) for s in streams]

    result: dict[str, Any] = {
        "commit": data["commit"],
        "systems": systems,
        "agents": len(set(prefix)),
        "tasks": tasks,
        "ungraded share": float(ungraded.mean()),
        "a": part_a(solved, agents, rng[0]),
    }
    print("part A done", flush=True)
    whole = ungraded.mean((1, 2)) <= 0.01
    by_upload = np.array(
        [
            s["uploads"] == RUNS and all(sorted(u) == [0, 1, 2, 3, 4] for u in s["upload_of"])
            for s in rows
        ]
    )
    result["checks"] = {
        "in order of time": by_time(solved, rng[1]),
        "separate uploads": {"systems": int(by_upload.sum())},
        "under 1% ungraded": part_a(solved[whole], agents[whole], rng[2], full=False),
        "gap from other runs": gap_from_other_runs(solved, rng[3]),
    }
    if by_upload.sum() > 1:
        uploads = np.array([s["upload_of"] for s in rows])[by_upload]
        ordered = np.take_along_axis(solved[by_upload], uploads.argsort(2), 2)
        result["checks"]["separate uploads"] |= by_time(ordered, rng[4])
        result["checks"]["separate uploads"]["same systems, random runs"] = part_a(
            solved[by_upload], agents[by_upload], rng[5], full=False
        )
        result["checks"]["separate uploads"] |= upload_intervals(ordered, rng[9])
        # One system has the same result in all five runs of every task. The main result keeps it.
        varies = (solved.min(2) != solved.max(2)).any(1)
        left = varies[by_upload]
        result["checks"]["without the constant system"] = {
            "constant": [s["name"] for s, v in zip(rows, varies, strict=True) if not v],
            "all": part_a(solved[varies], agents[varies], rng[10], full=False),
            "separate uploads": {
                "systems": int(left.sum()),
                **by_time(ordered[left], rng[11]),
                **upload_intervals(ordered[left], rng[11]),
            },
        }
    print("checks done", flush=True)
    result["b"] = {}
    for name, world, r in (
        ("main", smoothed(solved, rng[6]), rng[6]),
        ("observed shares", observed(solved), rng[7]),
    ):
        result["b"][name] = {"disagreement": disagreement(solved, world)}
        result["b"][name] |= part_b(world, systems, r)
        if name == "main":
            result["b"][name]["forecast"] = forecasts(world, systems, r)
            result["b"][name]["wider margins"] = wider_margins(world, systems, r)
        print(f"part B, {name}: done", flush=True)
    result["recorded runs last"] = recorded_life(tasks, rng[8])
    text = json.dumps(result, indent=1, ensure_ascii=False)
    (HERE / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
