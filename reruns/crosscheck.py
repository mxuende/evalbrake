"""Recompute the key numbers of the rerun study by other means and compare.

    uv run python reruns/crosscheck.py

Shares no code with study.py. What a rerun changes is computed without simulation: the
distribution of the scores of a run and a rerun is a product over tasks. Part B is simulated
again, with the verdicts coming from evalbrake's public Gate. Writes reruns/crosscheck.json
and exits with 1 on any mismatch. Takes about five minutes.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import betabinom

from evalbrake import Gate, Metric

HERE = Path(__file__).parent
REPEATS = 20_000  # of the simulation being checked
STREAMS = 400  # comparisons per group, part B

problems: list[str] = []
checked: list[dict[str, Any]] = []


def check(what: str, ours: float, theirs: float, tolerance: float) -> None:
    ok = abs(ours - theirs) <= tolerance
    checked.append(
        {"what": what, "study": theirs, "recomputed": ours, "tolerance": tolerance, "ok": ok}
    )
    print(f"{'ok  ' if ok else 'FAIL'} {what}: study {theirs:.4f}, recomputed {ours:.4f}")
    if not ok:
        problems.append(what)


# --- extraction ------------------------------------------------------------------------------


def check_extraction(data: dict[str, Any]) -> None:
    """The leaderboard study counted all runs of each system; most have exactly five per task."""
    board = json.loads((HERE.parent / "ranks/data/terminal-bench.json").read_text(encoding="utf-8"))
    assert board["items"] == data["tasks"]
    solved = {s["name"]: s["passes"] for s in board["systems"]}
    runs = {
        s["name"]: [s["tries"]] * 89 if isinstance(s["tries"], int) else s["tries"]
        for s in board["systems"]
    }
    same = differ = 0
    for s in data["systems"]:
        for task, marks in enumerate(s["runs"]):
            if runs[s["name"]][task] == 5:
                equal = solved[s["name"]][task] == marks.count("1")
                same, differ = same + equal, differ + (not equal)
    check(f"tasks with other counts than in ranks/data ({same + differ} compared)", differ, 0, 0)


# --- part A without simulation ---------------------------------------------------------------


def drop_chance(solved: list[int], least: int) -> float:
    """P(the rerun solves at least ``least`` tasks fewer), in exact integers.

    With k of 5 runs solved, two different runs are solved-then-failed with chance k(5-k)/20.
    """
    ways = {0: 1}
    for k in solved:
        change = k * (5 - k)
        new: dict[int, int] = {}
        for total, count in ways.items():
            for step, weight in ((-1, change), (0, 20 - 2 * change), (1, change)):
                new[total + step] = new.get(total + step, 0) + count * weight
        ways = new
    hit = sum(count for total, count in ways.items() if total <= -least)
    return hit / 20 ** len(solved) if hit else 0.0


def characteristic(solved: list[int], size: int) -> np.ndarray:
    """Fourier transform of the joint distribution of (run, rerun) totals of one system."""
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    first, second = z[:, None], z[None, :]
    out = np.ones((size, size), dtype=complex)
    for k in solved:
        both, one, none = k * (k - 1) / 20, k * (5 - k) / 20, (5 - k) * (4 - k) / 20
        out *= both * first * second + one * (first + second) + none
    return out


def flip_chances(solved: dict[str, list[int]], margins: tuple[int, ...]) -> dict[int, np.ndarray]:
    """P(run and rerun give different verdicts) for every ordered pair and margin."""
    names, tasks = list(solved), 89
    size = 2 * tasks + 1
    phi = [characteristic(solved[n], size) for n in names]
    out = {m: np.zeros((len(names), len(names))) for m in margins}
    lead = (np.arange(size) + tasks) % size - tasks  # index -> candidate minus baseline
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            joint = np.fft.ifft2(phi[j] * phi[i].conj()).real
            for m in margins:
                fail = 100 * lead < -m * tasks
                out[m][i, j] = joint[np.ix_(fail, ~fail)].sum() + joint[np.ix_(~fail, fail)].sum()
    return out


def bootstrap(values: np.ndarray, use: np.ndarray, rng: random.Random) -> tuple[float, float]:
    """Systems drawn with replacement; pairs of two copies of one system are left out."""
    n, found = len(values), []
    for _ in range(1000):
        who = rng.choices(range(n), k=n)
        if values.ndim == 1:
            found.append(float(values[who].mean()))
        else:
            keep = use[np.ix_(who, who)]
            found.append(float(values[np.ix_(who, who)][keep].mean()))
    cut = statistics.quantiles(found, n=40)
    return cut[0], cut[-1]


def check_part_a(data: dict[str, Any], study: dict[str, Any], rng: random.Random) -> None:
    solved = {s["name"]: [r.count("1") for r in s["runs"]] for s in data["systems"]}
    names = list(solved)
    for points, tasks_lost in ((2, 2), (5, 5)):  # one task is 1.12 points
        each = [drop_chance(solved[n], tasks_lost) for n in names]
        row = study["a"]["self"][str(points)]
        se = math.sqrt(sum(p * (1 - p) for p in each) / REPEATS) / len(names)
        check(f"same system, more than {points} points lower", sum(each) / 66, row["share"], 4 * se)
        low, high = bootstrap(np.array(each), np.ones(66, bool), rng)
        check(f"  interval, low end, {points} points", low, row["interval"][0], 0.006)
        check(f"  interval, high end, {points} points", high, row["interval"][1], 0.006)
    flips = flip_chances(solved, (0, 2, 5))
    total = np.array([sum(solved[n]) for n in names])
    gap = np.abs(np.subtract.outer(total, total)) * 100 / 5 / 89
    for margin, share in flips.items():
        for name, use in (
            ("at most 5", gap <= 5 + 1e-9),
            ("under 2", gap < 2 - 1e-9),
            ("2 to 5", (gap >= 2 - 1e-9) & (gap < 5 - 1e-9)),
            ("5 to 10", (gap >= 5 - 1e-9) & (gap < 10 - 1e-9)),
            ("10 and more", gap >= 10 - 1e-9),
        ):
            use = use & ~np.eye(66, dtype=bool)
            row = study["a"]["flips"][str(margin)][name]
            check(f"pairs, gap {name}, margin {margin}", int(use.sum()), row["pairs"], 0)
            # The pairs of one repetition share systems, so their noise does not average out
            # over pairs. The widest it can be is that of a single pair.
            p = float(share[use].mean())
            bound = 4 * math.sqrt(p * (1 - p) / REPEATS)
            check(f"reversed verdicts, gap {name}, margin {margin}", p, row["share"], bound)
            if margin == 2 and name == "at most 5":
                low, high = bootstrap(share, use, rng)
                check("  interval, low end", low, row["interval"][0], 0.01)
                check("  interval, high end", high, row["interval"][1], 0.01)
    changed = 0
    repeats = 4000
    for _ in range(repeats):
        a, b = {}, {}
        for s in data["systems"]:
            picks = [rng.sample(marks, 2) for marks in s["runs"]]
            a[s["name"]] = sum(p[0] == "1" for p in picks)
            b[s["name"]] = sum(p[1] == "1" for p in picks)
        top_a = {n for n in a if a[n] == max(a.values())}
        top_b = {n for n in b if b[n] == max(b.values())}
        changed += not top_a & top_b
    theirs = study["a"]["leader"]["no shared leader"]
    se = math.sqrt(theirs * (1 - theirs) * (1 / repeats + 1 / REPEATS))
    check("no shared leader", changed / repeats, theirs, 4 * se)


def check_uploads(data: dict[str, Any], study: dict[str, Any], rng: random.Random) -> None:
    """Complete uploads as suite runs, with and without the system whose results never vary."""
    totals: dict[str, list[int]] = {}
    shuffled: dict[str, float] = {}
    constant = []
    for s in data["systems"]:
        results = [[mark == "1" for mark in marks] for marks in s["runs"]]
        if all(len(set(r)) == 1 for r in results):
            constant.append(s["name"])
        if any(sorted(u) != list(range(5)) for u in s["upload_of"]):
            continue
        totals[s["name"]] = [
            sum(r[u.index(k)] for r, u in zip(results, s["upload_of"], strict=True))
            for k in range(5)
        ]
        shuffled[s["name"]] = drop_chance([sum(r) for r in results], 2)
    without = study["checks"]["without the constant system"]
    check("systems whose results never vary", len(constant), len(without["constant"]), 0)
    assert constant == without["constant"]
    orders = [(i, j) for i in range(5) for j in range(5) if i != j]
    for label, theirs, names in (
        ("complete uploads", study["checks"]["separate uploads"], list(totals)),
        (
            "complete uploads, constant system left out",
            without["separate uploads"],
            [n for n in totals if n not in constant],
        ),
    ):
        check(f"{label}: systems", len(names), theirs["systems"], 0)
        for points, least in ((2, 2), (5, 5)):
            each = [
                statistics.mean(totals[n][i] - totals[n][j] >= least for i, j in orders)
                for n in names
            ]
            share = statistics.mean(each)
            check(f"{label}, over {points} lower", share, theirs["self"][str(points)], 1e-9)
            if points == 2:
                low, high = bootstrap(np.array(each), np.ones(len(names), bool), rng)
                check("  interval, low end", low, theirs["self at 2, interval"][0], 0.015)
                check("  interval, high end", high, theirs["self at 2, interval"][1], 0.015)
        expected = statistics.mean(shuffled[n] for n in names)
        middle = theirs["self at 2, random order"][1]
        check(f"{label}, over 2 lower if shuffled", expected, middle, 0.01)
        turned = []
        for b in names:
            for c in names:
                if b != c and abs(sum(totals[c]) - sum(totals[b])) * 100 <= 5 * 89 * 5:
                    fail = [100 * (y - x) < -178 for x, y in zip(totals[b], totals[c], strict=True)]
                    turned += [fail[i] != fail[j] for i, j in orders]
        check(
            f"{label}, reversed, gap at most 5",
            statistics.mean(turned),
            theirs["flips at most 5"],
            1e-9,
        )
    solved = {s["name"]: [r.count("1") for r in s["runs"]] for s in data["systems"]}
    rest = [drop_chance(row, 2) for name, row in solved.items() if name not in constant]
    theirs_all = without["all"]["self"]["2"]["share"]
    check("all but the constant system, over 2 lower", statistics.mean(rest), theirs_all, 0.002)


# --- part B through the public gate ----------------------------------------------------------


def fitted(solved: list[int]) -> tuple[float, float]:
    """Beta-binomial fit by repeated grid search over the mean and the concentration."""
    count = np.bincount(solved, minlength=6)
    centre, width = (0.0, 0.0), 7.0
    for _ in range(12):
        steps = np.linspace(-width, width, 15)
        x, y = np.meshgrid(centre[0] + steps, centre[1] + steps, indexing="ij")
        x, y = x.clip(-7, 7), y.clip(-7, 7)
        fit = sum(count[k] * betabinom.logpmf(k, 5, np.exp(x), np.exp(y)) for k in range(6))
        at = np.unravel_index(int(np.argmax(fit)), x.shape)
        centre, width = (float(x[at]), float(y[at])), width / 2.5
    return math.exp(centre[0]), math.exp(centre[1])


def through_gate(
    b: list[float], c: list[float], margin: float, estimand: str, rng: random.Random
) -> tuple[str, int]:
    gate = Gate([Metric("solved", margin)], len(b), estimand=estimand)
    order = list(range(len(b)))
    rng.shuffle(order)
    while gate.verdict == "running":
        task = order[gate.n] if estimand == "suite" else rng.randrange(len(b))
        gate.observe(
            {"solved": float(rng.random() < b[task])}, {"solved": float(rng.random() < c[task])}
        )
    return str(gate.verdict), gate.n


def check_part_b(data: dict[str, Any], study: dict[str, Any], rng: random.Random) -> None:
    solved = [[r.count("1") for r in s["runs"]] for s in data["systems"]]
    shape = [fitted(row) for row in solved]

    def rates(s: int) -> list[float]:
        a, b = shape[s]
        return [rng.betavariate(a + k, b + 5 - k) for k in solved[s]]

    main = study["b"]["main"]
    groups = {
        "nothing changed": main["nothing changed"],
        "1 to 3": main["by distance"]["1 to 3"],
        "3 to 8": main["by distance"]["3 to 8"],
        "8 to 18": main["by distance"]["8 to 18"],
    }
    for group, expected in groups.items():
        tally: dict[str, list[tuple[bool, bool, int]]] = {}
        while len(tally.get("1 full run", [])) < STREAMS:
            if group == "nothing changed":
                b = c = rates(rng.randrange(66))
            else:
                i, j = rng.sample(range(66), 2)
                b, c = rates(i), rates(j)
                low, high = map(int, group.split(" to "))
                distance = abs(100 * (sum(c) - sum(b)) / 89 + 2)
                if not low <= distance < high:
                    continue
            right = "pass" if (sum(c) - sum(b)) / 89 >= -0.02 else "fail"
            for name, runs in (("1 full run", 1), ("5 full runs", 5)):
                diff = sum(
                    (rng.random() < y) - (rng.random() < x)
                    for x, y in zip(b, c, strict=True)
                    for _ in range(runs)
                )
                verdict = "pass" if 100 * diff >= -2 * 89 * runs else "fail"
                tally.setdefault(name, []).append((verdict != right, False, 89 * runs))
            for name, mode in (("suite mode", "suite"), ("reruns mode, up to 5x", "reruns")):
                verdict, n = through_gate(b, c, 0.02, mode, rng)
                open_ = verdict == "inconclusive"
                tally.setdefault(name, []).append((not open_ and verdict != right, open_, n))
        for name, rows in tally.items():
            for what, column in (("wrong", 0), ("undecided", 1)):
                theirs = expected[name][what]
                spread = max(theirs * (1 - theirs), 0.002)
                tolerance = 4 * math.sqrt(spread * (1 / STREAMS + 1 / 5000))
                share = statistics.mean(float(r[column]) for r in rows)
                check(f"{group}, {name}, {what}", share, theirs, tolerance)
            used = [float(r[2]) for r in rows]
            tolerance = 4 * statistics.pstdev(used) * math.sqrt(1 / STREAMS + 1 / 5000)
            check(
                f"{group}, {name}, pairs",
                statistics.mean(used),
                expected[name]["mean pairs"],
                tolerance + 0.01,
            )


def check_recorded_life(study: dict[str, Any], rng: random.Random) -> None:
    for runs in (3, 5, 10):
        lasts = []
        for _ in range(3000):
            left = [runs] * 89
            n = 0
            while left[task := rng.randrange(89)]:
                left[task] -= 1
                n += 1
            lasts.append(n)
        theirs = study["recorded runs last"][str(runs)]
        check(
            f"draws until {runs} recorded runs run out",
            statistics.median(lasts),
            theirs,
            0.04 * theirs,
        )


def main() -> None:
    data = json.loads((HERE / "data" / "runs.json").read_text(encoding="utf-8"))
    study = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    rng = random.Random(77)
    check_extraction(data)
    check_part_a(data, study, rng)
    check_recorded_life(study, rng)
    check_uploads(data, study, random.Random(78))
    check_part_b(data, study, rng)
    text = json.dumps({"mismatches": problems, "checks": checked}, indent=1)
    (HERE / "crosscheck.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"\n{len(checked)} numbers compared, {len(problems)} mismatches")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
