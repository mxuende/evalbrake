"""Recompute the published findings a second way and compare.

    uv run python ranks/crosscheck.py

Shares nothing with analyze.py except the input matrices. All tests here are exact and use integer
arithmetic: no floating-point p-values, no bootstrap, no numpy. Three things are checked:

1. the matrices against totals the boards publish themselves;
2. every record, its p-value and verdict, and the confirmed steps;
3. the rank ranges, against exact tests with Holm. The study's primary method is a bootstrap, so
   here the two may differ; the size of the disagreement is reported, and it is an error only if
   the exact method separates pairs that contradict the primary one in direction.

Writes the outcome to ranks/crosscheck.json and exits 1 on any mismatch.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from functools import cache
from itertools import groupby
from math import comb, lcm
from pathlib import Path

HERE = Path(__file__).parent
LEVEL = Fraction(1, 20)


@cache
def coin(wins: int, losses: int) -> Fraction:
    """Chance that a fair coin gives at least ``wins`` heads in ``wins + losses`` tosses."""
    n = wins + losses
    if 2 * wins >= n:
        return Fraction(sum(comb(n, k) for k in range(wins, n + 1)), 2**n)
    return 1 - Fraction(sum(comb(n, k) for k in range(wins)), 2**n)


def one_sided(new: list[Fraction], old: list[Fraction]) -> Fraction:
    gaps = [a - b for a, b in zip(new, old, strict=True) if a != b]
    if not gaps:
        return Fraction(1)
    if all(abs(g) == 1 for g in gaps):
        wins = sum(g > 0 for g in gaps)
        return coin(wins, len(gaps) - wins)
    # Count, for every reachable total, the sign patterns that produce it.
    scale = lcm(*(g.denominator for g in gaps))
    whole = [int(g * scale) for g in gaps]
    counts = {0: 1}
    for g in whole:
        after: dict[int, int] = {}
        for total, ways in counts.items():
            for step in (g, -g):
                after[total + step] = after.get(total + step, 0) + ways
        counts = after
    observed = sum(whole)
    return Fraction(sum(w for t, w in counts.items() if t >= observed), 2 ** len(whole))


def load(path: Path) -> tuple[list[str], list[str], list[list[Fraction]]]:
    body = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for s in body["systems"]:
        n = len(s["passes"])
        tries = s["tries"] if isinstance(s["tries"], list) else [s["tries"]] * n
        # Stored to 6 decimals; ARC shares such as 1/3 are restored to exact fractions.
        rows.append(
            [Fraction(p).limit_denominator(60) / t for p, t in zip(s["passes"], tries, strict=True)]
        )
    return [s["name"] for s in body["systems"]], [s["date"] for s in body["systems"]], rows


def records(
    names: list[str], dates: list[str], rows: list[list[Fraction]]
) -> list[tuple[int, int]]:
    total = [sum(r) for r in rows]
    champions = []
    for _, day in groupby(sorted(range(len(names)), key=lambda i: dates[i]), lambda i: dates[i]):
        champions.append(min(day, key=lambda i: (-total[i], names[i])))
    out, king = [], champions[0]
    for challenger in champions[1:]:
        if total[challenger] > total[king]:
            out.append((challenger, king))
            king = challenger
    return out


def exact_ranges(rows: list[list[Fraction]]) -> list[tuple[int, int]]:
    size = len(rows)
    total = [sum(r) for r in rows]
    tested = []
    for a in range(size):
        for b in range(size):
            if total[a] > total[b] or (total[a] == total[b] and a < b):
                tested.append((min(Fraction(1), 2 * one_sided(rows[a], rows[b])), a, b))
    tested.sort()
    above, below = [0] * size, [0] * size
    for done, (p, a, b) in enumerate(tested):
        if p * (len(tested) - done) >= LEVEL:
            break  # Holm stops at the first test that is not significant
        above[b] += 1
        below[a] += 1
    return [(1 + above[i], size - below[i]) for i in range(size)]


def published_totals() -> tuple[int, list[str]]:
    """Compare with scores computed by the boards. Needs the sources fetched by fetch.py."""
    problems, checked = [], 0
    for version in (1, 2):
        names, _, rows = load(HERE / "data" / f"arc-agi-{version}.json")
        for name, row in zip(names, rows, strict=True):
            path = HERE / ".cache" / f"arc-agi-{version}" / name / "results.json"
            if not path.exists():
                continue
            theirs = json.loads(path.read_text(encoding="utf-8")).get("score")
            if theirs is None:
                continue
            checked += 1
            if min(abs(theirs - float(sum(row))), abs(theirs - float(sum(row)) / len(row))) > 0.01:
                problems.append(f"arc-agi-{version} {name}: {theirs} vs {float(sum(row)):.3f}")
    names, _, rows = load(HERE / "data" / "multi-swe-bench.json")
    for name, row in zip(names, rows, strict=True):
        theirs = 0
        for path in (HERE / ".cache" / "multi-swe-bench" / "evaluation").glob(
            "*/verified/*/results"
        ):
            language = path.parents[2].name
            if path.parent.name == name and language != "python":
                body = json.loads((path / "results.json").read_text(encoding="utf-8"))
                theirs += body["resolved_instances"]
        checked += 1
        if theirs != sum(row):
            problems.append(f"multi-swe-bench {name}: {theirs} vs {sum(row)}")
    print(f"published totals: {checked - len(problems)} of {checked} match")
    return checked, problems


def main() -> int:
    study = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["boards"]
    totals, problems = published_totals() if (HERE / ".cache").exists() else (0, [])
    boards = {}
    for path in sorted((HERE / "data").rglob("*.json")):
        names, dates, rows = load(path)
        claimed = study[path.stem]
        size = len(rows[0])
        note = ""
        if claimed["records"]:
            mine = records(names, dates, rows)
            theirs = claimed["records"]["events"]
            pairs = [(names[a], names[b]) for a, b in mine]
            if pairs != [(e["new"], e["old"]) for e in theirs]:
                problems.append(f"{path.stem}: different record history")
            ps = [one_sided(rows[a], rows[b]) for a, b in mine]
            for (new, _), p, e in zip(pairs, ps, theirs, strict=False):
                if abs(float(p) - e["p"]) > 1e-9 or (p < LEVEL) != (e["verdict"] == "separated"):
                    problems.append(f"{path.stem}: {new}: p = {float(p):.6f} vs {e['p']:.6f}")
            steps, last = 0, mine[0][1] if mine else 0
            for challenger, _ in mine:
                if one_sided(rows[challenger], rows[last]) < LEVEL:
                    steps, last = steps + 1, challenger
            if steps != claimed["records"]["confirmed_steps"]:
                problems.append(f"{path.stem}: {steps} confirmed steps")
            note = f"{len(mine)} records, {sum(p < LEVEL for p in ps)} separated, {steps} steps; "
        ranges = exact_ranges(rows)
        first = sum(low == 1 for low, _ in ranges)
        if first != claimed["ranking"]["alternatives"]["exact tests with Holm"]["could_be_first"]:
            problems.append(f"{path.stem}: exact method gives {first} possible leaders")
        primary = {s["name"]: s for s in claimed["ranking"]["systems"]}
        overlap = 0
        for name, row, (low, high) in zip(names, rows, ranges, strict=True):
            s = primary[name]
            if abs(s["score"] - float(sum(row)) / size) > 1e-6:
                problems.append(f"{path.stem}: {name}: score differs")
            if low > s["worst"] or high < s["best"]:
                problems.append(f"{path.stem}: {name}: rank ranges do not overlap")
            overlap += (low, high) == (s["best"], s["worst"])
        boards[path.stem] = {"systems": len(names), "same_ranges": overlap, "could_be_first": first}
        print(
            f"{claimed['title']}: {note}could be first: {first} exact, "
            f"{claimed['ranking']['could_be_first']} primary; "
            f"{overlap} of {len(names)} rank ranges identical"
        )
    print("\n".join(problems) if problems else "\nno mismatches")
    outcome = {"published_totals_checked": totals, "mismatches": problems, "boards": boards}
    text = json.dumps(outcome, indent=1) + "\n"
    (HERE / "crosscheck.json").write_text(text, encoding="utf-8", newline="\n")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
