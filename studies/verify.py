"""Check the headline numbers again, with separate code and a different random seed.

    uv run python studies/verify.py

Nothing here imports the study engine. The test, the p-value peeking and the worker
pool are written a second time in plain Python, straight from their definitions, so a
bug in the vectorised study would show up as a disagreement. The production gate is then
run on a sample of the same streams and must stop at the same case.

Exits 1 if any published number lies outside the 99.9% interval of its re-estimate.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

from scipy.stats import binomtest

from evalbrake import Gate, Metric, Verdict

HERE = Path(__file__).parent
SEED = 987654321
STREAMS = 4_000
GATE_CHECKS = 300
SWAPS = 1_500
STAKES = (0.01, 0.03, 0.08, 0.2, 0.4, 0.65, 0.9)


def bettor(diffs: list[int], allowed_drop: int) -> tuple[bool, int]:
    """Return (passed, cases used). ``allowed_drop`` counts cases out of the suite."""
    size = len(diffs)
    # In units of x = (d + 1) / 2, a suite sitting exactly on the margin sums to this.
    target = (size - allowed_drop) / 2
    up, down = [1.0] * len(STAKES), [1.0] * len(STAKES)
    seen = 0.0
    for i, d in enumerate(diffs):
        x, m = (d + 1) / 2, (target - seen) / (size - i)
        if m > 0:
            up = [w * (1 + c * (x / m - 1)) for w, c in zip(up, STAKES, strict=True)]
        if m < 1:
            down = [
                w * (1 + c * ((1 - x) / (1 - m) - 1)) for w, c in zip(down, STAKES, strict=True)
            ]
        seen += x
        left = size - i - 1
        if sum(up) / len(up) >= 20 or seen > target:
            return True, i + 1
        if sum(down) / len(down) >= 20 or seen + left < target:
            return False, i + 1
    return True, size  # landed exactly on the margin


def peeker(diffs: list[int], allowed_drop: int) -> bool:
    """Paired z-test after every case from the 20th, one-sided p < 0.05 either way."""
    margin = allowed_drop / len(diffs)
    total = squares = 0
    for n, d in enumerate(diffs, 1):
        total += d
        squares += d * d
        mean = total / n
        variance = squares / n - mean * mean
        if n >= 20 and variance > 0:
            z = (mean + margin) / math.sqrt(variance / n)
            if abs(z) > 1.645:
                return z > 0
    return total >= -allowed_drop


def as_completed(calls: list[int], workers: int) -> list[int]:
    """Finish order of a pool, by giving each case to the worker that frees up first."""
    free_at = [0] * workers
    ends = []
    for case, duration in enumerate(calls):
        w = min(range(workers), key=free_at.__getitem__)
        free_at[w] += duration
        ends.append((free_at[w], case))
    return [case for _, case in sorted(ends)]


def production_gate(diffs: list[int], margin: float) -> tuple[bool, int]:
    gate = Gate([Metric("resolved", margin)], len(diffs))
    while gate.verdict is Verdict.RUNNING:
        d = diffs[gate.n]
        gate.observe({"resolved": float(d < 0)}, {"resolved": float(d > 0)})
    return gate.verdict is Verdict.PASS, gate.n


def main() -> int:
    rng = random.Random(SEED)
    data = json.loads((HERE / "data" / "swebench_verified.json").read_text(encoding="utf-8"))
    study = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    published = {(e["error"], e["method"], e["workers"]): e["rate"] for e in study["error_rates"]}
    models = [e for e in data["entries"] if "cost" in e and e["resolved"] and not e["missing"]]
    failures = 0

    def check(label: str, claimed: float, hits: int, n: int) -> None:
        nonlocal failures
        ci = binomtest(hits, n).proportion_ci(0.999)
        ok = ci.low <= claimed <= ci.high
        failures += not ok
        print(
            f"  {label:<46}{claimed:>8.1%}{hits / n:>10.1%}"
            f"   [{ci.low:.1%}, {ci.high:.1%}]  {'ok' if ok else 'MISMATCH'}"
        )

    def stream(allowed_offset: int) -> tuple[list[int], list[int], int]:
        while True:
            a, b = rng.sample(models, 2)
            drop = a["resolved"] - b["resolved"]
            if 0 < drop <= 50:
                break
        order = rng.sample(range(500), 500)
        diffs = [int(b["bits"][i]) - int(a["bits"][i]) for i in order]
        return diffs, [b["calls"][i] for i in order], drop + allowed_offset

    print(f"{len(models)} models, {STREAMS:,} streams per error, seed {SEED}")
    print("Worst case: the full-suite verdict hangs on one case out of 500.\n")
    print(f"  {'wrong verdicts':<46}{'study':>8}{'re-run':>10}   99.9% interval")
    mismatched = 0
    # Allowing exactly the true drop: must pass. Allowing one case less: must fail.
    for error, offset in (("wrong_pass", -1), ("wrong_fail", 0)):
        wrong = dict.fromkeys(("bet", "peek", "bet8", "bet500"), 0)
        for s in range(STREAMS):
            diffs, calls, allowed = stream(offset)
            truth = offset == 0
            verdict = bettor(diffs, allowed)
            wrong["bet"] += verdict[0] != truth
            wrong["peek"] += peeker(diffs, allowed) != truth
            for workers in (8, 500):
                finished = [diffs[i] for i in as_completed(calls, workers)]
                wrong[f"bet{workers}"] += bettor(finished, allowed)[0] != truth
            if s < GATE_CHECKS:
                mismatched += production_gate(diffs, allowed / 500) != verdict
        name = error.replace("_", " ")
        for key, label, method, workers in (
            ("peek", "p-value peeking", "p-value peeking", 8),
            ("bet", "evalbrake", "evalbrake", 8),
            ("bet8", "completion order, 8 workers", "evalbrake, completion order", 8),
            ("bet500", "completion order, all at once", "evalbrake, completion order", 500),
        ):
            check(f"{name}: {label}", published[error, method, workers], wrong[key], STREAMS)

    print("\n  production gate vs this re-implementation:", end=" ")
    print(f"{2 * GATE_CHECKS - mismatched} of {2 * GATE_CHECKS} streams identical")
    failures += mismatched > 0

    print("\n  swaps within 5 points, 2-point margin")
    close = [(a, b) for a in models for b in models if a is not b]
    close = [(a, b) for a, b in close if abs(a["resolved"] - b["resolved"]) <= 25]
    agree, share = 0, []
    for _ in range(SWAPS):
        a, b = rng.choice(close)
        order = rng.sample(range(500), 500)
        diffs = [int(b["bits"][i]) - int(a["bits"][i]) for i in order]
        passed, used = bettor(diffs, 10)
        agree += passed == (b["resolved"] - a["resolved"] >= -10)
        paid = min(used + 15, 500)
        share.append(sum(b["cost"][i] for i in order[:paid]) / sum(b["cost"]))
    check("agrees with the full run", study["savings"]["close"]["agreement"], agree, SWAPS)
    mean = sum(share) / SWAPS
    se = math.sqrt(sum((s - mean) ** 2 for s in share) / (SWAPS - 1) / SWAPS)
    claimed = study["savings"]["close"]["mean_spend"]
    ok = abs(claimed - mean) <= 3.29 * se
    failures += not ok
    print(
        f"  {'share of the bill spent':<46}{claimed:>8.1%}{mean:>10.1%}"
        f"   [{mean - 3.29 * se:.1%}, {mean + 3.29 * se:.1%}]  {'ok' if ok else 'MISMATCH'}"
    )
    print("\nall numbers confirmed" if not failures else f"\n{failures} MISMATCHES")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
