"""False alarms of evalsig 0.1.2's sequential gate when the true difference is zero.

    uv run --group compare python docs/upstream/evalsig_repro.py

Graded scores (a judge, a similarity) often move a little on most items and a lot on a few.
Until the first large move is seen the sample standard deviation is tiny, so a confidence
sequence built on it is far too narrow.
"""

import numpy as np
from evalsig.inference.sequential import sequential_gate
from wald import EProcess

RUNS, ITEMS, ALPHA = 1_000, 300, 0.05


def small_gains_rare_losses(rng: np.random.Generator) -> np.ndarray:
    """Usually +0.01 or +0.02, one time in fifty a loss of 0.735. The mean is exactly zero."""
    usual = rng.choice([0.01, 0.02], size=ITEMS)
    return np.where(rng.random(ITEMS) < 0.02, -0.735, usual)


def pass_fail(rng: np.random.Generator) -> np.ndarray:
    return rng.choice([-1.0, 0.0, 1.0], size=ITEMS, p=[0.1, 0.8, 0.1])


def wald_stops(d: np.ndarray) -> bool:
    test = EProcess(null_mean=0.5, alpha=ALPHA, side="greater")
    return bool(test.update_until_reject(((d + 1) / 2).tolist()).rejected)


def main() -> None:
    assert abs(0.98 * 0.015 - 0.02 * 0.735) < 1e-15
    print(f"share of {RUNS} runs that report an improvement; {ALPHA:.0%} is allowed")
    for draw in (pass_fail, small_gains_rare_losses):
        rng = np.random.default_rng(1)
        streams = [draw(rng) for _ in range(RUNS)]
        default = np.mean([sequential_gate(d, alpha=ALPHA).stopped for d in streams])
        bound = np.mean([sequential_gate(d, alpha=ALPHA, sigma_bound=1.0).stopped for d in streams])
        other = np.mean([wald_stops(d) for d in streams])
        print(
            f"  {draw.__name__:<24} evalsig {default:6.1%}   "
            f"evalsig, sigma_bound=1 {bound:6.1%}   wald {other:6.1%}"
        )


if __name__ == "__main__":
    main()
