# Draft issue for vtensor/evalsig (not submitted)

**Title:** `sequential_gate` can exceed alpha many times over on skewed graded scores

`sequential_gate` plugs the sample standard deviation into the mixture boundary
(`confidence_sequence`: `sigma = d.std(ddof=1)`). The docstring notes that the guarantee needs an upper bound on
the per-item SD, but the default is `sigma_bound=None`, and `docs/concepts/sequential-testing.md` says the
interval is valid for all sample sizes simultaneously.

With pass/fail differences the default is fine, in fact conservative. With graded scores it can fail badly:
if most differences are small and a few are large, the sample SD is tiny until the first large one arrives,
and `min_n=30` is often too short to see one.

**Reproduction** (evalsig 0.1.2, same code on `main` on 2026-12-24): differences of +0.01 or +0.02, and
-0.735 with probability 0.02, so the mean is exactly 0. 1,000 runs of 300 items, `alpha=0.05`,
`alternative="greater"`:

| | stopped and reported an improvement |
|---|---|
| default | 56.1% |
| `sigma_bound=1.0` | 0.0% |
| default, pass/fail differences | 0.8% |

Script: `evalsig_repro.py` next to this file.

**Suggestions**, smallest first:

1. Say in the docs and the docstring of `sequential_gate` that without `sigma_bound` the guarantee is
   asymptotic, and when that matters.
2. Add `--sigma-bound` to `evalsig watch` and recommend it for graded metrics. For differences of scores in
   [0, 1], 1.0 is always valid.
3. Default to a bound that is valid without tuning, such as an empirical-Bernstein or betting confidence
   sequence for bounded data (Howard et al. 2021, theorem 4; Waudby-Smith and Ramdas 2024).

I can send a pull request for 1 and 2, with the reproduction as a regression test.
