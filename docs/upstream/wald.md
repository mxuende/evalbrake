# Draft issue for david-engelmann/wald (not submitted)

**Title:** Docs: feed concurrent eval results in dispatch order, not completion order

`EProcess` is valid when each observation has conditional mean at most `null_mean` given the past. With
concurrent evals that is easy to break by accident: cases that finish first are not a random sample. In the
public SWE-bench Verified results of 39 models run with one scaffold, issues that needed more API
calls were resolved less often for every model (median correlation -0.28).

Replaying those results through a betting test much like `EProcess`, and consuming them in completion order,
the share of regressions that were wrongly passed was (nominal 5%):

| concurrent cases | in shuffled dispatch order | in completion order |
|---|---|---|
| 8 | 1.8% | 1.9% |
| 32 | 1.8% | 3.1% |
| 128 | 1.7% | 10.4% |
| 500, all at once | 1.6% | 27.6% |

These numbers come from the replay in this repository (`studies/run_study.py`), not from wald itself, and the effect
is negligible at 8 workers. It matters for `asyncio.as_completed` over a whole suite.

**Suggestion:** a short note in `docs/design.md`: shuffle once, buffer early finishers, and call `update` in
dispatch order.

**Possible feature, only if it fits the scope:** a `population_size` option for `EProcess`. When the stream is a shuffled
finite suite, betting against the conditional mean `(N*m - S) / (N - t + 1)` (sampling without replacement,
Waudby-Smith and Ramdas 2024) stays valid and always ends in a decision. On streams of 500 cases it needed 289
cases on average where the current test needed 360. It answers a narrower question, what the full suite would
say, so it should be opt-in. For agents whose results vary, that verdict is itself unstable: on Terminal-Bench 2.0, a second full
run reversed it in 37% of comparisons between systems at most 5 points apart, or 30% when only complete, separately uploaded runs count ([study](../rerun-report.md)). For them the
current `EProcess` is the right tool, if cases are drawn at random with replacement and both systems run afresh each time. That may deserve a sentence in the docs too.
