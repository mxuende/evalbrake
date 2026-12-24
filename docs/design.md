# Design

## Problem

A pull request changes a prompt, a model or a tool. The eval suite says 82% before and
79% after. Two questions follow, and most eval tooling answers neither:

1. Is that a regression or noise?
2. Did we have to pay for all 500 cases to find out?

Stopping early answers the second and, done naively, ruins the first.

## Decisions

| Decision | Choice | Why, and what was rejected |
|---|---|---|
| Unit of analysis | Paired difference per case | Both systems see the same cases. Pairing removes case difficulty from the noise. |
| Evidence | Betting wealth process, `src/evalbrake/stats/betting.py` | Valid at every sample size at once. Group-sequential designs (O'Brien-Fleming) need the number of looks fixed in advance. Normal-approximation sequential tests are only asymptotically valid, and early stopping happens at small n. |
| Default question | "What would the full suite say?" (finite population, without replacement) | It is what replacing a full run requires, needs no i.i.d. assumption, and always ends in a verdict. `estimand: population` asks the harder question of generalising to unseen cases. |
| Systems whose results vary | `estimand: reruns`: draw a case at random with replacement, run both sides afresh | The full-run verdict is itself noisy ([report](rerun-report.md)). Single draws keep the guarantee exact after every pair; complete rounds would only allow a look per round. Kept optional: it costs more and may end undecided. |
| Cache and reruns | Key includes the comparison's seed, side, suite and draw number | A cached answer is not new evidence. The same seed repeats the same draws, so it can resume; nothing else is shared, not even between two identical sides. |
| Recorded runs used up | Stop, INCONCLUSIVE | Using a run twice would pretend to have more data. |
| Undecided | Say so, with a rough forecast | Forcing a verdict is what makes one full run wrong so often. |
| Repeats of whole trials (`run.trials`) | Rejected with `reruns` | Two ways of repeating at once would be confusing, and one run per draw spreads the money over more cases. |
| Bet sizing | Average over a fixed grid of stakes | Nothing to tune. |
| Commit order | Shuffled order, never completion order | Slow cases fail more. See `runner.py` and the study. |
| Evaluation errors | Abort without a verdict | Dropping crashed cases is selection bias. Scoring them 0 blames the candidate for a rate limit. |
| Seed | Fresh per run, recorded | The guarantee is over the shuffle. A fixed order lets prompts overfit the first cases. |
| Several metrics | Pass needs all, fail needs any at `alpha / k` | Intersection-union on one side, Bonferroni on the other. |

## Module map

```
models.py       Case, Outcome
stats/betting.py  wealth process                     no I/O, numpy only
gate.py         metrics -> verdict, interval, forecast   no I/O
runner.py       shuffle or random draws, concurrency, ordered commit, budget
targets.py      OpenAI-compatible HTTP, command, Python callable
scorers.py      output -> score in [0, 1]
store.py        SQLite cache of outcomes
config.py       YAML -> validated objects
evaluator.py    target + scorers + cache + trials -> Evaluate
report.py       JSON, Markdown
cli.py          evalbrake run / replay
_imports.py     loads user code named in a config (module:function)
```

## Non-goals

A prompt playground, a hosted dashboard, a library of LLM judges, tracing.
