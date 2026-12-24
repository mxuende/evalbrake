# evalbrake: is that AI score difference real?

<!-- ranks:start -->
![70 new No. 1s on AI leaderboards, 25 clearly better than the one before](docs/img/records.svg)

**On five public AI leaderboards, the top spot changed hands 70 times. In 45 of those, the board's own results
cannot tell the new leader from the old one.**
<!-- ranks:end -->

That does not make the two equal, and it does not mean there is no progress: over longer stretches the gains are clear.
It means one new record, taken alone, often proves little. [Method, results and limits](#the-leaderboard-study) are below.

The same question comes up whenever you change a prompt or a model and the eval score moves. This repository also holds
the tool built for that: **evalbrake** compares two versions case by case and stops paying as soon as the answer is proven.

## evalbrake in 30 seconds

You changed a prompt. Your eval has 400 cases, each costs money, and you accept a drop of at most 2 points.

```
$ uv run python examples/python_api.py      # simulated models, no API key needed
Verdict: fail
Cases used: 174 of 400
90% interval for difference: -0.220 to -0.020
Cost: $3.52 of $8.00; saved $4.48
```

After 174 cases the drop was proven to be larger than 2 points, so the other 226 never ran.

Why not watch the p-value and stop when it dips below 0.05? Because every look is another chance to be fooled. In a
worst-case replay of real agent results, that habit waved through **23.7%** of regressions. evalbrake let through **1.8%**; it promises at
most 5%.

## Use it

Python 3.11 or newer. Not on PyPI yet:

```
git clone https://github.com/mxuende/evalbrake && cd evalbrake
pip install .
```

**Two finished runs.** See where the comparison could have stopped. One JSON object per line, `{"id": "1", "scores": {"accuracy": 1.0}}`:

```
evalbrake replay baseline.jsonl candidate.jsonl --metric accuracy:0.02
```

**A live run.** `evalbrake run eval.yaml` calls both systems, caches answers and stops early:

```yaml
suite: cases.jsonl          # {"id": "1", "input": "...", "expected": "..."}
baseline:
  type: openai              # any OpenAI-compatible endpoint; the key is read from OPENAI_API_KEY
  base_url: https://api.openai.com/v1
  model: your-current-model
  prompt: "Answer briefly: {{input}}"
  price_in: 1.0             # dollars per million tokens, used for the budget
  price_out: 4.0
candidate:
  type: openai
  base_url: https://api.openai.com/v1
  model: your-new-model
  prompt: "Answer briefly: {{input}}"
  price_in: 0.2
  price_out: 0.8
metrics:
  accuracy: {scorer: exact, margin: 0.02}
run: {concurrency: 8, budget_usd: 5}
```

Targets can be any OpenAI-compatible endpoint, a command, a Python function or recorded results. Exit codes: 0 pass, 1 fail,
2 inconclusive, 3 error.

**Python.**

```python
from evalbrake import Gate, Metric, run_gate

gate = Gate([Metric("accuracy", margin=0.02)], suite_size=len(cases))
result = await run_gate(cases, baseline, candidate, gate)  # two async functions: Case -> Outcome
print(result.verdict, len(result.committed))
```

**GitHub Actions.** [This workflow](examples/github-actions.yml) blocks a pull request that makes the score worse and posts the
report as a comment.

## What evalbrake does not do for you

From [replaying it on 39 real agents](docs/study.md) (SWE-bench Verified, 500 cases):

- **Close calls save almost nothing.** Over all 1,482 model swaps it spends 32% of the bill, but that average is dominated
  by easy cases. Within 5 points it spends 74%, and 96% when the candidate is 0 to 2 points worse.
- **One of its features rarely matters.** Slow cases fail more often, so evalbrake counts results in shuffled order, not in order of
  completion. At 8 parallel calls this made no visible difference (1.8% against 1.9% wrong passes). It matters when
  hundreds run at once (1.6% against 27.6% at 500).
- **It is not the only tool, or always the best.** [wald](https://github.com/david-engelmann/wald) is slightly ahead when you
  want to generalise beyond your eval set. [evalsig](https://github.com/vtensor/evalsig) is the better choice for two finished
  runs and for grouped cases. [Side-by-side numbers](docs/comparison.md).
- **The guarantee covers your eval set**, by default. Whether the set represents real users is up to you.

The 23.7% and 1.8% come from 20,000 replays in which the verdict hangs on a single case of 500, at 8 parallel calls. "Peeking" is a paired z-test after
every case from the 20th on. A [second implementation](studies/verify.py) with another seed confirms them.

## The leaderboard study

**Question.** When a benchmark record is broken, do the published results separate the new leader from the old one?

**Method.** We used public results for every single task and compared each new leader with the one it replaced on the same tasks, with an
exact test. The [protocol](ranks/PROTOCOL.md) was committed before the analysis (the scores of SWE-bench Verified were already known);
later changes are listed in it. The test is lenient
towards the boards.

<!-- table:start -->
| Leaderboard | Tasks | New No. 1s | Clearly better than the last | Confirmed steps |
| --- | --- | --- | --- | --- |
| Terminal-Bench 2.0 | 89 | 11 | **1** | 4 |
| SWE-bench Lite | 300 | 15 | **6** | 8 |
| SWE-bench Verified | 500 | 30 | **7** | 12 |
| Multi-SWE-bench | 1,632 | 1 | **1** | 1 |
| SWE-bench Test | 2,294 | 13 | **10** | 10 |
<!-- table:end -->

*Confirmed steps* are records clearly above the previous confirmed one: small gains that add up to real progress.

Eight boards also get [rank ranges and tiers](docs/leaderboard-report.md#5-rank-ranges-and-tiers): how high and how low each system could really
stand.

**Limits.** Three of the five boards belong to the SWE-bench family and share tasks. All five are about coding or terminal work. The study
measures luck in the choice of tasks, not contamination or usefulness. Rank uncertainty itself is
[well studied](docs/leaderboard-report.md#1-question-and-prior-work); we found no earlier count over time, after a limited search.

**Read on.** [Full report](docs/leaderboard-report.md) · [Protocol](ranks/PROTOCOL.md) · [Data](ranks/data)

## Reproduce

```
uv sync
uv run python ranks/reproduce.py      # leaderboard study: download, analyse, cross-check, redraw
uv run python studies/reproduce.py    # evalbrake study: the 23.7% and 1.8%, then the second implementation
uv run pytest
```

Both studies download SWE-bench results from their source, because that repository states no licence. The other data is
included under its own licence ([sources](ranks/sources.json)). A weekly workflow refreshes the leaderboard data and opens a pull request.

## How this was made

Most of the code and text was written by AI: Claude Opus designed the study and wrote the statistical core, DeepSeek wrote many
of the supporting modules, and Claude reviewed them. The repository owner set the goals and requirements. No
independent human statistician has reviewed it. That is why the numbers are computed twice, by separate code.

MIT licence. [Design notes](docs/design.md)
