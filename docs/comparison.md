# evalbrake and other tools

This page covers evalsig and wald in detail, then [tools that rerun](#tools-that-rerun).

Two open-source tools already did much of this. If one of them fits your case, use it.

| | [evalsig](https://github.com/vtensor/evalsig) 0.1.2 | [wald](https://github.com/david-engelmann/wald) 0.5.1 | evalbrake 0.2.0 |
|---|---|---|---|
| Built for | deciding whether two finished runs differ | early stopping and drift monitoring | stopping a paired eval while it runs |
| Tests for finished runs | paired t, permutation, bootstrap, McNemar | no | no |
| Clustered items | yes, block bootstrap | no | no |
| Power and sample size planning | yes | no | no |
| Reads Inspect AI, lm-eval, HELM | yes | no | no |
| Early stopping | yes, approximate (below) | yes, exact guarantee | yes, exact guarantee |
| Drift detection, many streams with FDR | no | yes | no |
| Languages | Python | Rust, Python | Python |
| Uses the fact that the suite is finite | no | no | yes |
| Runs the evals and keeps commit order | no | no | yes |
| Draws cases again and reruns both systems until proven | no | no | yes (`estimand: reruns`) |
| "Not worse by more than X" as the question | no, `min_delta` asks for an improvement of X | by choosing `null_mean` | yes (`margin`) |

Read from their READMEs, documentation and source in December 2026.

**Choose evalsig** when both runs are finished. A test that looks once at all the data has more power
than any sequential test, and it handles clustered items, which evalbrake does not.
**Choose wald** to monitor production, to test many streams, or to embed a fast library.
**Choose evalbrake** when the suite is fixed, each case costs real money, and you want the
answer the full run would give.

## Same data, side by side

`uv run --group compare python studies/compare_tools.py` feeds 1,000 identical streams of 500 SWE-bench
outcomes to each tool through its public API, with alpha = 0.05, a 2-point margin, and models at most 10
points apart. "False alarm" is measured with the true difference exactly on the margin.

**"Is it worse on cases like these?"** This is what evalsig and wald are built to answer.

| | False alarm | Reached a verdict | Mean cases used |
|---|---|---|---|
| evalsig | 0.5% | 40% | 386 |
| wald | 2.9% | 49% | **348** |
| evalbrake, `estimand: population` | 2.1% | 49% | 354 |

wald and evalbrake use the same family of methods and perform the same here; wald is slightly ahead.

**"What will the full 500 cases say?"** Only evalbrake's default mode is built for this one.

| | False alarm | Reached a verdict | Mean cases used |
|---|---|---|---|
| evalsig | 0.1% | 37% | 402 |
| wald | 1.7% | 48% | 360 |
| evalbrake, `estimand: suite` | 1.6% | 100% | **289** |

The gain comes from asking an easier question, not from a better test: with 480 of 500 cases seen, little is
left to infer. If you want to generalise beyond the suite, this advantage does not exist.

## A caveat about evalsig's sequential test

It estimates the standard deviation from the data seen so far, so its guarantee is approximate. On
pass/fail scores it is conservative, as above. On graded scores with many small gains and rare large losses it
reported an improvement in 56% of runs where the true difference was zero, against 5% allowed.
Passing `sigma_bound=1.0` fixes that. [Reproduction](upstream/evalsig_repro.py) and
[draft report](upstream/evalsig.md); it has not been sent to the maintainers yet.

## Tools that rerun

`estimand: reruns` came late to a crowded field. If results vary from run to run, look at these too.

| Tool | What it does with repeated runs | Better than evalbrake when | Difference |
|---|---|---|---|
| [ARCI](https://github.com/ajaysurya1221/agent-reliability-ci) 3.11 | `check-change` runs both versions in complete rounds and stops with PASS, BLOCK or INCONCLUSIVE, using bets like ours | you want sealed records, critical tasks, importers for Harbor, Inspect or promptfoo, or planning in advance | looks only after complete rounds, allows a 2.5% error per side, default margin 10 points |
| [agentstats](https://pypi.org/project/agentstats/) 0.14 | tests finished repeated runs once, with a tolerated loss | the runs already exist, or you can fix their number in advance: one look has more power | no early stopping in that test. A [review in ARCI's repository](https://github.com/ajaysurya1221/agent-reliability-ci) measured up to 4.2% false passes where 2.5% was intended |
| [AgentAssay](https://arxiv.org/abs/2603.02601) | PASS, FAIL or INCONCLUSIVE for the pass rate of a scenario, with Wilson intervals or Wald's SPRT | you test one scenario many times, or want coverage and mutation testing | assumes independent, identical trials; evalbrake averages over different cases |
| [trialnoise](https://github.com/h-a-forster/trialnoise) | splits score variance into tasks and trials, and computes how many trials a gap needs | you are planning a study | no gate |
| [Peeksafe](https://github.com/sferarc/peeksafe) | finds the individual cases that got worse, with a false discovery rate | you ask *which* case broke, not whether the average fell | one test per case |
| [Harness Tuner](https://github.com/csnyder256/harness-tuner) | paired trials of agent harness variants with an e-process | you compare variants of a coding agent setup | built around harnesses |
| [Statgate](https://github.com/yashchimata/statgate) | sequential batches of new paired cases | you have a stream of new cases | approximate guarantee, by its own documentation; uses each case once |

ARCI, agentstats and trialnoise: their documentation, and for ARCI the source, read in December 2026. Peeksafe, Harness Tuner and Statgate: their
descriptions, partly through ARCI's own list of neighbours. We did not run these tools. For ARCI we rewrote the published rule and ran it at our error level: it decides about as often as ours,
makes fewer wrong verdicts near the line, and ours needs fewer runs when the difference is clear ([numbers](rerun-report.md#5-what-each-way-of-testing-costs)).

What evalbrake's mode does differently is small: it draws single cases with replacement, so it may stop after any pair and still has an exact
guarantee. Papers with the same ingredients are listed in the [report](rerun-report.md#1-what-was-known).
