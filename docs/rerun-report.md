<!-- Written by reruns/write_up.py. Edit that file, not this one. -->
# Run the same agent twice: how often does the answer change?

**Short answer.** On Terminal-Bench 2.0, rerunning the same system gives a score more than 2 points lower in about **a quarter to a third** of cases: 33% when
single runs of all 66 systems are combined task by task (the main method, and the picture), 24% for complete runs that 20 systems uploaded separately. For
two systems at most 5 points apart, a second full run reverses the pass/fail verdict in **37%** of comparisons, or 30% with complete uploads (tolerated
drop: 2 points). So "what would the full run say?", the question evalbrake answers by default, can
itself have an unstable answer. A new mode, `estimand: reruns`, asks about long-run averages instead. It is rarely wrong, but for small
differences it is usually undecided, and then a planned number of full runs with one test is the better choice.

![100 reruns of the same system, single runs combined task by task, sorted by score change](img/same-agent-twice.svg)

All of this is exploratory: a reviewer had tried the main questions on the same data and we had seen those results before writing the
[protocol](../reruns/PROTOCOL.md). It lists them, and everything we added later.

## 1. What was known

The noise itself is well documented, and the method is not new.

- **Reruns move scores.** [Bjarnason, Silva and Monperrus](https://arxiv.org/abs/2602.07150) ran six agent configurations ten times on SWE-bench Verified. Single runs of one
  configuration differ by 2.2 to 6.0 points. [Identical Runs, Different Results](https://arxiv.org/abs/2609.33812) made 584 runs of one machine learning task: identical runs differ more
  than agents do. [Anthropic](https://www.anthropic.com/engineering/infrastructure-noise) found 6 points on Terminal-Bench 2.0 from resource limits alone.
- **The same data.** [trialnoise](https://github.com/h-a-forster/trialnoise) splits the variance of the Terminal-Bench 2 runs and estimates 17 runs per task to show a 3-point gap.
  [ARCI](https://github.com/ajaysurya1221/agent-reliability-ci) audited how often repeats disagree (median about 15%) and tested for drift. We did not find the share of reversed verdicts or
  changed first places in either.
- **Gates with reruns.** ARCI also has a gate close to our new mode: both versions, a tolerated loss, betting, PASS, BLOCK or INCONCLUSIVE, looking after each complete
  round. [BB-EDGE](https://arxiv.org/abs/2609.32248) does it for leaderboards, [AgentAssay](https://arxiv.org/abs/2603.02601) with Wald's test for one pass rate, [PACE](https://arxiv.org/abs/2606.08106) on discordant pairs.
  [2612.17256](https://arxiv.org/abs/2612.17256) also draws tasks with replacement, for a different target.
- **Fewer tasks instead of more runs.** [DeltaSelect](https://arxiv.org/abs/2609.19607) and [2609.24928](https://arxiv.org/abs/2609.24928) pick informative subsets. [2607.12338](https://arxiv.org/abs/2607.12338), [2607.08522](https://arxiv.org/abs/2607.08522), [2607.17409](https://arxiv.org/abs/2607.17409) and
  [CELEUS](https://arxiv.org/abs/2606.20820) stop early or sample cleverly, mostly from one fixed set of results. [Same Runs, Different Winner](https://arxiv.org/abs/2612.06816) shows that the way step limits are scored can change the winner without any rerun.

What this page adds: how often real reruns reverse a verdict or change first place on this board, and the error and cost of simple choices,
including our own default mode, on the same data.

## 2. Data

The [Terminal-Bench 2.0 leaderboard](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) at commit `572b2614be` (Apache-2.0): 66 systems from 45 agents, 89 tasks, the first five runs of each system on each task by
start time. Three more systems lack five runs on some task. 2.3% of the runs have no grade and count as failed, as on the board. The reduced data is
[one file](../reruns/data/runs.json).

*Run* and *rerun* take one run per task each, never the same one. These are real results; no model is involved in this part.

## 3. What a rerun changes

**The same system twice.**

| The rerun scores | Share | 95% interval | Whole agents resampled | Lowest to highest system |
| --- | --- | --- | --- | --- |
| lower at all | **43.7%** | 42.2% to 44.6% | 42.1% to 44.6% | 0% to 47% |
| more than 2 points lower | **33.0%** | 31.6% to 34.0% | 31.5% to 34.2% | 0% to 40% |
| more than 5 points lower | **10.3%** | 9.4% to 11.2% | 9.1% to 11.5% | 0% to 21% |

A single score has a run-to-run standard deviation of 2.9 points (median system).

**Two systems, one verdict.** The candidate fails if it scores more than 2 points below the baseline.

| Gap between the systems, points | Ordered pairs | Verdict reversed | 95% interval | Margin 0 | Margin 5 |
| --- | --- | --- | --- | --- | --- |
| under 2 | 294 | **47.1%** | 45.6% to 48.5% | 53.5% | 16.3% |
| 2 to 5 | 442 | **30.6%** | 28.4% to 32.6% | 29.6% | 25.6% |
| 5 to 10 | 686 | **6.7%** | 5.5% to 8.2% | 5.0% | 19.6% |
| 10 and more | 2,868 | **0.1%** | 0.0% to 0.1% | 0.0% | 0.5% |
| **at most 5** | 736 | **37.2%** | 35.4% to 39.5% | 39.2% | 21.8% |

Beyond 10 points a rerun almost never matters. Close to the tolerated drop, a verdict from one run is nearly a coin toss.

**First place.** In 34% of reruns, no system is on top both times. With ties broken at random it is 47%. This number is fragile: leaving out one
system moves it between 13% and 36%, because a few systems share the top. 15 systems are first at least once.

## 4. How far to trust these numbers

| Runs used | Systems | Over 2 lower | Over 5 lower | Reversed, gap at most 5 | No shared leader |
| --- | --- | --- | --- | --- | --- |
| **Random runs (main)** | 66 | 33.0% | 10.3% | 37.2% | 34.4% |
| k-th run by start time | 66 | 31.8% | 10.6% | 36.2% | 20.0% |
| Under 1% ungraded runs | 37 | 32.5% | 9.1% | 36.0% | 35.8% |
| Complete separate uploads | 20 | 23.8% | 4.2% | 29.8% | 70.0% |
| The same 20 systems, random runs | 20 | 31.0% | 8.7% | 35.9% | 58.6% |
| Random runs, one constant system left out | 65 | 33.5% | 10.5% | 37.2% | 34.2% |
| Complete uploads, the same one left out | 19 | 25.0% | 4.5% | 29.8% | 70.0% |

- **Complete uploads vary less.** 20 systems uploaded five complete runs separately, which is the cleanest form of "running it again". There, 24% of
  reruns lose more than 2 points (95% interval 18% to 29%), not 33%. If the runs of a task were independent, these systems should show 31% (range by chance 27% to 34%,
  p = 0.001). So the totals of complete uploads vary less than independent reruns would. The check was added after seeing the difference, and is one of several. The data does not
  show the reason, and we do not offer one. **For a cleanly repeated run, a quarter may be a better guess than a third.**
- **One system never varies.** All five runs of one system give the same result on each of the 89 tasks. Its raw records have 445 different ids and start times, and no two files are
  equal, so the files are not copies of each other. The reason is unknown. The main result keeps it, as the rules require. Without it, the main shares barely move (33.5% and
  37.2%), and complete uploads go from 23.8% to 25.0% (95% interval 20% to 30%). It does not cause the low variation: shuffling the other 19 still gives
  33% (p = 0.002).
- **Dates and batches.** For 10 of 66 systems the five runs in order of time spread more than chance allows (p < 0.05; about 3 expected), 4 after correction. So a few systems did change or ran under
  different conditions. The averages barely move: 32% instead of 33%. First place changes in 20%, but from only ten pairs of runs.
- **"True" gaps come from five runs.** When the gap is taken from the three runs not used for the verdicts, 32% are reversed instead of 37%. Noisy gaps mix some clearly
  different systems into the close group.
- **Related systems.** The intervals resample systems, and once more whole agents. They describe these boards' systems, not all agents.

## 5. What each way of testing costs

Now a true answer is needed, so we simulate from known pass rates. Five of five solved does not mean a pass rate of 100%: taking the observed
shares literally makes agents look steadier than they are (repeats disagree in 11.9% of cases, 14.9% in the data). We
smooth them with a beta distribution per system, which gives 14.9%.

The verdict is right if it matches the true averages and a tolerated drop of 2 points. A *pair* is one run of each system on one task; a full run is 89 pairs.
Columns: distance between the true difference and the line at −2 points, 5,000 comparisons each.

![Right, undecided and wrong verdicts per method](img/rerun-costs.svg)

| Wrong / undecided / mean pairs | Nothing changed | under 1 point | 1 to 3 points | 3 to 8 points | 8 to 18 points |
| --- | --- | --- | --- | --- | --- |
| 1 full run | 32.5% / 0% / 89 | 45.1% / 0% / 89 | 30.8% / 0% / 89 | 9.5% / 0% / 89 | 0.4% / 0% / 89 |
| 3 full runs, compare means | 17.9% / 0% / 267 | 40.9% / 0% / 267 | 19.0% / 0% / 267 | 2.3% / 0% / 267 | 0.0% / 0% / 267 |
| 5 full runs, compare means | 13.6% / 0% / 445 | 38.8% / 0% / 445 | 14.1% / 0% / 445 | 0.9% / 0% / 445 | 0.0% / 0% / 445 |
| 3 full runs, one test | 0.6% / 76% / 267 | 3.4% / 89% / 267 | 0.8% / 76% / 267 | 0.0% / 26% / 267 | 0.0% / 1% / 267 |
| 5 full runs, one test | 0.2% / 67% / 445 | 3.0% / 88% / 445 | 0.5% / 67% / 445 | 0.0% / 13% / 445 | 0.0% / 0% / 445 |
| evalbrake `suite` (default) | 32.5% / 0% / 79 | 45.1% / 0% / 82 | 30.8% / 0% / 81 | 9.7% / 0% / 75 | 0.4% / 0% / 55 |
| evalbrake `reruns`, limit 3× | 0.3% / 92% / 257 | 1.2% / 96% / 261 | 0.8% / 94% / 257 | 0.2% / 76% / 235 | 0.0% / 18% / 138 |
| evalbrake `reruns`, limit 5× (default) | 0.3% / 88% / 418 | 1.4% / 96% / 432 | 0.8% / 92% / 423 | 0.2% / 61% / 356 | 0.0% / 7% / 158 |
| evalbrake `reruns`, limit 10× | 0.3% / 80% / 791 | 1.4% / 95% / 857 | 0.8% / 88% / 823 | 0.2% / 34% / 567 | 0.0% / 1% / 169 |
| complete rounds, limit 5× | 0.2% / 88% / 427 | 0.1% / 100% / 444 | 0.0% / 98% / 442 | 0.0% / 64% / 395 | 0.0% / 3% / 189 |
| complete rounds, limit 10× | 0.2% / 77% / 797 | 0.1% / 100% / 888 | 0.0% / 95% / 875 | 0.0% / 35% / 619 | 0.0% / 0% / 195 |

The same by true gap between the systems:

| Wrong / undecided / mean pairs | gap under 2 | gap 2 to 5 | gap 5 to 10 | gap 10 to 20 |
| --- | --- | --- | --- | --- |
| 1 full run | 34.1% / 0% / 89 | 20.7% / 0% / 89 | 5.6% / 0% / 89 | 0.2% / 0% / 89 |
| 3 full runs, compare means | 20.8% / 0% / 267 | 14.2% / 0% / 267 | 1.0% / 0% / 267 | 0.0% / 0% / 267 |
| 5 full runs, compare means | 18.1% / 0% / 445 | 10.4% / 0% / 445 | 0.5% / 0% / 445 | 0.0% / 0% / 445 |
| 3 full runs, one test | 1.0% / 74% / 267 | 0.7% / 51% / 267 | 0.0% / 15% / 267 | 0.0% / 0% / 267 |
| 5 full runs, one test | 0.9% / 65% / 445 | 0.7% / 42% / 445 | 0.0% / 8% / 445 | 0.0% / 0% / 445 |
| evalbrake `suite` (default) | 34.0% / 0% / 81 | 20.7% / 0% / 78 | 5.6% / 0% / 69 | 0.2% / 0% / 50 |
| evalbrake `reruns`, limit 3× | 0.9% / 94% / 256 | 0.6% / 86% / 247 | 0.0% / 57% / 210 | 0.0% / 11% / 117 |
| evalbrake `reruns`, limit 5× (default) | 0.9% / 91% / 421 | 0.6% / 78% / 393 | 0.0% / 39% / 295 | 0.0% / 3% / 128 |
| evalbrake `reruns`, limit 10× | 0.9% / 85% / 814 | 0.7% / 60% / 697 | 0.0% / 20% / 416 | 0.0% / 0% / 133 |
| complete rounds, limit 5× | 0.0% / 97% / 442 | 0.0% / 81% / 421 | 0.0% / 38% / 330 | 0.0% / 2% / 161 |
| complete rounds, limit 10× | 0.0% / 93% / 867 | 0.0% / 63% / 744 | 0.0% / 18% / 453 | 0.0% / 0% / 163 |

**What it shows**

- **One full run is often wrong.** 32% when nothing changed, 9% at 3 to 8 points from the line.
- **Our default mode inherits this.** It matches one full run almost perfectly, at 79 pairs instead of 89, and is wrong just as often about the long run (32%). On a suite
  this small it also saves little.
- **More runs alone help slowly.** Five full runs, comparing means, are still wrong in 14% of unchanged systems, because the comparison may not say "I don't know".
- **The new mode is rarely wrong**: at most 0.8% from 1 point off the line, and 2.3% exactly on it, where up to 5% is allowed each way.
- **It pays for clear differences.** At 8 to 18 points it needs a median of 120 pairs, against 267 for three full runs.

**Where the new mode is worse**

- **Small or no difference.** When nothing changed, it is undecided in 88% after up to 5 full runs' worth. Five planned full runs with one test are undecided in
  67%, with a similar error rate. At 3 to 8 points it is 61% against 13%. Three full runs with one test beat it too, at lower cost. The price of being
  allowed to stop at any time is power.
- **Wrong when it does decide.** Within 1 point of the line it decides only 5% of comparisons, but 30% of those verdicts are wrong. The guarantee counts all comparisons, not just decided ones.
- **Complete rounds decide slightly more often** when nothing changed (77% undecided against 80% at 10×), since every task counts equally often. Ours stops
  earlier on clear differences and needs no complete rounds. That rule is ARCI's formula in our code, at our error level (ARCI itself is stricter and defaults to a tolerated drop of 10 points).

The one-look test uses a normal approximation. Here it held its 5% (4.9% and 5.4% on the line), but only if the number of runs is fixed
in advance and one looks once.

| True difference exactly on the line | Pass | Fail | Undecided |
| --- | --- | --- | --- |
| 1 full run | 50.2% | 49.8% | 0.0% |
| 3 full runs, compare means | 50.0% | 50.0% | 0.0% |
| 3 full runs, one test | 4.9% | 5.4% | 89.7% |
| 5 full runs, compare means | 49.5% | 50.5% | 0.0% |
| 5 full runs, one test | 4.7% | 5.2% | 90.1% |
| evalbrake `suite` (default) | 50.4% | 49.5% | 0.0% |
| evalbrake `reruns`, limit 3× | 1.9% | 1.7% | 96.4% |
| evalbrake `reruns`, limit 5× (default) | 2.1% | 2.0% | 96.0% |
| evalbrake `reruns`, limit 10× | 2.3% | 2.2% | 95.5% |
| complete rounds, limit 5× | 0.2% | 0.0% | 99.8% |
| complete rounds, limit 10× | 0.2% | 0.0% | 99.8% |

**Does the smoothing matter?** With the observed shares as truth, the pattern is the same: one run is wrong in 32% when nothing changed, and the new mode is undecided in 86% (5×).

**A realistic tolerance.** With 89 tasks, clearing an unchanged system to within 2 points is close to hopeless. What helps is a larger suite or a wider margin (a new simulation, so the first row differs slightly from above):

| Tolerated drop | 1 full run: wrong | 3 full runs, one test: undecided / pairs | `reruns` 5×: undecided / pairs | `reruns` 10× |
| --- | --- | --- | --- | --- |
| 2 points | 32.4% | 75% / 267 | 88% / 417 | 80% / 792 |
| 3 points | 23.9% | 62% / 267 | 79% / 398 | 60% / 705 |
| 5 points | 10.2% | 31% / 267 | 47% / 326 | 17% / 457 |
| 10 points | 1.2% | 1% / 267 | 2% / 136 | 0% / 138 |

## 6. The new mode

Set `gate.estimand: reruns`. The target is `d`, the difference between the two systems' long-run mean scores on *this* suite.

**Rule.** Draw a task uniformly at random, with replacement. Run both systems on it afresh. Feed the difference to the same betting process as in the
other modes, with the plain null mean. Stop when `d < -margin` or `d >= -margin` is proven, or at the limit, with INCONCLUSIVE.

**Why the guarantee holds.** Let `b_i` and `c_i` be the long-run means on task `i`, and `D` the next difference. The draw ignores the past, and a fresh run has the same mean
whatever happened before. So, given everything seen so far, the mean of `D` is `average(c_i - b_i) = d`. If in truth `d <= -margin`, each bet on "above" multiplies the stake by a factor
with mean at most 1. The stake is then a nonnegative supermartingale, and by Ville's inequality the chance that it *ever* reaches `1/alpha` is at most `alpha`. The other
direction is the same. Tasks may differ in any way and be related in any way, one may look after every pair, and stopping for money or patience does no harm.

**What it assumes.** The long-run means stay constant during the comparison, so no silent model update. New runs do not depend on old ones: no response cache, no
fixed sampling seed. evalbrake cannot check either.

**The cache** cannot turn one result into two. In this mode its key includes the seed of the comparison, the side, the suite and the number of the draw. The same seed resumes an
interrupted or undecided comparison, also with a higher `run.max_pairs`. Any other seed starts from nothing.

**The forecast.** An undecided report says roughly how many more pairs a verdict needs. In our check (undecided after 5×, 1 to 8 points from the line) the median comparison needed 0.65 times the forecast
total, half were between 0.32 and 0.96, and 17% needed more than twice as many. Treat it as an order of magnitude.

**Recorded runs.** `evalbrake replay --estimand reruns` takes files with several lines per case and uses each run once. Random draws hit some task too often long before the data is used up: with 5
runs per task, the first shortage comes after a median of 150 of 445 pairs (3 runs: 68, 10 runs: 409). It then stops undecided. **If the runs already exist, a one-look test on all of them is better**, for
example with [agentstats](https://pypi.org/project/agentstats/).

## 7. Which one to use

| Situation | Use |
| --- | --- |
| Results are deterministic, or you only need the verdict of one full run | default mode |
| Results vary, and you expect a clear difference or want to catch a bad regression early | `estimand: reruns` |
| Results vary, and the difference may be small | plan 3 to 5 full runs, or more, and test once at the end |
| Runs already recorded | one test on all of them |
| Undecided anyway | more tasks or a wider margin; do not read it as "equal" |

## 8. Checked twice

[A second script](../reruns/crosscheck.py) shares no code with the first. It computes section 3 without simulation, from the exact distribution of the scores, and replays a sample of section 5 through evalbrake's
public interface. 107 numbers compared, 0 mismatches ([all of them](../reruns/crosscheck.json)). It also repeats the shares for complete uploads, with and without the constant system, but not the other checks of section 4 or the forecast.

## 9. Limits

- One benchmark with 89 tasks. Noise shrinks with the number of tasks: on 500 tasks, all of these shares would be smaller.
- Submissions are not controlled experiments. Runs of one system can differ in date, machine or model version.
- Section 5 is a simulation based on smoothed pass rates of real systems. Systems are not a random sample of anything.
- The long-run mean on this suite says nothing about other tasks. For that, see `estimand: population`.

## Reproduce

```
uv run python reruns/reproduce.py            # about 6 minutes on a laptop, no GPU, no model
uv run python reruns/reproduce.py --fetch    # also rebuild runs.json from the raw trials (large download)
```
