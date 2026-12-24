# Protocol: what changes when the same agent runs again?

Written on 2026-12-24, before our own calculation. The git history is the only evidence of the order; nothing is
registered with a third party. Later changes go under "Deviations".

## Already seen: this is not a blind study

A reviewer of this repository had tried the main questions on the same data, and we had read the results:

- One system against itself, one run per task: the score drops by more than 2 points in about 33% of cases and by more
  than 5 points in about 10%.
- Two systems whose true scores differ by at most 5 points, margin 2 points: a second full run reverses about 37% of the verdicts.
- With one run per task, a second run changes first place in about 40% of cases.
- A trial of the new mode: one full run is wrong in about 28% of comparisons with a gap of 2 to 5 points, the new mode in
  about 1%, but close to the line it stays undecided in over 80% after 890 pairs. At gaps of 10 to 20 points the median is 71 pairs.

So every number here is **exploratory**. What this file fixes is how we count, not a hypothesis. All of it is recomputed
from the raw trial files; the numbers above are not used.

Also known: from earlier work on this board (ranks/), the scores of all systems, and that rerunning accounts for
about a fifth of the variance of a score.

## What exists already

Read in December 2026. None of the following is ours.

- **Reruns move scores.** Bjarnason et al. (2602.07150): ten runs of six agent configurations on SWE-bench Verified; single
  runs of one configuration differ by 2.2 to 6.0 points. 2609.33812: 584 runs on one task, identical runs differ more than agents do.
  Anthropic (2026): resource limits alone move Terminal-Bench 2.0 by 6 points.
- **The same data.** trialnoise splits the variance of Terminal-Bench 2 and computes how many trials a gap needs. ARCI's audit and
  independent review measure how often repeats disagree (median about 15%), test drift over time, and replay a sequential rule.
  Neither reports how often a full rerun reverses a verdict or changes first place. A post by nateg551015 compares all pairs.
- **Tests with reruns and a tolerated loss.** ARCI runs both versions in complete rounds and stops with PASS, BLOCK or
  INCONCLUSIVE, using bets like ours. BB-EDGE (2609.32248) does this for leaderboards. AgentAssay (2603.02601) uses three verdicts
  and Wald's SPRT for a pass rate. 2612.17256 draws tasks with replacement and chooses the number of generations. PACE (2606.08106)
  bets on discordant pairs. harness-tuner, statgate, Peeksafe and agentstats offer related tools.
- **Cheaper evaluation of one fixed set of results.** 2607.12338, 2607.08522, 2607.17409, 2606.20820, 2609.19607, 2609.24928, 2611.41181.

What is left for us: the share of verdicts and first places that a rerun reverses, measured on real reruns; and an
error-and-cost comparison of simple choices, our default mode included, on the same data. The new mode applies known methods.

## Data

Terminal-Bench 2.0 leaderboard, the commit pinned in `ranks/sources.json`, Apache-2.0. The 69 systems and 89 tasks of the leaderboard study.
A system enters if every task has at least five runs (66 do, checked by counting files). Its first five runs per task by start time are
used. A run without a grade scores 0, as on the leaderboard.

A *score* is the mean over the 89 tasks. A *run* of the suite takes one run per task. The 89 tasks are fixed: nothing here is
about other tasks.

## Part A: what a rerun changes

For every system and task, two different runs out of the five are drawn at random; the first makes up "the run", the second "the rerun". They
are real results and no true score is needed. 20,000 repetitions.

- **A1, the same system twice.** Share of reruns scoring more than 2 points lower, and more than 5 points lower. Averaged over systems.
- **A2, reversed verdicts.** For every ordered pair (baseline, candidate): *fail* if the candidate scores more than 2 points below the
  baseline, otherwise *pass*. Share of pairs whose verdict differs between run and rerun, by the absolute gap between the five-run
  means: under 2, 2 to 5, 5 to 10, 10 points and more; and at most 5 together, which is the headline.
- **A3, first place.** Share of repetitions in which no system is at the top both times (ties at the top count as shared). Second version:
  ties broken at random.

**Intervals.** Pairs share systems. 95% intervals come from resampling systems, with weights multiplied for pairs (2,000 draws), and a
second time resampling whole agents (the part of the name before `__`), because one agent often appears with several models. A3 has a
single field of systems; for it we report the range when each system is left out.

**Checks.**

1. *Order in time.* Repeat A1 to A3 with the k-th run by start time in place of random runs (10 pairs of suite runs). If batches
   or dates matter, these differ more than random ones. For systems that uploaded five or more separate jobs, also compare jobs.
   Per system: a permutation test of the spread of the five chronological scores.
2. *Missing grades.* Repeat without systems that have more than 1% missing grades.
3. *Grouping.* In A2 the gap uses the same runs as the verdicts. Repeat with the gap taken from the other three runs.
4. *Margins* of 0 and 5 points instead of 2.

## Part B: what each way of testing costs

Here a true answer is needed, so we build a world in which it is known. Five runs do not give a task's true pass rate: with five
out of five, 1.0 is a guess, and taking it literally makes agents look steadier than they are. Main world: for every system, a beta
distribution is fitted to its task results by maximum likelihood (beta-binomial), and each task gets one draw from its posterior.
Second world: the observed shares themselves. The share of repeats that disagree is compared between each world and the data.

**Methods**, all with a 2-point margin and 5% error allowed in each direction:

| Method | Pairs of runs |
|---|---|
| one full run, compare the two scores | 89 |
| three full runs, compare the means | 267 |
| five full runs, compare the means | 445 |
| three or five full runs, one-look z-test with run variance estimated per task, undecided allowed | 267, 445 |
| evalbrake default mode (`suite`) | at most 89 |
| evalbrake `reruns`, at most 3, 5 or 10 times the suite | at most 267, 445, 890 |
| complete rounds with fixed stakes 1/4 and 1/2 (the ARCI rule, rewritten by us, at our error level) | at most 445, 890 |

20,000 comparisons: ordered pairs of different systems drawn at random within groups by the distance between the true difference and the
line at -2 points: under 1, 1 to 3, 3 to 8, 8 to 18 points, 5,000 each. We report wrong verdicts, undecided comparisons and pairs used (mean and median).
Wrong verdicts are given as a share of all comparisons and of decided ones, since a method that may abstain has an advantage. The groups
also appear by absolute gap, to compare with part A.

**Error exactly on the line.** For pairs with a true drop, the margin is set to that drop. Then passing is wrong at most 5% of the
time and so is failing. This tests the guarantee where it is hardest.

**Unfavourable cases we will report either way:** how often the new mode is undecided near the line; where fixed runs with one look decide
more often for the same cost; where the default mode is cheaper; and how long recorded data lasts when every run is used once.

## The new mode

Each step draws one task uniformly at random, *with replacement*, and runs both systems on it afresh. Let `b_i` and `c_i` be the long-run mean
scores on task i. Given everything seen so far, the next difference has mean `average(c_i - b_i)`, whatever the tasks are like and
however they are related. That is all the existing betting process needs (`population=None`), so Ville's inequality bounds each kind of
wrong verdict by alpha, however often one looks. The assumptions: long-run means do not change during the comparison, and a new run
does not depend on earlier results.

Drawing tasks in complete rounds instead is not valid between rounds with this proof (ARCI's documentation gives a counterexample); we stop at any
draw and pay for it with tasks being visited unevenly.

On synthetic data we tried a control variate that learns each task's difference from earlier draws. It did not decide more often
or sooner in a consistent way, so it was left out. No real result was used for this choice.

An undecided run reports a forecast. After n draws the best sub-bettor has log wealth L; at the same pace a verdict needs
`n * log(7 / alpha) / L` draws in total (7 is the number of stakes). We check the forecast: the median ratio of actual to forecast draws, and how often the actual number is more
than twice the forecast.

## Independent recomputation

A second script shares no code with the first and avoids simulation where possible: A1 and A2 as exact convolutions over tasks
with integers, using the fact that two different runs out of five are drawn. Stated tolerance: the exact value lies within four simulation standard errors. Part B is recomputed with
its own simulation of the verdicts through evalbrake's public `Gate`, for a sample of the comparisons.

## What would not follow

Nothing about other benchmarks or larger suites: run-to-run noise shrinks with the number of tasks. Nothing about which system is best.
Submissions were not run side by side, so differences between two systems include whatever changed between their dates.

## Deviations

1. **Nothing changed** (added before part B was run). A further 5,000 comparisons of a system with itself: true difference zero, margin 2.
   This is the most common use of such a gate, and the groups above contain only different systems.

Added after the first full run had been seen:

2. **Intervals in part B.** They were missing from the plan. They resample systems, as in part A.
3. **Separate uploads.** For the 20 systems with five separate uploads, reruns differed less than random runs of the same systems
   (24% against 31% dropped more than 2 points). We added a comparison with runs shuffled within tasks, to see whether chance explains it.
4. **Wider margins.** With a 2-point margin most comparisons of an unchanged system stay undecided. We added margins of 3, 5 and 10 points
   for that case, to show users what is realistic.
5. **Recomputation.** A1 is exact in integers as planned. A2 uses the same exact distribution in double precision, through a Fourier transform. For A2 the
   tolerance is four standard errors of a single pair, because pairs of one repetition are not independent. First place is simulated again.

Added after an independent review of the finished study:

6. **A system that never varies.** In `MAYA__Claude-4.5-sonnet`, all five uploads give the same result on every one of the 89 tasks (38 solved; six tasks also have ungraded runs, which count as
   not solved). We checked the raw records: 445 different run ids and start times, no two files equal. The reason is unknown. The system stays in the main result, because
   the rules above do not exclude it. A sensitivity result without it was added, for all systems and for complete uploads.
7. **Intervals for complete uploads.** They resample systems, as everywhere else. The recomputation now covers these shares too.
8. **First lines of the README.** They now give the main result and the one for complete uploads together, because the main one alone sounded too certain.
