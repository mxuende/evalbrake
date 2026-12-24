# Protocol: how much of an AI leaderboard is real?

Written and committed before any score below was downloaded, except where "Already seen" says
otherwise. The commit order in this repository is the only evidence of that: it was not registered
with a third party. Later changes are listed under "Deviations" and never made silently.

## Already seen

SWE-bench Verified was used to build evalbrake, so its scores, and two results, were known: none of the
49 neighbouring pairs in the top 50 differ significantly, and first place cannot be told apart from
ranks 2 to 9. A published audit reports the same for the top 30 (arXiv:2609.17394). The record
history (question 1) had not been computed for any board. For all other boards only file
layouts and field names were inspected.

## What is already known, and what is new

Rank intervals for leaderboards exist: Neuhof and Benjamini (2606.08679, 2607.16259), anytime-valid
versions by Khosravi and Huo (2609.32211) and Gao et al. (2609.32248), and paired resolution
diagnostics by Kotawala (2605.30315). A position paper tests assumptions behind top-model claims
on ten boards (2605.17273). None of those we read looks at leaderboards *over time*.

The question we could not find answered: **when a leaderboard record is broken, how often do the
published per-item results separate the new record from the one it replaced?** Our search was a handful of
queries, not a systematic review, so this is "we found no earlier count", not "first".

## Data

| Board | Source | Licence | Clusters | Dated |
|---|---|---|---|---|
| SWE-bench Verified, Lite, Test | github SWE-bench/experiments | none stated: fetched, not redistributed | repository | yes, folder name |
| Terminal-Bench 2.0 | HF harborframework/terminal-bench-2-leaderboard | Apache-2.0 | none (task is the unit) | yes, end of last trial |
| Multi-SWE-bench | github multi-swe-bench/experiments | Apache-2.0 | repository | yes, folder name |
| ARC-AGI-1, ARC-AGI-2 public eval | HF arcprize/arc_agi_v{1,2}_public_eval | MIT | none (task is the unit) | no: run dates are backfills |
| MMLU-Pro | github TIGER-AI-Lab/MMLU-Pro | Apache-2.0 | subject | no |

Every source is pinned to a commit. Inclusion rules, fixed now:

- A system needs a result for every item. On the SWE-bench family an unlisted item counts as
  unresolved, as the boards themselves do. ARC and Terminal-Bench systems must cover every task.
  MMLU-Pro systems must cover at least 99% of questions, missing answers count as wrong, and when
  several prompt settings exist only the 5-shot file is used.
- Systems with a score of exactly zero are dropped as broken uploads.
- Multi-SWE-bench: systems with results for all seven non-Python languages, pooled.
- Several trials of one task are averaged; a trial without a verifier result scores 0. ARC tasks score
  the share of test inputs solved by either attempt.

## Question 1 (primary): are broken records real?

Applies to dated boards. Walk through submission dates. The day's best submission breaks the record
if its score is strictly above the best earlier score. The first date only sets the record.

For each broken record, compare the new holder with the one it replaced, item by item:

- **separated**: one-sided exact paired test, p < 0.05, unadjusted;
- **practically equal**: not separated, and the 90% interval for the difference lies within
  2 percentage points of zero;
- **unresolved**: neither. The data cannot say, which is not evidence of equality.

The headline is the pooled count of separated records over all broken records, whatever it turns
out to be. The test is deliberately generous to the leaderboards: one-sided, no multiplicity
correction, and applied to a difference already known to be positive.

Because many small unproven steps can add up to a large real gain, we also report the number of
**confirmed steps**: start from the first record; the next confirmed step is the first later record
that is separated from the last confirmed one; repeat. If there are several confirmed steps, the
board shows real progress even when individual records are not separated, and we will say so
next to the headline.

## Question 2: rank ranges and tiers

For every board, simultaneous 95% rank ranges: a system's best possible rank is one plus the number of
systems significantly better, its worst the number of systems minus those significantly
worse. Significance is decided over all pairs with family-wise error 5%.

- **Primary**: step-down max-T bootstrap over items (Romano-Wolf; Mogstad et al. 2024), 4,000 draws. It
  exploits the correlation between pairs and so is more powerful than Holm. We choose the method
  that is *less* likely to support "ranks are noise".
- **Guard**: before use, coverage is checked by simulation. If the simultaneous error rate exceeds 7%
  on a board's design, that board falls back to exact tests with Holm.
- **Tiers**: go down the list; a new tier starts at the first system significantly worse than the
  current tier's leader. Tiers separate leaders from each other. They do not say that members of one
  tier are equal, or that every member differs from the next tier.

Terminal-Bench has repeated trials, so there we also split the variance of a score into
run-to-run noise and choice of tasks.

## Robustness

1. Items from one repository or subject are correlated. Repeat both questions with
   cluster-robust standard errors and t critical values with (clusters - 1) degrees of freedom.
2. Drop each repository or subject in turn and report the range of the headline.
3. Question 1 with two-sided tests, and with Holm correction within each board.
4. Question 1 counting every record-breaking submission instead of one per day.
5. What size of gap could each board detect with 80% power?

## Independent recomputation

The headline, all pairwise tests and the rank ranges are computed a second time by code that shares
nothing with the first except the input matrices and that uses a different method (exact sign or
permutation tests with Holm instead of the bootstrap). Totals are checked against the scores the
boards publish. Disagreements are reported.

## What would not follow

These results concern sampling of items: whether the ranking would survive a fresh set of similar
tasks. They say nothing about contamination, cheating, cost or usefulness, and nothing about whether
two systems are equally good.

## Deviations

Decided after reading file contents but before any score was aggregated or viewed:

1. **ARC answers are graded here.** Upstream leaves the `correct` field empty for many systems, which the
   first version of the reader took for failures. Answers are now compared with the official solutions
   (fchollet/ARC-AGI and arcprize/ARC-AGI-2, Apache-2.0). Where upstream did grade, we agree on every answer.
2. **Terminal-Bench dataset labels.** Submitters name the dataset freely. Only trials labelled as
   version 2.1 are excluded; all other labels in the 2.0 folder count as 2.0.
3. **ARC-AGI-2 revisions and gaps.** Systems that answered test inputs which no longer exist in the official
   tasks are excluded. Some systems lack an answer to one of several inputs of a task; that input counts as
   unsolved. (Until the first full run it was left out of the score. The cross-check then disagreed with
   the published totals of two systems; with this rule all of them match.)
4. **Item sets.** On Terminal-Bench and MMLU-Pro the items are those present in at least half of the
   submissions. A single file made from an older version of the questions would otherwise exclude everyone else.

Added after the record histories of the SWE-bench boards and Multi-SWE-bench had been seen:

5. **Records before a board existed.** SWE-bench Verified was announced on 2024-08-13; earlier entries were
   filled in from older submissions. The pre-specified count includes them. We also report the count
   from the launch date on.

Found after the first full analysis:

6. **Stale ARC-AGI-1 matrix.** The first run used a matrix built before deviation 1 was fixed, with 32 systems.
   All matrices were rebuilt and everything was run again. ARC boards do not enter the record count.
