"""Turn results.json into the report, its figures and the numbers in the README.

uv run python reruns/write_up.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
ROOT = HERE.parent
FIGURES = ROOT / "docs" / "img"
REPORT = ROOT / "docs" / "rerun-report.md"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


R = read(HERE / "results.json")
CHECK = read(HERE / "crosscheck.json")
A, C, B, SHARES = R["a"], R["checks"], R["b"]["main"], R["b"]["observed shares"]
SAME = B["nothing changed"]
TASKS = R["tasks"]

INK, MUTED, GRID, SURFACE = "#1c1f24", "#5d6570", "#e4e7eb", "#ffffff"
RIGHT, OPEN, WRONG = "#257de0", "#d5dae0", "#f47230"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "svg.fonttype": "path",
        "svg.hashsalt": "evalbrake",
        "figure.facecolor": SURFACE,
        "text.color": INK,
    }
)

NAMES = {
    "1 full run": "1 full run",
    "3 full runs": "3 full runs, compare means",
    "5 full runs": "5 full runs, compare means",
    "3 full runs, one test": "3 full runs, one test",
    "5 full runs, one test": "5 full runs, one test",
    "suite mode": "evalbrake `suite` (default)",
    "reruns mode, up to 3x": "evalbrake `reruns`, limit 3×",
    "reruns mode, up to 5x": "evalbrake `reruns`, limit 5× (default)",
    "reruns mode, up to 10x": "evalbrake `reruns`, limit 10×",
    "complete rounds, up to 5x": "complete rounds, limit 5×",
    "complete rounds, up to 10x": "complete rounds, limit 10×",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def span(interval: list[float], digits: int = 1) -> str:
    return " to ".join(pct(x, digits) for x in interval)


def table(head: list[str], rows: list[list[Any]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# --- figures --------------------------------------------------------------------------------


def figure_twice() -> None:
    """100 reruns, one square each, sorted by how far the score moved."""
    big, some = A["self"]["5"]["share"], A["self"]["2"]["share"]
    clean = C["separate uploads"]
    counts = [round(100 * big), round(100 * some) - round(100 * big)]
    middle = 100 - 2 * sum(counts)
    groups = [
        (counts[0], "#c8480a", "over 5 points\nlower"),
        (counts[1], "#f9a87f", "2 to 5\nlower"),
        (middle, OPEN, "about the same\n(within 2 points)"),
        (counts[1], "#93bff2", "2 to 5\nhigher"),
        (counts[0], "#1b62b5", "over 5 points\nhigher"),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    rows, x = 5, 0.0
    lefts = []
    for count, colour, label in groups:
        start = x
        for i in range(count):
            ax.add_patch(
                FancyBboxPatch(
                    (x + i // rows + 0.08, -(i % rows) - 0.92),
                    0.84,
                    0.84,
                    boxstyle="round,pad=0,rounding_size=0.12",
                    fc=colour,
                    ec="none",
                )
            )
        width = -(-count // rows)
        lefts.append((start, width))
        ax.text(start + width / 2, 1.55, str(count), ha="center", fontsize=19, fontweight="bold")
        ax.text(start + width / 2, 0.22, label, ha="center", va="bottom", fontsize=9.5, color=MUTED)
        x += width + 0.9
    ax.text(
        0,
        4.15,
        "Run the same AI agent again.\nAbout 1 time in 4 to 1 time in 3, it looks worse.",
        fontsize=20,
        fontweight="bold",
        linespacing=1.25,
    )
    ax.text(0, 3.05, f"100 reruns on the same {TASKS} tasks, one square each", fontsize=12.5)
    end = lefts[1][0] + lefts[1][1]
    ax.plot([0, 0, end, end], [-5.25, -5.55, -5.55, -5.25], color=INK, lw=1.4)
    ax.text(
        0, -5.8, f"{sum(counts)} in 100 lose more than 2 points", ha="left", va="top", fontsize=13,
        fontweight="semibold",
    )  # fmt: skip
    ax.text(
        x - 0.9,
        -5.9,
        f"This picture: real single runs of {A['systems']} systems, mixed task by task.\n"
        f"Only complete, separately uploaded runs ({clean['systems']} systems): "
        f"{100 * clean['self']['2']:.0f} in 100.\n"
        "Terminal-Bench 2.0",
        ha="right",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    ax.set_xlim(-0.2, x - 0.7)
    ax.set_ylim(-8.2, 6.5)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "same-agent-twice.svg")


def figure_costs() -> None:
    """Right, undecided and wrong for the main methods, at three kinds of truth."""
    methods = [
        ("1 full run", "1 full run"),
        ("suite mode", "evalbrake, default mode"),
        ("3 full runs, one test", "3 full runs, one test"),
        ("5 full runs, one test", "5 full runs, one test"),
        ("reruns mode, up to 5x", "evalbrake reruns, limit 5×"),
        ("reruns mode, up to 10x", "evalbrake reruns, limit 10×"),
    ]
    panels = [
        ("Nothing changed", SAME),
        ("3 to 8 points from the line", B["by distance"]["3 to 8"]),
        ("8 to 18 points from the line", B["by distance"]["8 to 18"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), sharey=True)
    for ax, (title, rows) in zip(axes, panels, strict=True):
        for y, (key, _) in enumerate(methods):
            r = rows[key]
            parts = [
                (1 - r["wrong"] - r["undecided"], RIGHT, "white"),
                (r["undecided"], OPEN, INK),
                (r["wrong"], WRONG, INK),
            ]
            left = 0.0
            for share, colour, ink in parts:
                ax.barh(y, share, left=left, height=0.62, color=colour, ec=SURFACE, lw=1.5)
                if share >= 0.08:
                    ax.text(
                        left + share / 2, y, f"{100 * share:.0f}%", ha="center", va="center",
                        color=ink, fontsize=10,
                    )  # fmt: skip
                left += share
            ax.text(1.03, y, f"{r['mean pairs']:.0f}", va="center", fontsize=10.5)
        ax.text(1.03, -0.78, "pairs", color=MUTED, fontsize=9.5, va="center")
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="semibold", pad=16)
        ax.set_xlim(0, 1.16)
        ax.set_ylim(len(methods) - 0.5, -1.1)
        ax.set_xticks([])
        ax.set_yticks(range(len(methods)), [label for _, label in methods])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (RIGHT, OPEN, WRONG)]
    fig.legend(
        handles,
        ["right verdict", "undecided", "wrong verdict"],
        loc="lower left",
        ncols=3,
        frameon=False,
        bbox_to_anchor=(0.16, -0.06),
    )
    fig.tight_layout(w_pad=2)
    save(fig, "rerun-costs.svg")


# --- tables ---------------------------------------------------------------------------------


def self_table() -> str:
    rows = []
    for points in ("0", "2", "5"):
        r = A["self"][points]
        rows.append(
            [
                "lower at all" if points == "0" else f"more than {points} points lower",
                f"**{pct(r['share'])}**",
                span(r["interval"]),
                span(r["interval_by_agent"]),
                f"{pct(r['range'][0], 0)} to {pct(r['range'][2], 0)}",
            ]
        )
    head = ["The rerun scores", "Share", "95% interval", "Whole agents resampled"]
    return table([*head, "Lowest to highest system"], rows)


def flip_table() -> str:
    rows = []
    for name in ("under 2", "2 to 5", "5 to 10", "10 and more", "at most 5"):
        r = A["flips"]["2"][name]
        others = [pct(A["flips"][m][name]["share"]) for m in ("0", "5")]
        label = f"**{name}**" if name == "at most 5" else name
        rows.append([label, f"{r['pairs']:,}", f"**{pct(r['share'])}**", span(r["interval"])])
        rows[-1] += others
    head = ["Gap between the systems, points", "Ordered pairs", "Verdict reversed", "95% interval"]
    return table([*head, "Margin 0", "Margin 5"], rows)


def check_table() -> str:
    def row(name: str, x: dict[str, Any], flips: float, leader: float) -> list[Any]:
        both = [x["self"][k] for k in ("2", "5")]
        drops = [pct(v["share"] if isinstance(v, dict) else v) for v in both]
        return [name, x.get("systems", A["systems"]), *drops, pct(flips), pct(leader)]

    def full(name: str, x: dict[str, Any]) -> list[Any]:
        flips = x["flips"]["2"]["at most 5"]["share"]
        return row(name, x, flips, x["leader"]["no shared leader"])

    def timed(name: str, x: dict[str, Any]) -> list[Any]:
        return row(name, x, x["flips at most 5"], x["no shared leader"])

    time, uploads = C["in order of time"], C["separate uploads"]
    without = C["without the constant system"]
    rows = [
        full("**Random runs (main)**", A),
        timed("k-th run by start time", time),
        full("Under 1% ungraded runs", C["under 1% ungraded"]),
        timed("Complete separate uploads", uploads),
        full("The same 20 systems, random runs", uploads["same systems, random runs"]),
        full("Random runs, one constant system left out", without["all"]),
        timed("Complete uploads, the same one left out", without["separate uploads"]),
    ]
    head = ["Runs used", "Systems", "Over 2 lower", "Over 5 lower", "Reversed, gap at most 5"]
    return table([*head, "No shared leader"], rows)


def method_table(groups: list[tuple[str, dict[str, Any]]], methods: list[str]) -> str:
    rows = []
    for m in methods:
        row = [NAMES[m]]
        for _, g in groups:
            r = g[m]
            row.append(f"{pct(r['wrong'])} / {pct(r['undecided'], 0)} / {r['mean pairs']:.0f}")
        rows.append(row)
    return table(["Wrong / undecided / mean pairs", *(name for name, _ in groups)], rows)


def line_table() -> str:
    rows = [
        [NAMES[m], pct(r["pass"]), pct(r["fail"]), pct(r["undecided"])]
        for m, r in B["on the line"].items()
    ]
    return table(["True difference exactly on the line", "Pass", "Fail", "Undecided"], rows)


def margin_table() -> str:
    rows = []
    for points, t in B["wider margins"].items():
        cells = [f"{pct(r['undecided'], 0)} / {r['mean pairs']:.0f}" for r in t.values()]
        rows.append([f"{points} points", pct(t["1 full run"]["wrong"]), *cells[1:]])
    head = ["Tolerated drop", "1 full run: wrong", "3 full runs, one test: undecided / pairs"]
    return table([*head, "`reruns` 5×: undecided / pairs", "`reruns` 10×"], rows)


def short_table() -> str:
    """For the README: what to expect, by how far the truth is from the line."""
    groups = [
        ("Nothing changed", SAME),
        ("3 to 8 points", B["by distance"]["3 to 8"]),
        ("8 to 18 points", B["by distance"]["8 to 18"]),
    ]
    methods = ["1 full run", "suite mode", "3 full runs, one test", "5 full runs, one test"]
    methods += ["reruns mode, up to 5x", "reruns mode, up to 10x"]
    rows = []
    for m in methods:
        row = [NAMES[m]]
        for _, g in groups:
            r = g[m]
            row.append(
                f"{pct(r['wrong'])} wrong, {pct(r['undecided'], 0)} open, {r['mean pairs']:.0f} pairs"
            )
        rows.append(row)
    return table(["", *(name for name, _ in groups)], rows)


# --- text -----------------------------------------------------------------------------------


def report() -> str:
    two = A["self"]["2"]
    near = A["flips"]["2"]["at most 5"]
    leader, time, uploads = A["leader"], C["in order of time"], C["separate uploads"]
    distance, gap, line = B["by distance"], B["by gap"], B["on the line"]
    r5, r10 = "reruns mode, up to 5x", "reruns mode, up to 10x"
    f = B["forecast"]
    order = uploads["self at 2, random order"]
    without = C["without the constant system"]
    left = without["separate uploads"]
    groups = [("Nothing changed", SAME)]
    groups += [
        (f"{name} point{'' if name == 'under 1' else 's'}", distance[name]) for name in distance
    ]
    by_gap = [(f"gap {name}", gap[name]) for name in gap]
    most = list(NAMES)
    lasts = R["recorded runs last"]
    left_out = leader["one system left out"]
    return f"""<!-- Written by reruns/write_up.py. Edit that file, not this one. -->
# Run the same agent twice: how often does the answer change?

**Short answer.** On Terminal-Bench 2.0, rerunning the same system gives a score more than 2 points lower in about **a quarter to a third** of cases: {pct(two["share"], 0)} when
single runs of all {A["systems"]} systems are combined task by task (the main method, and the picture), {pct(uploads["self"]["2"], 0)} for complete runs that {uploads["systems"]} systems uploaded separately. For
two systems at most 5 points apart, a second full run reverses the pass/fail verdict in **{pct(near["share"], 0)}** of comparisons, or {pct(uploads["flips at most 5"], 0)} with complete uploads (tolerated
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

The [Terminal-Bench 2.0 leaderboard](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) at commit `{R["commit"][:10]}` (Apache-2.0): {A["systems"]} systems from {R["agents"]} agents, {TASKS} tasks, the first five runs of each system on each task by
start time. Three more systems lack five runs on some task. {pct(R["ungraded share"])} of the runs have no grade and count as failed, as on the board. The reduced data is
[one file](../reruns/data/runs.json).

*Run* and *rerun* take one run per task each, never the same one. These are real results; no model is involved in this part.

## 3. What a rerun changes

**The same system twice.**

{self_table()}

A single score has a run-to-run standard deviation of {A["self_sd_points"]:.1f} points (median system).

**Two systems, one verdict.** The candidate fails if it scores more than 2 points below the baseline.

{flip_table()}

Beyond 10 points a rerun almost never matters. Close to the tolerated drop, a verdict from one run is nearly a coin toss.

**First place.** In {pct(leader["no shared leader"], 0)} of reruns, no system is on top both times. With ties broken at random it is {pct(leader["ties broken at random"], 0)}. This number is fragile: leaving out one
system moves it between {pct(left_out[0], 0)} and {pct(left_out[1], 0)}, because a few systems share the top. {leader["ever first"]} systems are first at least once.

## 4. How far to trust these numbers

{check_table()}

- **Complete uploads vary less.** {uploads["systems"]} systems uploaded five complete runs separately, which is the cleanest form of "running it again". There, {pct(uploads["self"]["2"], 0)} of
  reruns lose more than 2 points (95% interval {span(uploads["self at 2, interval"], 0)}), not {pct(two["share"], 0)}. If the runs of a task were independent, these systems should show {pct(order[1], 0)} (range by chance {pct(order[0], 0)} to {pct(order[2], 0)},
  p = {uploads["self at 2, p two-sided"]:g}). So the totals of complete uploads vary less than independent reruns would. The check was added after seeing the difference, and is one of several. The data does not
  show the reason, and we do not offer one. **For a cleanly repeated run, a quarter may be a better guess than a third.**
- **One system never varies.** All five runs of one system give the same result on each of the {TASKS} tasks. Its raw records have 445 different ids and start times, and no two files are
  equal, so the files are not copies of each other. The reason is unknown. The main result keeps it, as the rules require. Without it, the main shares barely move ({pct(without["all"]["self"]["2"]["share"])} and
  {pct(without["all"]["flips"]["2"]["at most 5"]["share"])}), and complete uploads go from {pct(uploads["self"]["2"])} to {pct(left["self"]["2"])} (95% interval {span(left["self at 2, interval"], 0)}). It does not cause the low variation: shuffling the other {left["systems"]} still gives
  {pct(left["self at 2, random order"][1], 0)} (p = {left["self at 2, p two-sided"]:g}).
- **Dates and batches.** For {time["spread beyond chance"]["p under 0.05"]} of {A["systems"]} systems the five runs in order of time spread more than chance allows (p < 0.05; about {time["spread beyond chance"]["expected by chance"]:.0f} expected), {time["spread beyond chance"]["after Holm"]} after correction. So a few systems did change or ran under
  different conditions. The averages barely move: {pct(time["self"]["2"], 0)} instead of {pct(two["share"], 0)}. First place changes in {pct(time["no shared leader"], 0)}, but from only ten pairs of runs.
- **"True" gaps come from five runs.** When the gap is taken from the three runs not used for the verdicts, {pct(C["gap from other runs"]["at most 5"], 0)} are reversed instead of {pct(near["share"], 0)}. Noisy gaps mix some clearly
  different systems into the close group.
- **Related systems.** The intervals resample systems, and once more whole agents. They describe these boards' systems, not all agents.

## 5. What each way of testing costs

Now a true answer is needed, so we simulate from known pass rates. Five of five solved does not mean a pass rate of 100%: taking the observed
shares literally makes agents look steadier than they are (repeats disagree in {pct(SHARES["disagreement"]["world"])} of cases, {pct(SHARES["disagreement"]["data"])} in the data). We
smooth them with a beta distribution per system, which gives {pct(B["disagreement"]["world"])}.

The verdict is right if it matches the true averages and a tolerated drop of 2 points. A *pair* is one run of each system on one task; a full run is {TASKS} pairs.
Columns: distance between the true difference and the line at −2 points, 5,000 comparisons each.

![Right, undecided and wrong verdicts per method](img/rerun-costs.svg)

{method_table(groups, most)}

The same by true gap between the systems:

{method_table(by_gap, most)}

**What it shows**

- **One full run is often wrong.** {pct(SAME["1 full run"]["wrong"], 0)} when nothing changed, {pct(distance["3 to 8"]["1 full run"]["wrong"], 0)} at 3 to 8 points from the line.
- **Our default mode inherits this.** It matches one full run almost perfectly, at {SAME["suite mode"]["mean pairs"]:.0f} pairs instead of {TASKS}, and is wrong just as often about the long run ({pct(SAME["suite mode"]["wrong"], 0)}). On a suite
  this small it also saves little.
- **More runs alone help slowly.** Five full runs, comparing means, are still wrong in {pct(SAME["5 full runs"]["wrong"], 0)} of unchanged systems, because the comparison may not say "I don't know".
- **The new mode is rarely wrong**: at most {pct(max(g[r10]["wrong"] for _, g in groups[:1] + groups[2:]))} from 1 point off the line, and {pct(max(line[r10]["pass"], line[r10]["fail"]))} exactly on it, where up to 5% is allowed each way.
- **It pays for clear differences.** At 8 to 18 points it needs a median of {distance["8 to 18"][r10]["median pairs"]:.0f} pairs, against 267 for three full runs.

**Where the new mode is worse**

- **Small or no difference.** When nothing changed, it is undecided in {pct(SAME[r5]["undecided"], 0)} after up to 5 full runs' worth. Five planned full runs with one test are undecided in
  {pct(SAME["5 full runs, one test"]["undecided"], 0)}, with a similar error rate. At 3 to 8 points it is {pct(distance["3 to 8"][r5]["undecided"], 0)} against {pct(distance["3 to 8"]["5 full runs, one test"]["undecided"], 0)}. Three full runs with one test beat it too, at lower cost. The price of being
  allowed to stop at any time is power.
- **Wrong when it does decide.** Within 1 point of the line it decides only {pct(1 - distance["under 1"][r10]["undecided"], 0)} of comparisons, but {pct(distance["under 1"][r10]["wrong if decided"], 0)} of those verdicts are wrong. The guarantee counts all comparisons, not just decided ones.
- **Complete rounds decide slightly more often** when nothing changed ({pct(SAME["complete rounds, up to 10x"]["undecided"], 0)} undecided against {pct(SAME[r10]["undecided"], 0)} at 10×), since every task counts equally often. Ours stops
  earlier on clear differences and needs no complete rounds. That rule is ARCI's formula in our code, at our error level (ARCI itself is stricter and defaults to a tolerated drop of 10 points).

The one-look test uses a normal approximation. Here it held its 5% ({pct(line["3 full runs, one test"]["pass"])} and {pct(line["3 full runs, one test"]["fail"])} on the line), but only if the number of runs is fixed
in advance and one looks once.

{line_table()}

**Does the smoothing matter?** With the observed shares as truth, the pattern is the same: one run is wrong in {pct(SHARES["nothing changed"]["1 full run"]["wrong"], 0)} when nothing changed, and the new mode is undecided in {pct(SHARES["nothing changed"][r5]["undecided"], 0)} (5×).

**A realistic tolerance.** With {TASKS} tasks, clearing an unchanged system to within 2 points is close to hopeless. What helps is a larger suite or a wider margin (a new simulation, so the first row differs slightly from above):

{margin_table()}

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

**The forecast.** An undecided report says roughly how many more pairs a verdict needs. In our check (undecided after 5×, 1 to 8 points from the line) the median comparison needed {f["median actual / forecast"]:.2f} times the forecast
total, half were between {f["quartiles"][0]:.2f} and {f["quartiles"][1]:.2f}, and {pct(f["more than twice the forecast"], 0)} needed more than twice as many. Treat it as an order of magnitude.

**Recorded runs.** `evalbrake replay --estimand reruns` takes files with several lines per case and uses each run once. Random draws hit some task too often long before the data is used up: with 5
runs per task, the first shortage comes after a median of {lasts["5"]:.0f} of 445 pairs (3 runs: {lasts["3"]:.0f}, 10 runs: {lasts["10"]:.0f}). It then stops undecided. **If the runs already exist, a one-look test on all of them is better**, for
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
public interface. {len(CHECK["checks"])} numbers compared, {len(CHECK["mismatches"])} mismatches ([all of them](../reruns/crosscheck.json)). It also repeats the shares for complete uploads, with and without the constant system, but not the other checks of section 4 or the forecast.

## 9. Limits

- One benchmark with {TASKS} tasks. Noise shrinks with the number of tasks: on 500 tasks, all of these shares would be smaller.
- Submissions are not controlled experiments. Runs of one system can differ in date, machine or model version.
- Section 5 is a simulation based on smoothed pass rates of real systems. Systems are not a random sample of anything.
- The long-run mean on this suite says nothing about other tasks. For that, see `estimand: population`.

## Reproduce

```
uv run python reruns/reproduce.py            # about 6 minutes on a laptop, no GPU, no model
uv run python reruns/reproduce.py --fetch    # also rebuild runs.json from the raw trials (large download)
```
"""


def fill(text: str, marker: str, body: str) -> str:
    pattern = rf"(<!-- {marker}:start -->\n).*?(<!-- {marker}:end -->)"
    text, n = re.subn(pattern, lambda m: f"{m[1]}{body}\n{m[2]}", text, flags=re.S)
    if n != 1:
        raise SystemExit(f"README.md needs exactly one {marker} block")
    return text


def readme() -> None:
    some, near = A["self"]["2"]["share"], A["flips"]["2"]["at most 5"]["share"]
    clean = C["separate uploads"]
    if not (0.2 < clean["self"]["2"] < 0.3 and 0.3 < some < 0.37):
        raise SystemExit("'a quarter to a third' no longer describes the results")
    alt = "The same AI agent, run again: about 1 time in 4 to 1 time in 3, it looks worse"
    head = f"""![{alt}](docs/img/same-agent-twice.svg)

**Run the same AI agent again on the same {TASKS} tasks. About a quarter to a third of the time, it scores more than 2 points lower.**
With two agents at most 5 points apart, a second run flips the answer to "is B worse than A?" in {pct(near, 0)} of cases ({pct(clean["flips at most 5"], 0)} with complete runs).

<sub>Two ways to count, both with real runs: {pct(some, 0)} mixes single runs of {A["systems"]} systems task by task (the picture); {pct(clean["self"]["2"], 0)} uses only complete runs, uploaded separately by {clean["systems"]} systems.</sub>"""
    path = ROOT / "README.md"
    text = fill(path.read_text(encoding="utf-8"), "reruns", head)
    text = fill(text, "methods", short_table())
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if CHECK["mismatches"]:
        raise SystemExit("crosscheck.json lists mismatches")
    figure_twice()
    figure_costs()
    REPORT.write_text(report(), encoding="utf-8", newline="\n")
    readme()
    print(f"wrote {REPORT.relative_to(ROOT)}, two figures and the numbers in README.md")


if __name__ == "__main__":
    main()
