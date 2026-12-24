"""Turn results.json into the report, its figures and the numbers in the README.

uv run python ranks/write_up.py
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("svg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
ROOT = HERE.parent
FIGURES = ROOT / "docs" / "img"
REPORT = ROOT / "docs" / "leaderboard-report.md"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


BOARDS: dict[str, Any] = read(HERE / "results.json")["boards"]
CHECK = read(HERE / "crosscheck.json")
SOURCES = read(HERE / "sources.json")
DATED = sorted((b for b in BOARDS.values() if b["records"]), key=lambda b: b["items"])
EVERY = sorted(BOARDS.values(), key=lambda b: b["items"])

SURFACE, INK, MUTED, GRID = "#ffffff", "#1c1f24", "#5d6570", "#e4e7eb"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "svg.fonttype": "path",
        "svg.hashsalt": "evalbrake",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "ytick.left": False,
    }
)


def total(key: str) -> int:
    return sum(len(b["records"]["events"]) if key == "events" else b["records"][key] for b in DATED)


RECORDS, SEPARATED = total("events"), total("separated")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def short(name: str) -> str:
    name = re.sub(r"^\d{8}_", "", name).replace("__", ": ").replace("_", " ")
    return name if len(name) <= 60 else name[:57] + "..."


def p_value(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(head: list[str], rows: list[list[Any]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


# --- figures --------------------------------------------------------------------------------


def tile(ax: plt.Axes, x: float, y: float, proven: bool) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.1, y - 0.36),
            0.72,
            0.72,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc=BLUE if proven else SURFACE,
            ec=BLUE if proven else ORANGE,
            lw=1.8,
        )
    )


def figure_records() -> None:
    longest = max(len(b["records"]["events"]) for b in DATED)
    pitch, left = 2.0, -8.4
    width, height = longest + 4.6 - left, pitch * len(DATED) + 4.4
    fig, ax = plt.subplots(figsize=(10.4, 10.4 * height / width))
    for row, b in enumerate(DATED):
        y, events = -pitch * row, b["records"]["events"]
        ax.text(-0.5, y + 0.02, b["title"], ha="right", va="bottom", fontsize=13)
        ax.text(-0.5, y - 0.06, f"{b['items']:,} tasks", ha="right", va="top", color=MUTED)
        for i, e in enumerate(events):
            tile(ax, i, y, e["verdict"] == "separated")
        label = f"{b['records']['separated']} of {len(events)}"
        ax.text(len(events) + 0.4, y, label, va="center", fontsize=13, fontweight="semibold")
    title = f"{RECORDS} new No. 1s. Only {SEPARATED} clearly beat the old one."
    ax.text(left, 3.6, title, fontsize=21, fontweight="bold", va="center")
    tile(ax, left - 0.1, 2.0, True)
    ax.text(left + 1, 2.0, "clearly better than the old No. 1", va="center", fontsize=12)
    tile(ax, 6, 2.0, False)
    ax.text(7.1, 2.0, "too close to call on the board's own tasks", va="center", fontsize=12)
    ax.set_xlim(left, left + width)
    ax.set_ylim(4.4 - height, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "records.svg")


def figure_history() -> None:
    boards = [b for b in DATED if len(b["records"]["events"]) > 1]
    fig, axes = plt.subplots(1, len(boards), figsize=(3.3 * len(boards), 3.7), sharey=True)
    for ax, b in zip(axes, boards, strict=True):
        events, chain = b["records"]["events"], b["records"]["confirmed_chain"]
        days = [date.fromisoformat(chain[0]["date"])]
        scores = [100 * events[0]["old_score"]]
        for e in events:
            days.append(date.fromisoformat(e["date"]))
            scores.append(100 * e["new_score"])
        ax.step(days, scores, where="post", color=ORANGE, lw=2)
        ax.plot(days, scores, "o", ms=6, mfc=SURFACE, mec=ORANGE, mew=1.6)
        firm = [date.fromisoformat(c["date"]) for c in chain]
        ax.plot(firm, [100 * c["score"] for c in chain], "o", ms=8, color=BLUE, mec=SURFACE)
        ax.set_title(b["title"], loc="left", fontsize=12, fontweight="semibold")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelsize=9)
        ax.set_yticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=8, color=BLUE),
        plt.Line2D([], [], marker="o", color=ORANGE, mfc=SURFACE, mew=1.6, lw=2),
    ]
    labels = ["confirmed step: clearly above the previous blue point", "any other record"]
    fig.legend(
        handles, labels, loc="lower left", ncols=2, frameon=False, bbox_to_anchor=(0.03, -0.1)
    )
    fig.tight_layout()
    save(fig, "record-history.svg")


def figure_ranges() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 7.4))
    for ax, b in zip(axes.flat, EVERY, strict=True):
        systems = b["ranking"]["systems"]
        n = len(systems)
        thick = min(6.0, 170 / n)
        for s in systems:
            first = s["best"] == 1
            ax.plot(
                [s["best"] - 0.35, s["worst"] + 0.35],
                [s["rank"]] * 2,
                color=BLUE if first else "#b9c2cc",
                lw=thick,
                solid_capstyle="butt",
            )
        ranks = [s["rank"] for s in systems]
        ax.plot(ranks, ranks, color=INK, lw=1.2)
        ax.set_xlim(0, n + 1)
        ax.set_ylim(n + 1, 0)
        ax.set_xticks([1, n])
        ax.set_yticks([1, n])
        ax.set_title(b["title"], loc="left", fontsize=11.5, fontweight="semibold", pad=20)
        ax.text(
            0,
            1.03,
            f"{b['items']:,} items, {b['ranking']['could_be_first']} of {n} could be first",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=9.5,
        )
    fig.supxlabel("Rank range supported by the data", color=MUTED, fontsize=11)
    fig.supylabel("Published rank", color=MUTED, fontsize=11)
    fig.tight_layout(h_pad=2)
    save(fig, "rank-ranges.svg")


# --- report ---------------------------------------------------------------------------------


def board_table() -> str:
    rows = []
    for key, b in BOARDS.items():
        source = SOURCES["swebench" if key.startswith("swebench") else key]
        title = f"[{b['title']}]({source['url']})"
        licence = b["licence"] or "none stated"
        cluster = f"{b['clusters']} groups" if b["clusters"] else "none"
        rows.append([title, licence, b["systems"], b["excluded"], f"{b['items']:,}", cluster])
    return table(["Board", "Licence", "Systems", "Excluded", "Items", "Item groups"], rows)


def record_table() -> str:
    rows = []
    for b in DATED:
        r = b["records"]
        n = len(r["events"])
        rows.append(
            [
                b["title"],
                f"{b['items']:,}",
                n,
                f"**{r['separated']}**",
                r["practically_equal"],
                n - r["separated"] - r["practically_equal"],
                r["confirmed_steps"],
            ]
        )
    equal, steps = total("practically_equal"), total("confirmed_steps")
    rows.append(
        ["**All**", "", RECORDS, f"**{SEPARATED}**", equal, RECORDS - SEPARATED - equal, steps]
    )
    head = ["Board", "Items", "Records", "Separated", "Practically equal", "Unresolved"]
    return table([*head, "Confirmed steps"], rows)


def robustness_table() -> str:
    rows = []
    for b in DATED:
        r = b["records"]
        drop = (r.get("separated_without_cluster") or {}).values()
        every = r["every_submission"]
        rows.append(
            [
                b["title"],
                f"{r['separated']} of {len(r['events'])}",
                r["separated_two_sided"],
                r["separated_holm"],
                r.get("separated_clustered", "n/a"),
                f"{min(drop)} to {max(drop)}" if drop else "n/a",
                f"{every['separated']} of {every['records']}",
            ]
        )
    head = ["Board", "As planned", "Two-sided", "Holm", "Clustered", "One group left out"]
    return table([*head, "Every submission"], rows)


def ranking_table() -> str:
    rows = []
    for b in EVERY:
        r = b["ranking"]
        rows.append(
            [
                b["title"],
                b["systems"],
                r["could_be_first"],
                f"{r['median_width']:g}",
                r["tiers"],
                f"{r['neighbours_separated']} of {r['neighbours']}",
                pct(r["pairs_separated"], 0),
                f"{100 * r['detectable_gap']:.1f} pts",
            ]
        )
    head = ["Board", "Systems", "Could be first", "Median range width", "Tiers"]
    return table([*head, "Neighbours separated", "All pairs separated", "Detectable gap"], rows)


def alternatives_table() -> str:
    rows = []
    for b in EVERY:
        for method, a in b["ranking"]["alternatives"].items():
            name = f"**{method}**" if method == b["ranking"]["method"] else method
            row = [b["title"], name, a["could_be_first"], f"{a['median_width']:g}", a["tiers"]]
            rows.append([*row, a["neighbours_separated"]])
    head = ["Board", "Method", "Could be first", "Median range width", "Tiers"]
    return table([*head, "Neighbours separated"], rows)


def appendix_records() -> str:
    parts = []
    for b in DATED:
        rows = [
            [
                e["date"],
                short(e["new"]),
                f"{100 * e['old_score']:.1f} → {100 * e['new_score']:.1f}",
                f"{100 * e['low']:+.1f} to {100 * e['high']:+.1f}",
                p_value(e["p"]),
                e["verdict"],
            ]
            for e in b["records"]["events"]
        ]
        head = ["Date", "New leader", "Score, %", "90% interval, pts", "p", "Verdict"]
        parts.append(f"### {b['title']}\n\n{table(head, rows)}")
    return "\n\n".join(parts)


def appendix_ranks() -> str:
    parts = []
    for b in EVERY:
        rows = [
            [
                s["rank"],
                short(s["name"]),
                pct(s["score"]),
                f"{s['best']} to {s['worst']}",
                s["tier"],
            ]
            for s in b["ranking"]["systems"][:10]
        ]
        head = ["Rank", "System", "Score", "95% rank range", "Tier"]
        parts.append(f"### {b['title']}\n\n{table(head, rows)}")
    return "\n\n".join(parts)


def deviations() -> str:
    text = (HERE / "PROTOCOL.md").read_text(encoding="utf-8")
    return text.split("## Deviations\n", 1)[1].strip()


def report() -> str:
    verified, test = BOARDS["swebench-verified"], BOARDS["swebench-test"]
    terminal, mmlu = BOARDS["terminal-bench"], BOARDS["mmlu-pro"]
    vr, tr = verified["records"], terminal["records"]
    launch, noise = vr["since_launch"], terminal["rerun_noise"]
    chain = vr["confirmed_chain"]
    systems = sum(b["systems"] for b in BOARDS.values())
    neighbours = sum(b["ranking"]["neighbours"] for b in EVERY)
    apart = sum(b["ranking"]["neighbours_separated"] for b in EVERY)
    errors = [b["ranking"]["simultaneous_error"] for b in EVERY]
    clustered = [b["records"] for b in DATED if "separated_clustered" in b["records"]]
    test_records = len(test["records"]["events"])
    fallback = [b["title"] for b in EVERY if not b["ranking"]["method"].startswith("max-T")]
    guard = (
        f"It failed on {len(fallback)} of {len(EVERY)} boards ({', '.join(fallback)}), so exact tests with Holm are "
        "used there. The bootstrap is unreliable when two systems differ on only a handful of items."
        if fallback
        else "Every board passed, so the bootstrap is used throughout."
    )
    booted = [k for k, b in BOARDS.items() if b["title"] not in fallback]
    same = sum(CHECK["boards"][k]["same_ranges"] for k in booted)
    compared = sum(BOARDS[k]["systems"] for k in booted)
    return f"""<!-- Generated by ranks/write_up.py from ranks/results.json. Do not edit. -->
# How much of an AI leaderboard ranking is real?

**Summary.** We took the public per-item results of {len(BOARDS)} AI benchmarks ({systems} entries) and asked what
their rankings can support. On the {len(DATED)} boards with submission dates, the top score was beaten
{RECORDS} times. In {SEPARATED} cases ({pct(SEPARATED / RECORDS, 0)}) the new leader is statistically separated from the one it
replaced. In the other {RECORDS - SEPARATED} the board's own tasks cannot tell the two apart. Progress over
longer stretches is real: on SWE-bench Verified, {vr["confirmed_steps"]} successive steps, each separated from the last,
lead from {pct(chain[0]["score"])} to {pct(chain[-1]["score"])}. Of {neighbours} pairs of neighbours across all rankings, {apart} are separated.

![Every record on five leaderboards, marked by whether it is separated from the previous one](img/records.svg)

"Not separated" means the benchmark cannot tell. It does not mean the systems are equally good.

## 1. Question and prior work

Uncertainty in leaderboard ranks is well studied. We build on it and do not claim it as ours:

| Work | What it does |
|---|---|
| [Neuhof and Benjamini, 2606.08679](https://arxiv.org/abs/2606.08679) and [2607.16259](https://arxiv.org/abs/2607.16259) | confidence intervals for leaderboard ranks |
| [Khosravi and Huo, 2609.32211](https://arxiv.org/abs/2609.32211); [Gao et al., 2609.32248](https://arxiv.org/abs/2609.32248) | anytime-valid versions |
| [Kotawala, 2605.30315](https://arxiv.org/abs/2605.30315) | paired resolution diagnostics |
| [Position paper, 2605.17273](https://arxiv.org/abs/2605.17273) | assumptions behind top-model claims, ten boards |
| [SWE-bench audit, 2609.17394](https://arxiv.org/abs/2609.17394) | neighbouring ranks: 0 of 29 separated on Verified, 14 of 23 on Test |

All of these look at a ranking at one moment. We found no earlier count of what happens over time:
**when a record is broken, do the published results separate the new leader from the old one?** Our search was a
handful of queries, not a systematic review.

## 2. Data

{board_table()}

Each source is pinned to a commit in [sources.json](../ranks/sources.json). The SWE-bench repository states no
licence, so its results are downloaded and never redistributed. Entries are excluded when results are missing for
some items, when the score is exactly zero, or when they answer another version of the tasks; every
reason is stored in `ranks/data/*.json`. The three SWE-bench boards share tasks, so
they are not independent evidence. MMLU-Pro and ARC-AGI carry no usable submission dates and are used for
rank ranges only.

## 3. Method

The [protocol](../ranks/PROTOCOL.md) was committed before the scores were analysed, except for SWE-bench Verified,
whose scores we already knew. The git history is the only evidence of that.

**Records.** Walk through the submission dates. The best entry of a day breaks the record if it scores strictly
above everything earlier. Compare it with the entry it replaced, item by item:

- *separated*: exact one-sided paired test, p < 0.05 (McNemar for pass/fail, sign-flip otherwise);
- *practically equal*: not separated, and the 90% interval lies within 2 points of zero;
- *unresolved*: neither.

This is lenient towards the boards: one-sided, no correction for the number of tests, and applied to
gaps already known to be positive. A *confirmed step* is the first record separated from the previous
confirmed one, so small gains can add up.

**Rank ranges.** All pairs of systems are compared at once with a step-down max-T bootstrap over items (Romano-Wolf,
4,000 draws, family-wise error 5%). A system's best possible rank is one plus the number of systems significantly
better; its worst is the number of systems minus those significantly worse. Before use, the procedure was
simulated on each board's own data. Its simultaneous error came out between {pct(min(errors))} and {pct(max(errors))}, depending on the board; the limit
set in advance was 7%. {guard}

**Tiers.** Going down the list, a new tier starts at the first system significantly worse than the current
tier's leader. Members of one tier are not thereby equal, and the last member of a tier need not differ from
the first of the next.

## 4. Records

{record_table()}

- **More items, firmer records.** Terminal-Bench ({terminal["items"]} tasks) separates {tr["separated"]} of {len(tr["events"])}. SWE-bench Test
  ({test["items"]:,} tasks) separates {test["records"]["separated"]} of {test_records}. This is a pattern across few boards, which differ in more than size.
- **Progress is real.** Where a single record proves little, several together do. Blue points below are the
  confirmed steps.
- **Before launch.** SWE-bench Verified was announced on {launch["date"]}, and earlier entries were filled in from older
  runs. From that date on, {launch["separated"]} of {launch["records"]} records are separated.

![Record history with confirmed steps](img/record-history.svg)

### Do the choices matter?

Separated records under other choices:

{robustness_table()}

"Clustered" allows results within one repository to be correlated, with cluster-robust errors and a t distribution.
With few repositories that test is itself approximate, and it can come out above or below the plain one.
No choice separates more than half of the records: two-sided gives {total("separated_two_sided")} of {RECORDS}, Holm within each board
{total("separated_holm")}. On the {len(clustered)} boards with repositories, clustering gives {sum(r["separated_clustered"] for r in clustered)} instead of {sum(r["separated"] for r in clustered)}.

## 5. Rank ranges and tiers

{ranking_table()}

"Detectable gap" is the difference between neighbours near the top that the board would find with 80% power in a
single two-sided test.

![Rank ranges on every board](img/rank-ranges.svg)

Each bar is one system; blue bars reach first place. The black line is the published rank. Boards do separate
strong systems from weak ones ({pct(min(b["ranking"]["pairs_separated"] for b in EVERY), 0)} to {pct(max(b["ranking"]["pairs_separated"] for b in EVERY), 0)} of all pairs). Neighbours are a different matter: only the two
largest boards separate many of them. MMLU-Pro, with {mmlu["items"]:,} questions, does best: {mmlu["ranking"]["neighbours_separated"]} of {mmlu["ranking"]["neighbours"]} neighbours and {mmlu["ranking"]["tiers"]} tiers. If results within a subject are
allowed to be correlated, that drops to {mmlu["ranking"]["alternatives"]["clustered with Holm"]["neighbours_separated"]} neighbours and {mmlu["ranking"]["alternatives"]["clustered with Holm"]["tiers"]} tiers.

### Other methods

{alternatives_table()}

Bold marks the method used above. Subjects and repositories are few, so the clustered version has little power and
serves as a pessimistic bound.

### How much is run-to-run noise?

Terminal-Bench entries repeat every task. For the {noise["systems"]} systems with at least two tries everywhere, repeating the same tasks
moves the score by about {100 * noise["median_rerun_sd"]:.1f} points (one standard deviation, median). Together with the choice of tasks it is
{100 * noise["median_total_sd"]:.1f} points. Rerunning alone therefore accounts for {pct(noise["median_rerun_share"], 0)} of the variance; the rest needs more tasks,
not more runs.

## 6. Independent recomputation

[crosscheck.py](../ranks/crosscheck.py) repeats the work without sharing code, without numpy and without a bootstrap, using
exact integer arithmetic. It found {len(CHECK["mismatches"]) or "no"} mismatches in:

- {CHECK["published_totals_checked"]} totals that ARC Prize and Multi-SWE-bench publish themselves;
- all {RECORDS} records, their p-values and verdicts, and all confirmed steps;
- the scores of all {systems} entries and the number of possible leaders under exact tests with Holm.

On the {len(booted)} boards that use the bootstrap, the exact method is a different test and rank ranges need not coincide. They are
identical for {same} of {compared} entries and overlap for all of them.

The cross-check earned its keep. In the first full run it disagreed with ARC Prize on two totals, and following that up led to a
wrong rule for unanswered inputs and an outdated data file (deviations 3 and 6).

## 7. Limits

- **Only sampling of items is measured**: would the order survive a fresh set of similar tasks? Contamination,
  cheating, cost and usefulness are outside this study.
- **Not separated is not equal.** Only {total("practically_equal")} of {RECORDS} records are shown to be practically equal.
- **A lenient test can still be wrong.** With {RECORDS} tests at 5%, a few separated records may be chance.
- **Leaders are selected.** The top of a list is partly luck, which favours the new leader and is not corrected here.
- **Records depend on dates.** Dates come from folder names and last trials, not from the day a result was made
  public. Withdrawn entries are invisible.
- **Entries are not independent.** Many share a model or scaffold. That affects how far the count generalises,
  not the paired tests.
- **One run per entry** on every board except Terminal-Bench, so run-to-run noise is part of each result.
- **{len(DATED)} dated boards, all about coding or terminal work.** They were chosen because they publish per-item results,
  which most boards do not.

## 8. Deviations from the protocol

{deviations()}

## 9. Reproduce

```
uv sync
uv run python ranks/reproduce.py
```

This downloads the pinned sources (several GB of traffic, mostly ARC and Terminal-Bench), rebuilds the matrices, runs the
analysis and the cross-check, and regenerates this page, its figures and the numbers in the README. It stops at any mismatch. A
[weekly workflow](../.github/workflows/update-ranks.yml) does the same with current data and opens a pull request.

## Appendix A. Every record

{appendix_records()}

## Appendix B. Top ten with rank ranges

{appendix_ranks()}
"""


def readme_parts() -> dict[str, str]:
    alt = f"{RECORDS} new No. 1s on AI leaderboards, {SEPARATED} clearly better than the one before"
    first = f"""![{alt}](docs/img/records.svg)

**On five public AI leaderboards, the top spot changed hands {RECORDS} times. In {RECORDS - SEPARATED} of those, the board's own results
cannot tell the new leader from the old one.**"""
    rows = [
        [
            b["title"],
            f"{b['items']:,}",
            len(b["records"]["events"]),
            f"**{b['records']['separated']}**",
            b["records"]["confirmed_steps"],
        ]
        for b in DATED
    ]
    head = ["Leaderboard", "Tasks", "New No. 1s", "Clearly better than the last", "Confirmed steps"]
    return {"ranks": first, "table": table(head, rows)}


def update_readme() -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, body in readme_parts().items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        before, _, rest = text.partition(start)
        text = f"{before}{start}\n{body}\n{end}{rest.split(end, 1)[1]}"
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_records()
    figure_history()
    figure_ranges()
    REPORT.write_text(report(), encoding="utf-8", newline="\n")
    update_readme()
    print(f"wrote {REPORT.relative_to(ROOT)}: {SEPARATED} of {RECORDS} records separated")


if __name__ == "__main__":
    main()
