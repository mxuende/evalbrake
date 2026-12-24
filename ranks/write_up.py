"""Turn results.json into the report, its figures and the numbers in the README.

uv run python ranks/write_up.py
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from statistics import median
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


RESULTS = read(HERE / "results.json")
BOARDS: dict[str, Any] = RESULTS["boards"]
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
PUBLIC = [e for b in DATED for e in b["public_history"]["events"]]
CLEAR = sum(e["verdict"] == "separated" for e in PUBLIC)
RETEST = RESULTS["retests"][0]["main"]  # SWE-bench Verified, tested again on the rest of Test
CLOSE = RETEST["not_separated"]


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def almost(x: float) -> str:
    """A percentage that does not round 99.5% up to 100%."""
    return pct(x, 1 if 0.985 < x < 1 else 0)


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
    longest = max(len(b["public_history"]["events"]) for b in DATED)
    pitch, left = 1.7, -6.9
    width, height = longest + 4.4 - left, pitch * len(DATED) + 5.6
    fig, ax = plt.subplots(figsize=(10.4, 10.4 * height / width))
    for row, b in enumerate(DATED):
        y, events = -pitch * row, b["public_history"]["events"]
        ax.text(-0.5, y + 0.02, b["title"], ha="right", va="bottom", fontsize=13)
        ax.text(-0.5, y - 0.06, f"{b['items']:,} tasks", ha="right", va="top", color=MUTED)
        for i, e in enumerate(events):
            tile(ax, i, y, e["verdict"] == "separated")
        label = f"{b['public_history']['separated']} of {len(events)}"
        ax.text(len(events) + 0.4, y, label, va="center", fontsize=13, fontweight="semibold")
    title = (
        f"{len(PUBLIC)} new No. 1s: {CLEAR} proven better, {len(PUBLIC) - CLEAR} too close to call"
    )
    ax.text(left, 3.2, title, fontsize=20, fontweight="bold", va="center")
    tile(ax, left - 0.1, 1.75, True)
    ax.text(left + 0.9, 1.75, "clearly better than the old No. 1", va="center", fontsize=12)
    tile(ax, 4.2, 1.75, False)
    ax.text(5.2, 1.75, "too close to call on the board's own tasks", va="center", fontsize=12)
    foot = (
        "Too close to call is not wrong. Where close pairs could be tested on "
        f"{RETEST['retest_items']:,} other tasks,\nthe one ahead stayed ahead in "
        f"{CLOSE['same_order']} of {CLOSE['pairs']}."
    )
    ax.text(left, -pitch * len(DATED) + 0.1, foot, va="top", fontsize=12.5, linespacing=1.4)
    ax.set_xlim(left, left + width)
    ax.set_ylim(3.9 - height, 3.9)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "records.svg")


def figure_history() -> None:
    boards = [b for b in DATED if len(b["public_history"]["events"]) > 2]
    fig, axes = plt.subplots(1, len(boards), figsize=(3.3 * len(boards), 3.7), sharey=True)
    for ax, b in zip(axes, boards, strict=True):
        history = b["public_history"]
        events, chain = history["events"], history["confirmed_chain"]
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


def public_table() -> str:
    rows = []
    for b in DATED:
        h = b["public_history"]
        n = len(h["events"])
        close = n - h["separated"] - h["practically_equal"]
        rows.append(
            [b["title"], f"{b['items']:,}", h["since"], n, f"**{h['separated']}**"]
            + [str(x) for x in (h["practically_equal"], close, h["confirmed_steps"])]
        )
    equal = sum(b["public_history"]["practically_equal"] for b in DATED)
    rows.append(
        ["**All**", "", "", len(PUBLIC), f"**{CLEAR}**", equal, len(PUBLIC) - CLEAR - equal, ""]
    )
    head = ["Board", "Items", "Counted from", "Records", "Separated", "Practically equal"]
    return table([*head, "Unresolved", "Confirmed steps"], rows)


def counts_table() -> str:
    live = [b["records"]["since_launch"] for b in DATED]
    after, clear = sum(x["records"] for x in live), sum(x["separated"] for x in live)
    rows = [
        ["Submission dates, everything (fixed in advance)", RECORDS, SEPARATED],
        ["Submission dates, from each board's launch on", after, clear],
        ["**Publication dates, from the launch on (headline)**", len(PUBLIC), CLEAR],
    ]
    return table(
        ["How records are counted", "Records", "Separated", "Share"],
        [[name, n, k, pct(k / n, 0)] for name, n, k in rows],
    )


def record_table() -> str:
    rows = []
    for b in DATED:
        r = b["records"]
        n = len(r["events"])
        equal = r["practically_equal"]
        rows.append(
            [b["title"], n, r["separated"], equal, n - r["separated"] - equal, r["confirmed_steps"]]
        )
    equal = total("practically_equal")
    rows.append(["**All**", RECORDS, SEPARATED, equal, RECORDS - SEPARATED - equal, ""])
    head = ["Board", "Records", "Separated", "Practically equal", "Unresolved", "Confirmed steps"]
    return table(head, rows)


def retest_table() -> str:
    rows = []
    for t in RESULTS["retests"]:
        for group, label in (("separated", "separated"), ("not_separated", "not separated")):
            g = t["main"][group]
            loo = " to ".join(almost(x) for x in g["leave_one_out"])
            interval = " to ".join(almost(x) for x in g["interval"])
            rows.append(
                [
                    f"{t['small']} → {t['large']}",
                    t["main"]["systems"],
                    f"{t['main']['retest_items']:,}",
                    label,
                    f"**{g['same_order']} of {g['pairs']}** ({almost(g['share'])})",
                    loo,
                    interval,
                    g["same_order_significant"],
                    g["reversed_significant"],
                ]
            )
    head = ["First → retest", "Systems", "New tasks", "On the small board", "Same order"]
    head += ["One system left out", "95% interval", "Significant", "Significantly reversed"]
    return table(head, rows)


def retest_sensitivity() -> str:
    rows = []
    for t in RESULTS["retests"]:
        for name, x in t["sensitivity"].items():
            clear, close = (
                f"{x[g]['same_order']} of {x[g]['pairs']}" for g in ("separated", "not_separated")
            )
            rows.append([f"{t['small']} → {t['large']}", name, x["systems"], clear, close])
    head = ["First → retest", "Choice", "Systems", "Separated: same order"]
    return table([*head, "Not separated: same order"], rows)


def close_pairs_table() -> str:
    rows = [
        [
            short(r["higher"]),
            short(r["lower"]),
            f"{100 * r['gap']:+.1f}",
            p_value(r["p"]),
            f"{100 * r['retest_gap']:+.1f}",
            p_value(r["retest_p"]),
        ]
        for r in RETEST["close_pairs"]
    ]
    head = ["Ahead on Verified", "Behind", "Gap, pts", "p", "Gap on new tasks, pts"]
    return table([*head, "p on new tasks"], rows)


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
            for e in b["public_history"]["events"]
        ]
        head = ["Public since", "New leader", "Score, %", "90% interval, pts", "p", "Verdict"]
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
    vr = verified["records"]
    launch, noise = vr["since_launch"], terminal["rerun_noise"]
    systems = sum(b["systems"] for b in BOARDS.values())
    errors = [b["ranking"]["simultaneous_error"] for b in EVERY]
    clustered = [b["records"] for b in DATED if "separated_clustered" in b["records"]]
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
    in_2025 = [e for e in vr["events"] if e["date"].startswith("2025")]
    gaps = [e["gap"] for e in PUBLIC if e["verdict"] != "separated"]
    record_gap = 100 * median(gaps)
    pairs = {(p["higher"], p["lower"]) for p in RETEST["close_pairs"]}
    open_records = [e for e in verified["public_history"]["events"] if e["verdict"] != "separated"]
    direct = sum((e["new"], e["old"]) in pairs for e in open_records)
    lite, other = (t["main"]["not_separated"] for t in RESULTS["retests"][1:])
    clear = [t["main"]["separated"] for t in RESULTS["retests"]]
    return f"""<!-- Generated by ranks/write_up.py from ranks/results.json. Do not edit. -->
# How much of an AI leaderboard ranking is real?

**Summary.** We took the public per-item results of {len(BOARDS)} AI benchmarks ({systems} entries) and asked what
their rankings can support. On the {len(DATED)} boards with dates, a new best result was published {len(PUBLIC)} times after the board was
launched. In {CLEAR} cases ({pct(CLEAR / len(PUBLIC), 0)}) the new leader is statistically separated from the one it replaced; in the other
{len(PUBLIC) - CLEAR} the board's own tasks cannot tell the two apart.

That is a statement about evidence, not about who is better. Where systems on SWE-bench Verified had also been run on
{RETEST["retest_items"]:,} other tasks, the order held for {RETEST["separated"]["same_order"]} of {RETEST["separated"]["pairs"]} separated pairs, and still for {CLOSE["same_order"]} of {CLOSE["pairs"]} pairs that were not
separated. So a small lead usually points the right way, but it is weak evidence taken alone. The retest covers few and mostly older
systems.

![Every public record on five leaderboards, marked by whether it is separated from the previous one](img/records.svg)

## 1. Question and prior work

When a record is broken, do the published results separate the new leader from the old one? And if they do not, is the new
leader still ahead on other tasks?

**An earlier version of this report said that we had found no previous count over time. That was wrong.** The studies below
came first. We read their texts, except Zobel (1998), which we know from the account in Sanderson and Zobel (2005).

| Records and top ranks over time | What they did | How ours differs |
|---|---|---|
| [Card et al. 2020](https://arxiv.org/abs/2010.06595), appendix D | Took 143 SQuAD 2.0 submissions in time order against the best before them. 19 had enough power judging by validation data, and 14 of those were significantly better on the test data; so were 3 of the other 124. | They ask how large a test set must be, which we do not. One board of 2020; ours are five agent boards. |
| [Lin et al. 2021](https://arxiv.org/abs/2102.12887) | Tested the ten successive leaders of MS MARCO document ranking. Each was compared with the *first* one, and the last two with each other. Not significant until the fifth. | We compare every leader with the one it replaced. They study how the metric itself hides differences, which we do not. |
| [Xu et al. 2026](https://arxiv.org/abs/2611.22227), "SOTA or Luck?" | Found that SWE-bench Verified's top score rose 13 times in 2025 and that 7 rises were smaller than the estimated selection bias. Rank intervals and tiers for 14 benchmarks. | They correct scores for the winner's curse, which we do not. They do not test each new leader against the old one. By submission date we also count {len(in_2025)} rises in 2025. |
| [Dong et al. 2026](https://arxiv.org/abs/2611.13541) | Tiers in the top ten of SWE-bench Verified over time: three in September 2024, one or two since March 2025. | They track the top ten, we track the leader. They also study wrong verdicts of the tests, which we do not. |

| Repeating a comparison on other items | What they did |
|---|---|
| Zobel 1998, in [Sanderson and Zobel 2005](https://doi.org/10.1145/1076034.1076064) | Compared 61 search systems on 25 topics and again on 25 others. Pairs that were significant by a t-test kept their order in 97% to 98% of cases. The later paper repeats this at several sizes. |
| [Recht et al. 2019](https://arxiv.org/abs/1902.10811) | Built new test sets for ImageNet and CIFAR-10. Accuracy fell, the order of models was almost exactly preserved. |

| Uncertainty of one ranking | What it does |
|---|---|
| [Neuhof and Benjamini, 2606.08679](https://arxiv.org/abs/2606.08679) and [2607.16259](https://arxiv.org/abs/2607.16259) | confidence intervals for leaderboard ranks |
| [Khosravi and Huo, 2609.32211](https://arxiv.org/abs/2609.32211); [Gao et al., 2609.32248](https://arxiv.org/abs/2609.32248) | anytime-valid versions |
| [Kotawala, 2605.30315](https://arxiv.org/abs/2605.30315) | paired resolution diagnostics |
| [Position paper, 2605.17273](https://arxiv.org/abs/2605.17273) | assumptions behind top-model claims, ten boards |
| [SWE-bench audit, 2609.17394](https://arxiv.org/abs/2609.17394) | neighbouring ranks: 0 of 29 separated on Verified, 14 of 23 on Test |
| [Yarlagadda, blog post](https://dev.to/lokesh_yarlagadda_014ce3d/i-ran-an-exact-paired-test-on-27-public-leaderboards-84-of-adjacent-ranks-cant-be-told-apart-4e6g) | exact tests for neighbours on 27 boards: 854 of 1,016 not separated |

**What is left for us** is an application, not a method: every public record on five current agent boards tested against the one it
replaced, in the order in which entries really became public, and a check of the close calls on tasks the small board does not
contain. Our search was a few dozen queries, not a systematic review, and it has missed relevant work once already.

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

**Records.** Walk through the dates. The best entry of a day breaks the record if it scores strictly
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

**Public history.** An entry counts from the day it was committed to the board's public repository, and a record counts only once the
board itself was public. This was added after the first results were known (deviation 8).

**Retest.** SWE-bench Verified (500 tasks) and Lite (300) are subsets of SWE-bench Test (2,294). For systems on both, we repeat each
comparison on the Test tasks that the small board does not contain. Also added later, and not blind (deviation 9).

## 4. Records

{public_table()}

- **More items, firmer records.** Terminal-Bench ({terminal["items"]} tasks) separates {terminal["public_history"]["separated"]} of {len(terminal["public_history"]["events"])}. SWE-bench Test
  ({test["items"]:,} tasks) separates {test["public_history"]["separated"]} of {len(test["public_history"]["events"])}. This is a pattern across few boards, which differ in more than size.
- **Progress is real.** Where a single record proves little, several together do: the blue points in the figure below are steps that are
  each clearly above the last.

![Public record history with confirmed steps](img/record-history.svg)

### Why the headline is not the number we fixed in advance

{counts_table()}

The protocol counted by submission date. That includes events nobody could have seen. SWE-bench Verified was announced on
{launch["date"]} and earlier entries were filled in. Several entries were submitted early but published after a better one. On
Terminal-Bench, the first "leader" in the data had 42.7%, while an [archived copy](https://web.archive.org/web/20260111075016/https://www.tbench.ai/leaderboard/terminal-bench/2.0) of the website
shows it at rank 34 and 64.9% at the top: the website also ranks entries without public per-task results. That event was the only separated
record of that board. The share of separated records is about the same under all three counts.

As a check, we read the history of the SWE-bench website itself. Every leader it displayed from the launch on is among ours. It is updated in batches and
skipped some leaders that the repository had for a few days.

### The count fixed in advance

{record_table()}

### Do the choices matter?

Separated records under other choices, by submission date:

{robustness_table()}

"Clustered" allows results within one repository to be correlated, with cluster-robust errors and a t distribution.
With few repositories that test is itself approximate, and it can come out above or below the plain one.
No choice separates more than half of the records: two-sided gives {total("separated_two_sided")} of {RECORDS}, Holm within each board
{total("separated_holm")}. On the {len(clustered)} boards with repositories, clustering gives {sum(r["separated_clustered"] for r in clustered)} instead of {sum(r["separated"] for r in clustered)}.

## 5. Retest: do close calls hold up?

{retest_table()}

"Significant" counts pairs in which the same system is again ahead with p < 0.05 on the new tasks.

- **Separated pairs held up almost without exception**: {sum(g["same_order"] for g in clear)} of {sum(g["pairs"] for g in clear)} over the three comparisons.
- **Pairs that were not separated mostly held up too**, in {pct(min(CLOSE["share"], lite["share"], other["share"]), 0)} to {pct(max(CLOSE["share"], lite["share"], other["share"]), 0)} of cases, clearly less often. On the larger set,
  {CLOSE["same_order_significant"]} of the {CLOSE["pairs"]} Verified pairs become significant in the same direction and {CLOSE["reversed_significant"]} in the opposite one. For those, "not
  separated" meant too few tasks, not too little difference.
- **Small leads can also be wrong.** On Lite against Verified, {other["reversed_significant"]} pairs are significantly reversed.

How far this goes:

- **Few systems.** The {CLOSE["pairs"]} close pairs share {RETEST["systems"]} systems and are not independent. The 95% interval from resampling systems is
  {pct(CLOSE["interval"][0], 0)} to {pct(CLOSE["interval"][1], 0)}, and for Lite against Test it includes 50%. The direction is likely, the percentage is not precise.
- **Not the same systems as the records.** Most are from 2023 and 2024, some with scores below 5%. The gaps are similar: {100 * CLOSE["median_gap"]:.1f} points
  (median) for these pairs, {record_gap:.1f} for unseparated public records. But a record holder is picked *because* its score was the highest so
  far, which favours luck, and pairs here are not picked that way. Records may hold up less often. Only {direct} of the {len(open_records)} unseparated public
  records on Verified could be retested directly (honeycomb over Amazon Q, 2024): it held up, significantly.
- **Different difficulty.** Verified was filtered by people for clear, solvable tasks; the rest of Test was not, and scores there are lower. A
  changed order can reflect that instead of chance.
- **Different runs.** Some systems have uploads that disagree on tasks both boards share, so they come from separate runs. "Same run only" below
  drops systems with less than 95% agreement.

{retest_sensitivity()}

The close pairs on SWE-bench Verified:

{close_pairs_table()}

## 6. Rank ranges and tiers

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

## 7. Independent recomputation

[crosscheck.py](../ranks/crosscheck.py) repeats the work without sharing code, without numpy and without a bootstrap, using
exact integer arithmetic. It found {len(CHECK["mismatches"]) or "no"} mismatches in:

- {CHECK["published_totals_checked"]} totals that ARC Prize and Multi-SWE-bench publish themselves;
- all {RECORDS} records by submission date, their p-values and verdicts, and all confirmed steps;
- the public history: {len(PUBLIC)} records, {CLEAR} separated, and its confirmed steps;
- all retest counts, with the matching of systems written a second time;
- the scores of all {systems} entries and the number of possible leaders under exact tests with Holm.

On the {len(booted)} boards that use the bootstrap, the exact method is a different test and rank ranges need not coincide. They are
identical for {same} of {compared} entries and overlap for all of them.

The cross-check earned its keep. In the first full run it disagreed with ARC Prize on two totals, and following that up led to a
wrong rule for unanswered inputs and an outdated data file (deviations 3 and 6).

## 8. Limits

- **Only sampling of items is measured**: would the order survive a fresh set of similar tasks? Contamination,
  cheating, cost and usefulness are outside this study.
- **Not separated is neither equal nor wrong.** Only {total("practically_equal")} of {RECORDS} records are shown to be practically equal, and in section 5
  most small leads pointed the right way.
- **A lenient test can still be wrong.** With {len(PUBLIC)} tests at 5%, a few separated records may be chance.
- **Leaders are selected.** The top of a list is partly luck, which favours the new leader and is not corrected here.
- **The public history has gaps.** Entries in the oldest commit of the SWE-bench repository (October 2024) keep their submission
  date. Withdrawn entries are invisible. The Terminal-Bench website also ranked entries without per-task data after February 2026, such as
  Codex CLI with GPT-5.5 at 82.0% in April, so some of its real leaders are missing here.
- **Entries are not independent.** Many share a model or scaffold. That affects how far the count generalises,
  not the paired tests.
- **One run per entry** on every board except Terminal-Bench, so run-to-run noise is part of each result.
- **{len(DATED)} dated boards, all about coding or terminal work.** They were chosen because they publish per-item results,
  which most boards do not.

## 9. Deviations from the protocol

{deviations()}

## 10. Reproduce

```
uv sync
uv run python ranks/reproduce.py
```

This downloads the pinned sources (several GB of traffic, mostly ARC and Terminal-Bench), rebuilds the matrices, runs the
analysis and the cross-check, and regenerates this page, its figures and the numbers in the README. It stops at any mismatch. A
[weekly workflow](../.github/workflows/update-ranks.yml) does the same with current data and opens a pull request.

## Appendix A. Every record in the public history

{appendix_records()}

## Appendix B. Top ten with rank ranges

{appendix_ranks()}
"""


def readme_parts() -> dict[str, str]:
    unclear = len(PUBLIC) - CLEAR
    alt = f"{len(PUBLIC)} new No. 1s on AI leaderboards: {CLEAR} proven better, {unclear} too close to call"
    first = f"""![{alt}](docs/img/records.svg)

**On five public AI leaderboards, a new best result was published {len(PUBLIC)} times. In {unclear} of those, the board's own tasks are too few to prove
it better than the old one. Unproven does not mean wrong: in a small check, close pairs of systems were compared again on
{RETEST["retest_items"]:,} other tasks, and the one ahead stayed ahead in {CLOSE["same_order"]} of {CLOSE["pairs"]}.**"""
    rows = [
        [
            b["title"],
            f"{b['items']:,}",
            len(b["public_history"]["events"]),
            f"**{b['public_history']['separated']}**",
            b["public_history"]["confirmed_steps"],
        ]
        for b in DATED
    ]
    head = ["Leaderboard", "Tasks", "New No. 1s", "Clearly better than the last", "Confirmed steps"]
    again = RESULTS["retests"]
    held = [
        [
            f"{t['small']}, on {t['main']['retest_items']:,} other tasks of {t['large']}",
            t["main"]["systems"],
        ]
        + [
            f"{t['main'][g]['same_order']} of {t['main'][g]['pairs']}"
            for g in ("separated", "not_separated")
        ]
        for t in again
    ]
    title = ["Same order on new tasks", "Systems", "Clear differences", "Close calls"]
    return {"ranks": first, "table": table(head, rows), "retest": table(title, held)}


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
