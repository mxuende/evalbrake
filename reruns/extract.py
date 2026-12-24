"""Reduce the pinned Terminal-Bench 2.0 leaderboard to one line of outcomes per system and task.

    uv run python reruns/extract.py

Uses the download of the leaderboard study (ranks/fetch.py) and writes reruns/data/runs.json:
for every system and task the first five runs by start time as "1" (solved), "0" (not solved)
or "-" (no grade, which the leaderboard counts as not solved), and the upload each came from.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ranks"))
import fetch  # noqa: E402

RUNS = 5


def main() -> None:
    source = json.loads(fetch.SOURCES.read_text(encoding="utf-8"))["terminal-bench"]
    board = fetch.read(HERE.parent / "ranks" / "data" / "terminal-bench.json")
    base = fetch.checkout("terminal-bench", source) / "submissions" / "terminal-bench" / "2.0"
    names, tasks = [s["name"] for s in board["systems"]], board["items"]
    systems: list[dict[str, Any]] = []
    excluded: dict[str, str] = {}
    for name in names:
        found: dict[str, list[tuple[datetime, str, str]]] = defaultdict(list)
        for path in (base / name).glob("*/*/result.json"):
            trial = fetch.read(path)
            rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
            reward = rewards.get("reward")
            mark = "-" if reward is None else str(int(reward))
            began = datetime.fromisoformat(trial["started_at"].replace("Z", "+00:00"))
            job = path.parts[len(base.parts) + 1]
            found[trial["task_name"].split("/")[-1]].append((began.replace(tzinfo=None), job, mark))
        fewest = min(len(found[t]) for t in tasks)
        if fewest < RUNS:
            excluded[name] = f"a task with only {fewest} run(s)"
            continue
        kept = [sorted(found[t])[:RUNS] for t in tasks]
        jobs = sorted({job for runs in kept for _, job, _ in runs})
        starts = sorted(began for runs in kept for began, _, _ in runs)
        systems.append(
            {
                "name": name,
                "first": starts[0].isoformat()[:10],
                "last": starts[-1].isoformat()[:10],
                "uploads": len(jobs),
                "runs": ["".join(mark for *_, mark in runs) for runs in kept],
                "upload_of": [[jobs.index(job) for _, job, _ in runs] for runs in kept],
            }
        )
    head = {
        "title": board["title"],
        "source": board["source"],
        "commit": source["commit"],
        "licence": board["licence"],
        "excluded": excluded,
        "tasks": tasks,
    }
    body = json.dumps({**head, "systems": []}, indent=1, ensure_ascii=False)
    rows = ",\n".join("  " + json.dumps(s, separators=(",", ":")) for s in systems)
    out = HERE / "data" / "runs.json"
    out.write_text(
        body.replace('"systems": []', f'"systems": [\n{rows}\n ]') + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(systems)} systems x {len(tasks)} tasks x {RUNS} runs; excluded: {excluded}")


if __name__ == "__main__":
    main()
