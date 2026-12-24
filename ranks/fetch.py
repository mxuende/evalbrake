"""Download the pinned per-item results and reduce each board to one matrix.

    uv run python ranks/fetch.py             # the pinned commits in sources.json
    uv run python ranks/fetch.py --update    # move the pins to today's upstream first

Each matrix is written to ranks/data/<board>.json with, per system, the number of passes and
tries for every item. Boards whose source states no licence go to ranks/data/private/,
which git ignores.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
SOURCES = HERE / "sources.json"
ROWS = "https://datasets-server.huggingface.co/rows"


@dataclass
class System:
    name: str
    passes: list[float]
    tries: list[int]
    date: str | None = None
    published: str | None = None  #: day it appeared in the public repository, if known


@dataclass
class Board:
    name: str
    title: str
    source: str
    items: list[str]
    clusters: list[str]
    systems: list[System]
    excluded: dict[str, str] = field(default_factory=dict)


def git(*args: str, cwd: Path | None = None) -> str:
    command = ["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false", *args]
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{done.stderr}")
    return done.stdout.strip()


def checkout(name: str, source: dict[str, Any]) -> Path:
    """Fetch only the needed files of one commit, without history or large files."""
    where, commit = CACHE / name, source["commit"]
    if (where / ".done").exists() and (where / ".done").read_text() == commit:
        return where
    if not (where / ".git").exists():
        where.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=where)
        git("remote", "add", "origin", source["url"], cwd=where)
        for key in ("filter.lfs.smudge", "filter.lfs.process"):
            git("config", key, "", cwd=where)
        git("config", "filter.lfs.required", "false", cwd=where)
        git("sparse-checkout", "set", "--no-cone", *source["paths"], cwd=where)
    print(f"fetching {name} at {commit[:12]}")
    # Filtering saves gigabytes on most sources, but not where nearly every file is wanted.
    lazy = [] if source.get("whole") else ["--filter=blob:none"]
    for attempt in range(3):
        try:
            git("fetch", "-q", "--depth=1", *lazy, "origin", commit, cwd=where)
            git("checkout", "-q", "--force", commit, cwd=where)
            break
        except SystemExit:  # servers drop long transfers; what arrived is kept
            if attempt == 2:
                raise
    (where / ".done").write_text(commit)
    return where


def history(name: str, source: dict[str, Any]) -> Path:
    """The commit history of a source, without any file contents."""
    where, commit = CACHE / "history" / name, source["commit"]
    if not where.exists():
        where.mkdir(parents=True)
        git("init", "-q", "--bare", cwd=where)
        git("remote", "add", "origin", source["url"], cwd=where)
        git("config", "remote.origin.promisor", "true", cwd=where)
        git("config", "remote.origin.partialclonefilter", "blob:none", cwd=where)
    git("fetch", "-q", "--filter=blob:none", "origin", commit, cwd=where)
    return where


def publication_days(repo: Path, commit: str, depth: int) -> dict[str, str]:
    """When each folder ``depth`` levels down was first committed.

    Folders in the oldest commit are left out: they may have been public for longer.
    """
    log = git(
        *("log", "--reverse", "--no-renames", "--root", "--diff-filter=A", "--name-only"),
        *("--format=@%cI", commit),
        cwd=repo,
    )
    days: dict[str, str] = {}
    day, commits = "", 0
    for line in log.splitlines():
        if line.startswith("@"):
            day, commits = line[1:11], commits + 1
        elif line.count("/") >= depth:
            days.setdefault("/".join(line.split("/")[:depth]), day if commits > 1 else "")
    return {folder: day for folder, day in days.items() if day}


def add_publication_days(board: Board, days: dict[str, str]) -> None:
    split = board.name.removeprefix("swebench-") if board.source == "swebench" else ""
    for system in board.systems:
        found = [d for f, d in days.items() if f.endswith("/" + system.name) and split in f]
        # Multi-SWE-bench has one folder per language; the entry is complete with the last one.
        system.published = max(found, default=None)


def displayed_leaders(repo: Path, commit: str) -> dict[str, list[dict[str, str]]]:
    """Who swebench.com showed at the top, from the history of the website's own data file."""
    leaders: dict[str, list[dict[str, str]]] = {"verified": [], "lite": [], "test": []}
    for path in ("template/data.json", "data/leaderboards.json"):
        for line in git(
            "log", "--reverse", "--format=%H %cI", commit, "--", path, cwd=repo
        ).splitlines():
            version, day = line.split()
            try:
                body = json.loads(git("show", f"{version}:{path}", cwd=repo))
            except (SystemExit, json.JSONDecodeError):
                continue  # the commit that deleted the file, or a broken one
            boards = body.get("leaderboards", body) if isinstance(body, dict) else body
            if isinstance(boards, dict):
                boards = [{"name": k, "results": v} for k, v in boards.items()]
            for board in boards:
                shown = leaders.get(str(board.get("name")).lower())
                rows = [r for r in board.get("results") or [] if r.get("folder")]
                rows = [r for r in rows if 0 < float(r.get("resolved") or 0) <= 100]
                if shown is None or not rows:
                    continue
                top = max(rows, key=lambda r: float(r["resolved"]))
                if not shown or shown[-1]["entry"] != top["folder"]:
                    shown.append({"day": day[:10], "entry": top["folder"]})
    return leaders


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def repository(item: str) -> str:
    return item.rsplit("-", 1)[0]


def iso(prefix: str) -> str:
    return f"{prefix[:4]}-{prefix[4:6]}-{prefix[6:8]}"


def keep(board: Board, system: System) -> None:
    if sum(system.passes) == 0:
        board.excluded[system.name] = "score of zero"
    else:
        board.systems.append(system)


# --- one reader per source ------------------------------------------------------------------


def swebench(root: Path) -> Iterator[Board]:
    for split, title, dataset, size in (
        ("verified", "SWE-bench Verified", "princeton-nlp/SWE-bench_Verified", 500),
        ("lite", "SWE-bench Lite", "princeton-nlp/SWE-bench_Lite", 300),
        ("test", "SWE-bench Test", "princeton-nlp/SWE-bench", 2294),
    ):
        items = instance_ids(dataset, size)
        board = Board(
            f"swebench-{split}", title, "swebench", items, [repository(i) for i in items], []
        )
        for folder in sorted((root / "evaluation" / split).iterdir()):
            details = folder / "per_instance_details.json"
            results = folder / "results" / "results.json"
            if details.exists():
                rows = read(details)
                if len(rows) < size:
                    board.excluded[folder.name] = f"{size - len(rows)} items missing upstream"
                    continue
                resolved = {i for i, row in rows.items() if row.get("resolved")}
            elif results.exists():
                resolved = set(read(results)["resolved"])
            else:
                board.excluded[folder.name] = "no per-item results"
                continue
            passes = [float(i in resolved) for i in items]
            keep(board, System(folder.name, passes, [1] * size, iso(folder.name)))
        yield board


def instance_ids(dataset: str, size: int) -> list[str]:
    cached = CACHE / f"{dataset.replace('/', '__')}.json"
    if cached.exists():
        return list(read(cached))
    ids: list[str] = []
    with httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=5)) as client:
        for offset in range(0, size, 100):
            query = {"dataset": dataset, "config": "default", "split": "test"}
            r = client.get(ROWS, params={**query, "offset": offset, "length": 100})
            r.raise_for_status()
            ids += [row["row"]["instance_id"] for row in r.json()["rows"]]
    if len(set(ids)) != size:
        raise SystemExit(f"{dataset}: expected {size} items, got {len(set(ids))}")
    cached.write_text(json.dumps(sorted(ids)), encoding="utf-8")
    return sorted(ids)


def terminal_bench(root: Path) -> Iterator[Board]:
    runs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    last: dict[str, str] = defaultdict(str)
    other_version: set[str] = set()
    base = root / "submissions" / "terminal-bench" / "2.0"
    for path in base.glob("*/*/*/result.json"):
        trial, system = read(path), path.parts[len(base.parts)]
        # Submitters label the dataset in many ways; only version 2.1 is a different task set.
        if re.search(r"2[.-]1$", str(trial.get("source") or "")):
            other_version.add(system)
            continue
        rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
        runs[system][trial["task_name"].split("/")[-1]].append(float(rewards.get("reward") or 0.0))
        last[system] = max(last[system], str(trial.get("finished_at") or ""))
    # A task name seen in a few submissions only is a local addition, not part of the board.
    tasks = sorted(t for t in {t for tried in runs.values() for t in tried} if in_half(t, runs))
    board = Board("terminal-bench", "Terminal-Bench 2.0", "terminal-bench", tasks, tasks, [])
    for name in sorted(other_version - set(runs)):
        board.excluded[name] = "run on another version of the benchmark"
    for name, tried in sorted(runs.items()):
        missing = sum(t not in tried for t in tasks)
        if missing:
            board.excluded[name] = f"{missing} tasks without a trial"
            continue
        passes, tries = [sum(tried[t]) for t in tasks], [len(tried[t]) for t in tasks]
        keep(board, System(name, passes, tries, last[name][:10]))
    yield board


def multi_swe_bench(root: Path) -> Iterator[Board]:
    solved: dict[str, dict[str, set[str]]] = defaultdict(dict)
    known: dict[str, set[str]] = defaultdict(set)
    languages = ("c", "c++", "go", "java", "javascript", "rust", "typescript")
    for language in languages:
        for folder in (root / "evaluation" / language / "verified").iterdir():
            results = folder / "results" / "results.json"
            if results.exists():
                body = read(results)
                solved[folder.name][language] = set(body["resolved"])
                for key, value in body.items():
                    if isinstance(value, list) and (key.endswith("_ids") or key == "resolved"):
                        known[language].update(value)
    items = sorted(i for ids in known.values() for i in ids)
    board = Board(
        "multi-swe-bench",
        "Multi-SWE-bench",
        "multi-swe-bench",
        items,
        [repository(i) for i in items],
        [],
    )
    for name, by_language in sorted(solved.items()):
        if len(by_language) < len(languages):
            board.excluded[name] = f"only {len(by_language)} of {len(languages)} languages"
            continue
        resolved = set().union(*by_language.values())
        passes = [float(i in resolved) for i in items]
        keep(board, System(name, passes, [1] * len(items), iso(name)))
    yield board


def arc(version: int, size: int) -> Callable[[Path], Iterator[Board]]:
    def reader(root: Path) -> Iterator[Board]:
        # Upstream leaves "correct" empty for many systems, so every answer is graded here.
        solutions = {
            path.stem: [test["output"] for test in read(path)["test"]]
            for path in (root.parent / f"{root.name}-answers" / "data" / "evaluation").glob(
                "*.json"
            )
        }
        items = sorted(solutions)
        if len(items) != size:
            raise SystemExit(f"ARC-AGI-{version}: expected {size} tasks, found {len(items)}")
        title = f"ARC-AGI-{version} public eval"
        board = Board(f"arc-agi-{version}", title, f"arc-agi-{version}", items, items, [])
        agree = differ = 0
        for folder in sorted(f for f in root.iterdir() if f.is_dir() and f.name != ".git"):
            tasks = {path.stem: path for path in folder.glob("*.json")}
            missing = [task for task in items if task not in tasks]
            if missing:
                board.excluded[folder.name] = f"{len(missing)} tasks missing upstream"
                continue
            passes, outdated = [], 0
            for task in items:
                solved: dict[int, bool] = {}
                for position, attempts in enumerate(read(tasks[task])):
                    for attempt in attempts.values():
                        pair = ((attempt or {}).get("metadata") or {}).get("pair_index")
                        pair = position if pair is None else pair
                        solved.setdefault(pair, False)
                        if attempt is None:
                            continue
                        if pair >= len(solutions[task]):
                            outdated += 1
                            continue
                        right = attempt.get("answer") == solutions[task][pair]
                        solved[pair] |= right
                        if isinstance(attempt.get("correct"), bool):
                            agree += attempt["correct"] == right
                            differ += attempt["correct"] != right
                passes.append(sum(solved.values()) / len(solutions[task]))
            if outdated:
                board.excluded[folder.name] = "answered an older revision of the tasks"
                continue
            keep(board, System(folder.name, passes, [1] * size))
        print(f"{title}: our grading matches upstream on {agree} of {agree + differ} answers")
        yield board

    return reader


def in_half(item: str, runs: dict[str, Any]) -> bool:
    return 2 * sum(item in run for run in runs.values()) >= len(runs)


def mmlu_pro(root: Path) -> Iterator[Board]:
    answers: dict[str, dict[str, bool]] = {}
    subject: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for path in sorted((root / "eval_results").iterdir()):
        name = re.sub(r"^model_outputs_|\.zip$|\.json$", "", path.name).removesuffix(".json")
        if not re.search(r"_5-?shots?", name):
            skipped[name] = "not a 5-shot run"
            continue
        with zipfile.ZipFile(path) as archive:
            inside = [n for n in archive.namelist() if n.endswith(".json") and "__MACOSX" not in n]
            parts = [json.loads(archive.read(n)) for n in inside]
        # A few files also hold summaries: a separate object, or strings in the list.
        listed = [row for part in parts if isinstance(part, list) for row in part]
        rows = [row for row in listed if isinstance(row, dict) and "question_id" in row]
        name = re.sub(r"_5-?shots?.*", "", name)
        answers[name] = {str(r["question_id"]): r.get("pred") == r["answer"] for r in rows}
        subject |= {str(r["question_id"]): r["category"] for r in rows}
    # One file predates the removal of some questions; the current set is what the files share.
    items = sorted((q for q in subject if in_half(q, answers)), key=int)
    clusters = [subject[i] for i in items]
    board = Board("mmlu-pro", "MMLU-Pro", "mmlu-pro", items, clusters, [], skipped)
    for name, given in sorted(answers.items()):
        missing = sum(i not in given for i in items)
        if missing > 0.01 * len(items):
            board.excluded[name] = f"{missing} questions missing upstream"
            continue
        keep(board, System(name, [float(given.get(i, False)) for i in items], [1] * len(items)))
    yield board


READERS: dict[str, Callable[[Path], Iterator[Board]]] = {
    "swebench": swebench,
    "terminal-bench": terminal_bench,
    "multi-swe-bench": multi_swe_bench,
    "arc-agi-1": arc(1, 400),
    "arc-agi-2": arc(2, 120),
    "mmlu-pro": mmlu_pro,
}


def number(x: float) -> float | int:
    return int(x) if x == int(x) else round(x, 6)


def save(board: Board, source: dict[str, Any]) -> None:
    folder = HERE / "data" / ("" if source["licence"] else "private")
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(set(board.clusters))
    own = names == sorted(board.items)  # every item is its own cluster
    body = {
        "title": board.title,
        "source": source["url"],
        "commit": source["commit"],
        "licence": source["licence"],
        "excluded": dict(sorted(board.excluded.items())),
        "items": board.items,
        "clusters": None if own else names,
        "cluster_of": None if own else [names.index(c) for c in board.clusters],
        "systems": [
            {
                "name": s.name,
                "date": s.date,
                "published": s.published,
                "passes": [number(p) for p in s.passes],
                "tries": s.tries[0] if len(set(s.tries)) == 1 else s.tries,
            }
            for s in board.systems
        ],
    }
    path = folder / f"{board.name}.json"
    text = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(
        f"{board.title}: {len(board.systems)} systems x {len(board.items)} items, "
        f"{len(board.excluded)} excluded"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="move pins to the latest commits")
    parser.add_argument("--fresh", action="store_true", help="download again from scratch")
    args = parser.parse_args()
    if args.fresh:
        shutil.rmtree(CACHE, ignore_errors=True)
    CACHE.mkdir(exist_ok=True)
    sources = read(SOURCES)
    if args.update:
        for source in [
            *sources.values(),
            *(s[part] for s in sources.values() for part in ("answers", "site") if part in s),
        ]:
            source["commit"] = git("ls-remote", source["url"], "HEAD").split()[0]
        text = json.dumps(sources, indent=2, ensure_ascii=False)
        SOURCES.write_text(text + "\n", encoding="utf-8", newline="\n")
    for name, source in sources.items():
        if "answers" in source:
            checkout(f"{name}-answers", source["answers"])
        days = {}
        if "entry_depth" in source:
            repo = history(name, source)
            days = publication_days(repo, source["commit"], source["entry_depth"])
        for board in READERS[name](checkout(name, source)):
            add_publication_days(board, days)
            save(board, source)
        if "site" in source:
            site = history(f"{name}-site", source["site"])
            shown = displayed_leaders(site, source["site"]["commit"])
            text = json.dumps(shown, indent=1) + "\n"
            (HERE / "displayed_leaders.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
