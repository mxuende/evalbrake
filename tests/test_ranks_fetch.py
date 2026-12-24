"""Behaviour tests for the rank-data readers in ranks/fetch.py."""

import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "ranks"))
import fetch


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_zip(path: Path, entries: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, rows in entries.items():
            archive.writestr(name, json.dumps(rows))


def test_swebench_details_results_exclusions_and_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [f"org__repo-{i}" for i in range(500)]

    def fake_instance_ids(dataset: str, size: int) -> list[str]:
        return [f"org__repo-{i}" for i in range(size)]

    monkeypatch.setattr(fetch, "instance_ids", fake_instance_ids)
    evaluation = tmp_path / "evaluation"
    (evaluation / "lite").mkdir(parents=True)
    (evaluation / "test").mkdir(parents=True)
    verified = evaluation / "verified"
    details = verified / "20250102_details"
    _write_json(
        details / "per_instance_details.json",
        {case_id: {"resolved": i < 2} for i, case_id in enumerate(ids)},
    )
    _write_json(details / "results" / "results.json", {"resolved": [ids[3]]})
    _write_json(
        verified / "20250103_short" / "per_instance_details.json",
        {ids[0]: {"resolved": True}},
    )
    _write_json(verified / "20250104_zero" / "results" / "results.json", {"resolved": []})
    (verified / "20250105_empty").mkdir(parents=True)

    boards = list(fetch.swebench(tmp_path))
    board = next(b for b in boards if b.name == "swebench-verified")
    expected_passes = [1.0 if i < 2 else 0.0 for i in range(500)]
    assert board == fetch.Board(
        "swebench-verified",
        "SWE-bench Verified",
        "swebench",
        ids,
        ["org__repo"] * 500,
        [fetch.System("20250102_details", expected_passes, [1] * 500, "2025-01-02")],
        {
            "20250103_short": "499 items missing upstream",
            "20250104_zero": "score of zero",
            "20250105_empty": "no per-item results",
        },
    )


def _trial(base: Path, system: str, job: str, run: str, payload: dict[str, Any]) -> None:
    _write_json(base / system / job / run / "result.json", payload)


def test_terminal_bench_rewards_versions_tasks_and_dates(tmp_path: Path) -> None:
    base = tmp_path / "submissions" / "terminal-bench" / "2.0"
    source = "terminal-bench/terminal-bench-2.0"
    _trial(
        base,
        "s1",
        "job1",
        "run1",
        {
            "task_name": "org/alpha",
            "source": source,
            "verifier_result": {"rewards": {"reward": 1.0}},
            "finished_at": "2025-03-01T10:00:00Z",
        },
    )
    _trial(
        base,
        "s1",
        "job2",
        "run1",
        {
            "task_name": "alpha",
            "source": source,
            "verifier_result": {"rewards": {"reward": 0.0}},
            "finished_at": "2025-03-02T09:00:00Z",
        },
    )
    _trial(
        base,
        "s1",
        "job1",
        "run2",
        {
            "task_name": "beta",
            "source": source,
            "verifier_result": None,
            "finished_at": "2025-03-01T11:00:00Z",
        },
    )
    _trial(
        base,
        "s1",
        "job2",
        "run2",
        {
            "task_name": "beta",
            "source": source,
            "verifier_result": {"rewards": {"reward": 0.5}},
            "finished_at": "2025-03-01T12:00:00Z",
        },
    )
    _trial(
        base,
        "s2",
        "job1",
        "run1",
        {
            "task_name": "alpha",
            "source": source,
            "verifier_result": {"rewards": {"reward": 1.0}},
            "finished_at": "2025-03-05T00:00:00Z",
        },
    )
    for name, suffix in (("other1", "2-1"), ("other2", "2.1")):
        _trial(
            base,
            name,
            "job1",
            "run1",
            {
                "task_name": "alpha",
                "source": f"terminal-bench/terminal-bench-{suffix}",
                "verifier_result": {"rewards": {"reward": 1.0}},
                "finished_at": "2025-03-05T00:00:00Z",
            },
        )

    board = next(fetch.terminal_bench(tmp_path))
    assert board == fetch.Board(
        "terminal-bench",
        "Terminal-Bench 2.0",
        "terminal-bench",
        ["alpha", "beta"],
        ["alpha", "beta"],
        [fetch.System("s1", [1.0, 0.5], [2, 2], "2025-03-02")],
        {
            "other1": "run on another version of the benchmark",
            "other2": "run on another version of the benchmark",
            "s2": "1 tasks without a trial",
        },
    )


def test_multi_swe_bench_requires_all_languages_and_union(tmp_path: Path) -> None:
    languages = ("c", "c++", "go", "java", "javascript", "rust", "typescript")
    expected: set[str] = set()
    for index, language in enumerate(languages):
        base = tmp_path / "evaluation" / language / "verified"
        resolved = [f"repo{index}-1"]
        extra = [f"repo{index}-2"]
        _write_json(
            base / "20250101_good" / "results" / "results.json",
            {"resolved": resolved, "failed_ids": extra},
        )
        expected.update(resolved + extra)
        if language != "typescript":
            partial = [f"part{index}-1"]
            _write_json(
                base / "20250102_partial" / "results" / "results.json",
                {"resolved": partial},
            )
            expected.update(partial)

    board = next(fetch.multi_swe_bench(tmp_path))
    items = sorted(expected)
    good_resolved = {f"repo{index}-1" for index in range(7)}
    assert board == fetch.Board(
        "multi-swe-bench",
        "Multi-SWE-bench",
        "multi-swe-bench",
        items,
        [item.rsplit("-", 1)[0] for item in items],
        [
            fetch.System(
                "20250101_good",
                [float(item in good_resolved) for item in items],
                [1] * len(items),
                "2025-01-01",
            )
        ],
        {"20250102_partial": "only 6 of 7 languages"},
    )


def test_arc_attempts_fraction_null_and_missing_task(tmp_path: Path) -> None:
    root = tmp_path / "arc"
    answers = tmp_path / "arc-answers" / "data" / "evaluation"
    _write_json(answers / "taskA.json", {"test": [{"output": 1}, {"output": 2}]})
    _write_json(answers / "taskB.json", {"test": [{"output": 3}]})
    run1 = root / "run1"
    _write_json(
        run1 / "taskA.json",
        [
            {
                "attempt_1": {"answer": 0, "correct": False},
                "attempt_2": {"answer": 1, "correct": True},
            },
            {"attempt_1": None, "attempt_2": {"answer": 0, "correct": False}},
        ],
    )
    _write_json(run1 / "taskB.json", [{"attempt_1": {"answer": 3, "correct": True}}])
    _write_json(root / "missing" / "taskA.json", [{"attempt_1": {"answer": 1}}])

    board = next(fetch.arc(1, 2)(root))
    assert board == fetch.Board(
        "arc-agi-1",
        "ARC-AGI-1 public eval",
        "arc-agi-1",
        ["taskA", "taskB"],
        ["taskA", "taskB"],
        [fetch.System("run1", [0.5, 1.0], [1, 1])],
        {"missing": "1 tasks missing upstream"},
    )


def test_mmlu_pro_zip_filters_coverage_and_scores(tmp_path: Path) -> None:
    rows = [
        {"question_id": 1, "answer": "A", "pred": "A", "category": "math"},
        {"question_id": 2, "answer": "B", "category": "math"},
        {"question_id": 3, "answer": "C", "pred": "C", "category": "history"},
    ]
    results = tmp_path / "eval_results"
    _write_zip(
        results / "model_outputs_good_5-shots.zip",
        {
            "rows.json": rows,
            "__MACOSX/rows.json": [
                {"question_id": 99, "answer": "X", "pred": "X", "category": "bogus"}
            ],
        },
    )
    _write_zip(results / "model_outputs_partial_5shots.zip", {"rows.json": rows[:2]})
    _write_zip(results / "model_outputs_zero_0shot.zip", {"rows.json": rows})

    board = next(fetch.mmlu_pro(tmp_path))
    assert board == fetch.Board(
        "mmlu-pro",
        "MMLU-Pro",
        "mmlu-pro",
        ["1", "2", "3"],
        ["math", "math", "history"],
        [fetch.System("good", [1.0, 0.0, 1.0], [1, 1, 1])],
        {"partial": "1 questions missing upstream", "zero_0shot": "not a 5-shot run"},
    )


def test_mmlu_pro_accepts_singular_5_shot_name(tmp_path: Path) -> None:
    _write_zip(
        tmp_path / "eval_results" / "model_outputs_solo_5-shot.zip",
        {"rows.json": [{"question_id": 1, "answer": "A", "pred": "A", "category": "math"}]},
    )
    board = next(fetch.mmlu_pro(tmp_path))
    assert [system.name for system in board.systems] == ["solo"]


def test_save_clusters_and_private_licence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "HERE", tmp_path)
    source = {"url": "https://example.test/repo", "commit": "abc123", "licence": "MIT"}
    own = fetch.Board(
        "own",
        "Own",
        "own",
        ["a", "b"],
        ["a", "b"],
        [fetch.System("s", [1.0, 0.5], [1, 2], "2025-01-01")],
        {"x": "why"},
    )
    fetch.save(own, source)
    body = json.loads((tmp_path / "data" / "own.json").read_text(encoding="utf-8"))
    assert body == {
        "title": "Own",
        "source": "https://example.test/repo",
        "commit": "abc123",
        "licence": "MIT",
        "excluded": {"x": "why"},
        "items": ["a", "b"],
        "clusters": None,
        "cluster_of": None,
        "systems": [
            {
                "name": "s",
                "date": "2025-01-01",
                "published": None,
                "passes": [1, 0.5],
                "tries": [1, 2],
            }
        ],
    }

    private_source = {"url": "https://example.test/private", "commit": "def", "licence": None}
    clustered = fetch.Board(
        "clustered",
        "Clustered",
        "clustered",
        ["a", "b", "c"],
        ["g1", "g1", "g2"],
        [fetch.System("s", [0.0, 1.0, 0.0], [1, 1, 1])],
    )
    fetch.save(clustered, private_source)
    private = tmp_path / "data" / "private" / "clustered.json"
    assert private.exists()
    body = json.loads(private.read_text(encoding="utf-8"))
    assert body["licence"] is None
    assert body["clusters"] == ["g1", "g2"]
    assert body["cluster_of"] == [0, 0, 1]
    assert body["systems"][0]["tries"] == 1
