"""Behaviour tests for publication dates, shared systems and retests."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "ranks"))
import analyze
import fetch


def _git(repo: Path, *args: str, date: str | None = None) -> str:
    env = dict(os.environ)
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            *args,
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str], date: str) -> None:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "commit", date=date)


def _board(
    key: str,
    names: list[str],
    scores: list[list[float]],
    *,
    dates: list[str | None] | None = None,
    published: list[str | None] | None = None,
    items: list[str] | None = None,
) -> analyze.Board:
    score = np.array(scores, dtype=float)
    return analyze.Board(
        key,
        "Toy",
        "MIT",
        "0",
        names,
        dates if dates is not None else [None] * len(names),
        score,
        np.ones_like(score),
        None,
        [],
        {},
        items if items is not None else [f"i{k}" for k in range(score.shape[1])],
        published if published is not None else [None] * len(names),
    )


def test_publication_days_uses_commit_days_and_skips_oldest(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _commit(repo, {"evaluation/verified/old/a.json": "x"}, "2025-01-01T12:00:00+00:00")
    _commit(repo, {"evaluation/verified/new/a.json": "x"}, "2025-01-02T12:00:00+00:00")
    _commit(
        repo,
        {
            "evaluation/verified/new/b.json": "x",
            "evaluation/lite/new/a.json": "x",
        },
        "2025-01-03T12:00:00+00:00",
    )

    assert fetch.publication_days(repo, "HEAD", 3) == {
        "evaluation/verified/new": "2025-01-02",
        "evaluation/lite/new": "2025-01-03",
    }


def test_add_publication_days_swebench_uses_only_its_split() -> None:
    days = {
        "evaluation/verified/20250101_alpha": "2025-01-01",
        "evaluation/lite/20250101_alpha": "2025-06-01",
        "evaluation/lite/20250202_beta": "2025-02-02",
    }
    systems = [
        fetch.System("20250101_alpha", [1.0], [1]),
        fetch.System("20250202_beta", [1.0], [1]),
        fetch.System("20250303_gamma", [1.0], [1]),
    ]
    verified = fetch.Board("swebench-verified", "Verified", "swebench", [], [], list(systems))
    fetch.add_publication_days(verified, days)
    assert [s.published for s in verified.systems] == ["2025-01-01", None, None]
    lite = fetch.Board("swebench-lite", "Lite", "swebench", [], [], list(systems))
    fetch.add_publication_days(lite, days)
    assert [s.published for s in lite.systems] == ["2025-06-01", "2025-02-02", None]


def test_add_publication_days_multi_swe_bench_takes_latest_language() -> None:
    days = {
        "c/verified/20250101_delta": "2025-01-01",
        "go/verified/20250101_delta": "2025-03-01",
        "rust/verified/20250101_delta": "2025-02-01",
    }
    board = fetch.Board(
        "multi-swe-bench",
        "Multi-SWE-bench",
        "multi-swe-bench",
        [],
        [],
        [
            fetch.System("20250101_delta", [1.0], [1]),
            fetch.System("20250102_unknown", [1.0], [1]),
        ],
    )
    fetch.add_publication_days(board, days)
    assert [s.published for s in board.systems] == ["2025-03-01", None]


def test_displayed_leaders_records_new_leaders_once(tmp_path: Path) -> None:
    repo = tmp_path / "site"
    repo.mkdir()
    _git(repo, "init", "-q")

    def page(rows: list[dict[str, object]]) -> str:
        return json.dumps({"verified": rows})

    _commit(
        repo,
        {
            "template/data.json": page(
                [
                    {"folder": "20250101_a", "resolved": 80},
                    {"folder": "20250101_huge", "resolved": 271},
                ]
            )
        },
        "2025-01-01T12:00:00+00:00",
    )
    _commit(
        repo,
        {
            "template/data.json": page(
                [
                    {"folder": "20250202_b", "resolved": 90},
                    {"folder": "20250101_a", "resolved": 80},
                ]
            )
        },
        "2025-02-02T12:00:00+00:00",
    )
    _commit(
        repo,
        {
            "template/data.json": page(
                [
                    {"folder": "20250303_c", "resolved": 85},
                    {"folder": "20250202_b", "resolved": 90},
                ]
            )
        },
        "2025-03-03T12:00:00+00:00",
    )

    assert fetch.displayed_leaders(repo, "HEAD") == {
        "verified": [
            {"day": "2025-01-01", "entry": "20250101_a"},
            {"day": "2025-02-02", "entry": "20250202_b"},
        ],
        "lite": [],
        "test": [],
    }


def test_public_history_filters_dates_uses_publication_order_and_fallback() -> None:
    names = ["early1", "early2", "launch", "better", "early_submit", "fallback"]
    dates = [
        "2023-01-01",
        "2023-06-01",
        "2024-08-13",
        "2024-09-15",
        "2024-09-01",
        "2024-11-01",
    ]
    published = [None, None, None, "2024-09-20", "2024-10-01", None]
    wins = [10, 12, 14, 16, 15, 18]
    scores = [[1.0] * k + [0.0] * (20 - k) for k in wins]
    board = _board("swebench-verified", names, scores, dates=dates, published=published)

    result = analyze.public_history(board)
    assert result["since"] == "2024-08-13"
    assert [(row["new"], row["old"], row["date"]) for row in result["events"]] == [
        ("launch", "early2", "2024-08-13"),
        ("better", "launch", "2024-09-20"),
        ("fallback", "better", "2024-11-01"),
    ]


def test_shared_systems_matching_and_uniqueness() -> None:
    small = _board("s", ["20250101_alpha"], [[1.0]])
    large = _board("l", ["20250201_alpha"], [[1.0]])
    assert analyze.shared_systems(small, large) == [(0, 0)]
    assert analyze.shared_systems(small, large, full_name=True) == []

    large = _board("l", ["20250201_alpha", "20250101_alpha"], [[1.0], [1.0]])
    assert analyze.shared_systems(small, large, full_name=True) == [(0, 1)]

    small = _board("s", ["20250110_alpha"], [[1.0]])
    large = _board("l", ["20241201_alpha", "20250112_alpha"], [[1.0], [1.0]])
    assert analyze.shared_systems(small, large) == [(0, 1)]

    small = _board("s", ["20250101_alpha", "20250110_alpha"], [[1.0], [1.0]])
    large = _board("l", ["20250102_alpha"], [[1.0]])
    assert analyze.shared_systems(small, large) == [(0, 0)]


def _retest_boards() -> tuple[analyze.Board, analyze.Board]:
    small_items = [f"s{i}" for i in range(20)]
    fresh_items = [f"f{i}" for i in range(10)]
    names = ["20250101_a", "20250101_b", "20250101_c", "20250101_c2"]
    a = [1.0] * 8 + [0.0] * 12
    b = [0.0] * 8 + [1.0] + [0.0] * 11
    c = [0.0] * 20
    small = _board("swebench-verified", names, [a, b, c, c], items=small_items)
    a_large = a + [1.0] * 10
    b_large = b + [0.0] * 10
    c_large = c + [1.0] * 8 + [0.0] * 2
    large = _board(
        "swebench-test",
        names,
        [a_large, b_large, c_large, c_large],
        items=small_items + fresh_items,
    )
    return small, large


def test_retest_pairs_order_flip_and_equal_scores_skipped() -> None:
    small, large = _retest_boards()
    result = analyze.retest(small, large)

    assert result["systems"] == 4
    assert result["retest_items"] == 10
    assert result["agreement"] == {name: 1.0 for name in small.names}
    assert result["separated"]["pairs"] == 3
    assert result["separated"]["same_order"] == 3
    assert result["separated"]["same_order_significant"] == 1
    assert result["separated"]["reversed_significant"] == 0
    assert result["reversed_pairs"] == []
    assert result["not_separated"]["pairs"] == 2
    assert result["not_separated"]["same_order"] == 0
    assert result["not_separated"]["tied"] == 0
    assert result["not_separated"]["reversed_significant"] == 2
    assert result["separated"]["pairs"] + result["not_separated"]["pairs"] == 5
    assert len(result["close_pairs"]) == 2
    assert {row["higher"] for row in result["close_pairs"]} == {"20250101_b"}
    assert {row["lower"] for row in result["close_pairs"]} == {
        "20250101_c",
        "20250101_c2",
    }
    assert all(row["retest_gap"] < 0 for row in result["close_pairs"])
    assert all(row["p"] >= analyze.ALPHA for row in result["close_pairs"])


def test_retest_same_run_drops_disagreeing_upload() -> None:
    small, large = _retest_boards()
    bad = large.score.copy()
    bad[3, 0] = 1.0
    bad[3, 1] = 1.0
    disagreeing = replace(large, score=bad)

    result = analyze.retest(small, disagreeing, same_run=True)
    assert result["systems"] == 3
    assert "20250101_c2" not in result["agreement"]
    assert result["separated"]["pairs"] == 2
    assert result["not_separated"]["pairs"] == 1
