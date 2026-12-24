"""Behaviour tests for the scorer factories."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalbrake.models import Case
from evalbrake.scorers import build_scorer, contains, exact, json_field, numeric, python, regex


def test_exact_strips_and_ignores_case() -> None:
    case = Case("1", None, expected=" Hello ")
    assert exact()("hello\n", case) == 1.0
    assert exact(ignore_case=False)("hello", case) == 0.0
    assert exact()("world", case) == 0.0


def test_contains() -> None:
    case = Case("1", None, expected="Answer")
    assert contains()("the answer is 4", case) == 1.0
    assert contains(ignore_case=False)("the answer is 4", case) == 0.0
    assert contains()("nothing", case) == 0.0


def test_regex_uses_last_match_group_one() -> None:
    case = Case("1", None, expected="second")
    assert regex(r"Result: (\w+)")("Result: first\nResult: second", case) == 1.0
    assert regex(r"Result: (\w+)")("Result: SECOND", case) == 1.0
    assert regex(r"Result: (\w+)")("no result", case) == 0.0


def test_regex_requires_a_group() -> None:
    with pytest.raises(ValueError):
        regex(r"Result: \w+")


def test_numeric_handles_formats_and_last_number() -> None:
    assert numeric()("Total: $1,234", Case("1", None, expected=1234)) == 1.0
    assert numeric()("price $5.50", Case("1", None, expected=5.5)) == 1.0
    assert numeric()("-3 then -2.5", Case("1", None, expected=-2.5)) == 1.0
    assert numeric()("12.", Case("1", None, expected=12.0)) == 1.0
    assert numeric(tolerance=0.01)("3.141", Case("1", None, expected=3.14)) == 1.0
    assert numeric()("no digits here", Case("1", None, expected=1)) == 0.0


def test_json_field_plain_and_fenced() -> None:
    case = Case("1", None, expected=42)
    assert json_field("answer")('{"answer": 42}', case) == 1.0
    assert json_field("answer")('```json\n{"answer": 42}\n```', case) == 1.0
    assert json_field("answer")('{"answer": 41}', case) == 0.0
    assert json_field("answer")("not json", case) == 0.0
    assert json_field("answer")('{"other": 42}', case) == 0.0


def test_python_scorer_bool_float_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = tmp_path / "my_scorers.py"
    module.write_text(
        "def yes(output, case):\n"
        "    return output == case.expected\n"
        "def fraction(output, case):\n"
        "    return 0.5\n"
        "def bad(output, case):\n"
        "    return float('nan')\n"
        "def high(output, case):\n"
        "    return 1.5\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    case = Case("1", None, expected="ok")
    assert python("my_scorers:yes")("ok", case) == 1.0
    assert python("my_scorers:yes")("no", case) == 0.0
    assert python("my_scorers:fraction")("x", case) == 0.5
    with pytest.raises(ValueError):
        python("my_scorers:bad")("x", case)
    with pytest.raises(ValueError):
        python("my_scorers:high")("x", case)


def test_build_scorer_and_unknown_keys() -> None:
    scorer = build_scorer({"scorer": "numeric", "margin": 0.02, "tolerance": 0.1})
    assert scorer("1.05", Case("1", None, expected=1.0)) == 1.0
    with pytest.raises(ValueError, match="unknown key"):
        build_scorer({"scorer": "numeric", "bogus": 1})
    with pytest.raises(ValueError, match="unknown scorer"):
        build_scorer({"scorer": "nope"})


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("scores were 7-8", 8),  # a hyphen, not a minus sign
        ("items 1,2,3", 3),  # a list, not one hundred and twenty-three
        ("total 1,234,567.5", 1234567.5),
        ("about 2e3", 2000),
        ("x = -4", -4),
    ],
)
def test_numeric_reads_the_number_a_person_would(output: str, expected: float) -> None:
    assert numeric()(output, Case("1", None, expected)) == 1.0
