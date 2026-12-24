"""Rebuild every number, figure and page of the leaderboard study with one command.

    uv run python ranks/reproduce.py                 # the pinned data
    uv run python ranks/reproduce.py --skip-fetch    # reuse the matrices in ranks/data
    uv run python ranks/reproduce.py --update        # move to today's upstream data

Stops at the first step that fails, including any mismatch found by the cross-check.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    steps = [["analyze.py"], ["crosscheck.py"], ["write_up.py"]]
    if args.skip_fetch and not any((HERE / "data" / "private").glob("*.json")):
        raise SystemExit("SWE-bench results are not redistributed; run once without --skip-fetch")
    if not args.skip_fetch:
        steps.insert(0, ["fetch.py", *(["--update"] if args.update else [])])
    for step in steps:
        print(f"\n== {' '.join(step)}", flush=True)
        done = subprocess.run([sys.executable, str(HERE / step[0]), *step[1:]])
        if done.returncode:
            raise SystemExit(f"{step[0]} failed")


if __name__ == "__main__":
    main()
