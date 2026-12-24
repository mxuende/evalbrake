"""Rebuild every number, figure and page of the rerun study with one command.

    uv run python reruns/reproduce.py            # from reruns/data/runs.json
    uv run python reruns/reproduce.py --fetch    # first rebuild runs.json from the raw trials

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
    parser.add_argument("--fetch", action="store_true")
    steps = ["study.py", "crosscheck.py", "write_up.py"]
    if parser.parse_args().fetch:
        steps.insert(0, "extract.py")
    for step in steps:
        print(f"\n== {step}", flush=True)
        if subprocess.run([sys.executable, str(HERE / step)]).returncode:
            raise SystemExit(f"{step} failed")


if __name__ == "__main__":
    main()
