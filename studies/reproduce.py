"""Rebuild the evalbrake study with one command: download, replay, write up, verify.

uv run python studies/reproduce.py

The last step recomputes the key numbers with a separate implementation and another seed, and
exits with an error if they disagree.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    for step in ("fetch_swebench.py", "run_study.py", "write_up.py", "verify.py"):
        print(f"\n== {step}", flush=True)
        if subprocess.run([sys.executable, str(Path(__file__).parent / step)]).returncode:
            raise SystemExit(f"{step} failed")


if __name__ == "__main__":
    main()
