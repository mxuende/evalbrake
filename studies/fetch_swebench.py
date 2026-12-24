"""Download per-instance outcomes for every SWE-bench Verified leaderboard entry.

The upstream repository is pinned to a commit so the study is reproducible.
Only facts are kept: pass/fail per submission and instance and, for the
mini-SWE-agent entries (one scaffold, many models), dollars and API calls too.

The upstream repository states no licence, so the file is downloaded on demand and
never committed here.

    uv run python studies/fetch_swebench.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

REPO = "SWE-bench/experiments"
COMMIT = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/evaluation/verified"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
ROWS = "https://datasets-server.huggingface.co/rows"
RESULTS = "results/results.json"
DETAILS = "per_instance_details.json"
OUT = Path(__file__).parent / "data" / "swebench_verified.json"


async def instance_ids(client: httpx.AsyncClient) -> list[str]:
    ids: list[str] = []
    for offset in range(0, 500, 100):
        r = await client.get(
            ROWS,
            params={
                "dataset": "princeton-nlp/SWE-bench_Verified",
                "config": "default",
                "split": "test",
                "offset": offset,
                "length": 100,
            },
        )
        r.raise_for_status()
        ids += [row["row"]["instance_id"] for row in r.json()["rows"]]
    return sorted(ids)


async def main() -> None:
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        ids = await instance_ids(client)
        if len(set(ids)) != 500:
            raise SystemExit(f"expected 500 instances, got {len(set(ids))}")
        tree = await client.get(TREE)
        tree.raise_for_status()
        files: dict[str, str] = {}
        for item in tree.json()["tree"]:
            parts = item["path"].split("/", 3)
            if parts[:2] != ["evaluation", "verified"] or len(parts) < 4:
                continue
            if parts[3] == DETAILS or (parts[3] == RESULTS and parts[2] not in files):
                files[parts[2]] = parts[3]  # DETAILS wins: it carries cost as well

        limit = asyncio.Semaphore(16)

        async def one(name: str, file: str) -> tuple[str, str, dict]:
            async with limit:
                r = await client.get(f"{RAW}/{name}/{file}")
                r.raise_for_status()
                return name, file, r.json()

        results = await asyncio.gather(*(one(n, f) for n, f in sorted(files.items())))

    entries = []
    for name, file, body in results:
        entry: dict = {"name": name}
        if file == DETAILS:
            # An instance missing upstream never produced a patch: a failure at no cost.
            rows = [body.get(iid) or {} for iid in ids]
            bits = [int(bool(r.get("resolved"))) for r in rows]
            entry["cost"] = [round(r.get("cost") or 0.0, 5) for r in rows]
            entry["calls"] = [int(r.get("api_calls") or 0) for r in rows]
            entry["missing"] = sum(not r for r in rows)
        else:
            resolved = set(body["resolved"])
            bits = [int(iid in resolved) for iid in ids]
        entry |= {"resolved": sum(bits), "bits": "".join(map(str, bits))}
        entries.append(entry)
    entries.sort(key=lambda e: (-e["resolved"], e["name"]))
    OUT.parent.mkdir(exist_ok=True)
    payload = {
        "source": f"https://github.com/{REPO}",
        "commit": COMMIT,
        "instances": ids,
        "entries": entries,
    }
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"{len(entries)} submissions x {len(ids)} instances -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
