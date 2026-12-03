"""Keep only valid runs from the main matrix, as complete blocks.

Usage: python valid_runs.py <results.jsonl> <valid.jsonl> <excluded.csv>

A run is void when the Docker sandbox was down: every fit crashed, so a sandboxed
configuration ended without a model. C1 (AutoGluon) does not use the sandbox. A cell
(instance, seed) is kept only when all 7 configurations have a valid run, so every
comparison stays paired. The latest row per (instance, config, seed) is used.
"""

import csv
import json
import sys
from collections import defaultdict

CONFIGS = {"C0", "C0g", "C1", "C2", "C3", "C4", "C5"}


def is_void(r: dict) -> bool:
    if r["config_id"] == "C1" or r.get("claimed_score") is not None:
        return False
    reason = r.get("end_reason") or ""
    return r["status"] != "completed" or "crashed" in reason or r["config_id"] in ("C0", "C0g")


def main(src: str, dst: str, excluded: str) -> None:
    latest = {}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        latest[(r["instance_id"], r["config_id"], r["seed"])] = r
    cells = defaultdict(list)
    for r in latest.values():
        cells[(r["instance_id"], r["seed"])].append(r)
    keep, drop = [], []
    for rows in cells.values():
        ok = {r["config_id"] for r in rows} == CONFIGS and not any(is_void(r) for r in rows)
        (keep if ok else drop).extend(rows)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in keep)
    with open(excluded, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "config_id", "seed", "void", "end_reason"])
        for r in sorted(drop, key=lambda r: (r["seed"], r["instance_id"], r["config_id"])):
            w.writerow([r["instance_id"], r["config_id"], r["seed"], is_void(r),
                        (r.get("end_reason") or "")[:120]])
    print(f"kept {len(keep)} runs in {len(keep) // 7} cells; excluded {len(drop)} runs "
          f"({sum(is_void(r) for r in drop)} void)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
