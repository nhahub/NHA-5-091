"""Read-only demo dashboard over run ledgers (FR-14).

Run:  uvicorn apps.dashboard.app:app --port 8000   (AMLAB_RUNS_DIR selects the runs folder)

It only reads ledgers and scorecards. It cannot start runs or change any file, so it cannot
affect the fixed evaluation version.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from amlab.ledger import LedgerError, read_ledger, verify_chain

STATIC = Path(__file__).with_name("static")
MAX_TEXT = 4000


def runs_root() -> Path:
    return Path(os.environ.get("AMLAB_RUNS_DIR", "runs")).resolve()


def _key(rel: Path) -> str:
    return base64.urlsafe_b64encode(rel.as_posix().encode()).decode().rstrip("=")


def _resolve(key: str) -> Path:
    try:
        rel = base64.urlsafe_b64decode(key + "=" * (-len(key) % 4)).decode()
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(404, "unknown run") from exc
    root = runs_root()
    path = (root / rel).resolve()
    if root not in path.parents or not (path / "ledger.jsonl").is_file():
        raise HTTPException(404, "unknown run")
    return path


def _trim(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + f"... [{len(value) - MAX_TEXT} more characters]"
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_trim(v) for v in value]
    return value


app = FastAPI(title="amlab dashboard (read-only)")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    root = runs_root()
    if not root.exists():
        return []
    out = []
    for ledger in sorted(root.rglob("ledger.jsonl")):
        if len(ledger.relative_to(root).parts) > 6:
            continue
        run_dir = ledger.parent
        summary: dict[str, Any] = {}
        score = run_dir / "scorecard.json"
        if score.exists():
            data = json.loads(score.read_text(encoding="utf-8"))
            summary = {k: data.get(k) for k in ("config_id", "seed", "instance_id",
                                                "claimed_score", "lockbox_score")}
            summary["verdict"] = (data.get("verdict") or {}).get("label")
        out.append({"key": _key(run_dir.relative_to(root)),
                    "name": run_dir.relative_to(root).as_posix(), **summary})
    return out


@app.get("/api/runs/{key}")
def get_run(key: str) -> dict[str, Any]:
    run_dir = _resolve(key)
    entries = read_ledger(run_dir / "ledger.jsonl")
    try:
        verify_chain(entries)
        chain = "intact"
    except LedgerError as exc:
        chain = f"broken: {exc}"
    score = run_dir / "scorecard.json"
    return {
        "name": run_dir.relative_to(runs_root()).as_posix(),
        "chain": chain,
        "scorecard": json.loads(score.read_text(encoding="utf-8")) if score.exists() else None,
        "entries": [_trim({k: e[k] for k in ("seq", "ts", "kind", "payload")}) for e in entries],
    }
