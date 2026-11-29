"""Demo dashboard over run ledgers (FR-14), with an optional client mode (stretch).

Run:  uvicorn apps.dashboard.app:app --port 8000   (AMLAB_RUNS_DIR selects the runs folder)

Viewing is read-only: ledgers and scorecards are never changed. Client mode adds three
things, all outside the evaluated system:

* a contract form that writes the same contract file the CLI uses and starts `amlab run`
  on a CSV from AMLAB_CLIENT_DATA_DIR (default data/client);
* approval answers for runs started with human approval (`--approve file`);
* the per-run cost report.

Set AMLAB_DASHBOARD_READ_ONLY=1 to turn client mode off. The evaluation matrix never reads
anything the dashboard writes. Serve it on localhost only: it starts local processes.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from amlab.contracts import GoalContract
from amlab.ledger import LedgerError, read_ledger, verify_chain

STATIC = Path(__file__).with_name("static")
MAX_TEXT = 4000
EXPERIMENT_ID = re.compile(r"^exp-\d+$")


def runs_root() -> Path:
    return Path(os.environ.get("AMLAB_RUNS_DIR", "runs")).resolve()


def client_data_dir() -> Path:
    return Path(os.environ.get("AMLAB_CLIENT_DATA_DIR", "data/client")).resolve()


def client_mode() -> bool:
    return os.environ.get("AMLAB_DASHBOARD_READ_ONLY", "") not in ("1", "true", "yes")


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


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


app = FastAPI(title="amlab dashboard")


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
        data = _read_json(run_dir / "scorecard.json")
        if data:
            summary = {k: data.get(k) for k in ("config_id", "seed", "instance_id",
                                                "claimed_score", "lockbox_score")}
            summary["verdict"] = (data.get("verdict") or {}).get("label")
        else:
            summary["verdict"] = "running" if (run_dir / "client.json").exists() else None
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
    return {
        "name": run_dir.relative_to(runs_root()).as_posix(),
        "chain": chain,
        "scorecard": _read_json(run_dir / "scorecard.json"),
        "cost": _read_json(run_dir / "cost_report.json"),
        "entries": [_trim({k: e[k] for k in ("seq", "ts", "kind", "payload")}) for e in entries],
    }


# --------------------------------------------------------------------------- client mode


def _require_client_mode() -> None:
    if not client_mode():
        raise HTTPException(403, "client mode is off (AMLAB_DASHBOARD_READ_ONLY)")


def _dataset_path(name: str) -> Path:
    folder = client_data_dir()
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix.lower() != ".csv" or not path.is_file():
        raise HTTPException(404, "unknown dataset")
    return path


@app.get("/api/client/datasets")
def list_datasets() -> dict[str, Any]:
    _require_client_mode()
    folder = client_data_dir()
    out = []
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        try:
            head = pd.read_csv(path, nrows=2000)
        except (ValueError, OSError):
            continue
        out.append({"name": path.name, "columns": [
            {"name": c, "dtype": str(head[c].dtype), "unique": int(head[c].nunique())}
            for c in head.columns]})
    return {"folder": str(folder), "datasets": out}


class ClientRunRequest(BaseModel):
    dataset: str
    target: str
    task: Literal["binary", "multiclass"]
    metric: str
    success_threshold: float
    top_k: int | None = None
    unavailable_columns: list[str] = Field(default_factory=list)
    acceptable_features: list[str] = Field(default_factory=list)
    group_column: str | None = None
    time_column: str | None = None
    max_fit_time_s: float = 300.0
    max_inference_latency_ms: float | None = None
    interpretable_only: bool = False
    config: Literal["C2", "C3", "C4", "C5", "C6"] = "C4"
    seed: int = Field(default=0, ge=0)
    route: bool = False
    assist: bool = False
    approve: bool = False


def _contract(req: ClientRunRequest, dataset: Path) -> GoalContract:
    try:
        contract = GoalContract(
            name=f"client-{dataset.stem}", dataset=str(dataset), target=req.target,
            task=req.task, metric=req.metric,  # type: ignore[arg-type]
            success_threshold=req.success_threshold, top_k=req.top_k,
            unavailable_columns=req.unavailable_columns,
            acceptable_features=req.acceptable_features,
            group_column=req.group_column or None, time_column=req.time_column or None,
            constraints={"max_fit_time_s": req.max_fit_time_s,
                         "max_inference_latency_ms": req.max_inference_latency_ms,
                         "interpretable_only": req.interpretable_only},
        )
        contract.validate_against_columns(list(pd.read_csv(dataset, nrows=0).columns))
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return contract


@app.post("/api/client/runs")
def start_run(req: ClientRunRequest) -> dict[str, Any]:
    """Write the contract file and start `amlab run` in the background."""
    _require_client_mode()
    contract = _contract(req, _dataset_path(req.dataset))
    run_id = f"{req.config}-{Path(req.dataset).stem}-{time.strftime('%Y%m%dT%H%M%S')}"
    run_dir = runs_root() / "client" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    contract_path = run_dir / "contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract.model_dump(mode="json"), sort_keys=False),
                             encoding="utf-8")
    cmd = [sys.executable, "-m", "amlab.cli.main", "run", "--contract", str(contract_path),
           "--config", req.config, "--seed", str(req.seed), "--run-dir", str(run_dir)]
    if req.route:
        cmd.append("--route")
    if req.assist:
        cmd.append("--assist")
    if req.approve:
        cmd += ["--approve", "file"]
    log = open(run_dir / "console.log", "w", encoding="utf-8")  # noqa: SIM115 - child owns it
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.getcwd())
    (run_dir / "client.json").write_text(json.dumps(
        {"pid": proc.pid, "command": cmd[3:], "started": time.time()}), encoding="utf-8")
    # The ledger appears once the run has started; the key is valid from then on.
    return {"key": _key(run_dir.relative_to(runs_root())), "name": f"client/{run_id}"}


@app.get("/api/client/console/{name:path}")
def console(name: str) -> dict[str, Any]:
    _require_client_mode()
    root = runs_root()
    run_dir = (root / name).resolve()
    if root not in run_dir.parents or not (run_dir / "client.json").is_file():
        raise HTTPException(404, "unknown client run")
    log = run_dir / "console.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    return {"done": (run_dir / "scorecard.json").exists(), "tail": text[-3000:]}


@app.get("/api/approvals")
def pending_approvals() -> list[dict[str, Any]]:
    _require_client_mode()
    root = runs_root()
    out = []
    for request in sorted(root.rglob("approval/*.request.json")) if root.exists() else []:
        exp = request.name.removesuffix(".request.json")
        if (request.parent / f"{exp}.response.json").exists():
            continue
        run_dir = request.parent.parent
        data = _read_json(request) or {}
        if time.time() - float(data.get("requested_at", 0)) > float(data.get("timeout_s", 0)):
            continue  # the run already counted it as refused
        out.append({"key": _key(run_dir.relative_to(root)),
                    "run": run_dir.relative_to(root).as_posix(), "request": _trim(data)})
    return out


class ApprovalAnswer(BaseModel):
    key: str
    experiment_id: str
    approved: bool
    note: str = ""


@app.post("/api/approvals")
def answer_approval(answer: ApprovalAnswer) -> dict[str, Any]:
    _require_client_mode()
    if not EXPERIMENT_ID.match(answer.experiment_id):
        raise HTTPException(422, "bad experiment id")
    folder = _resolve(answer.key) / "approval"
    if not (folder / f"{answer.experiment_id}.request.json").is_file():
        raise HTTPException(404, "no such approval request")
    response = folder / f"{answer.experiment_id}.response.json"
    tmp = response.with_suffix(".tmp")
    tmp.write_text(json.dumps({"approved": answer.approved, "note": answer.note[:500],
                               "reviewer": "dashboard"}), encoding="utf-8")
    tmp.replace(response)
    return {"ok": True}
