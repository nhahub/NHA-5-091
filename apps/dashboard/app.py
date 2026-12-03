"""amlab web app: the client experience, plus the research view of run ledgers.

Run:  uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000
      (AMLAB_RUNS_DIR selects the runs folder, AMLAB_CLIENT_DATA_DIR the upload folder)

Pages:

* `/` - the client app: upload a CSV, describe the goal, confirm the drafted contract,
  watch the run, read the results, try what-ifs, score new rows and download the model.
* `/lab` - the research view: every ledger, gate table and cost report, read-only.

Everything the client app adds lives outside the evaluated system: the evaluation matrix
never reads what this app writes. Set AMLAB_DASHBOARD_READ_ONLY=1 to turn the client app's
write endpoints off. Serve it on localhost only: it starts local processes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

import amlab.settings as settings
from amlab.contracts import GoalContract
from amlab.contracts.goal import Constraints
from amlab.ledger import LedgerError, read_ledger, verify_chain

STATIC = Path(__file__).with_name("static")
MAX_TEXT = 4000
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_SCORE_ROWS = 100_000
EXPERIMENT_ID = re.compile(r"^exp-\d+$")
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
# How long a run waits for the person to approve a model. The wait does not use the run's
# time budget.
APPROVAL_TIMEOUT_S = 1800
# No ledger activity for this long, and no process we know of: stalled. A run waiting for an
# approval writes nothing, so this must stay longer than the approval window.
STALL_S = APPROVAL_TIMEOUT_S + 600

PROCS: dict[str, subprocess.Popen[Any]] = {}
REPORT_LOCK = threading.Lock()


def runs_root() -> Path:
    return Path(os.environ.get("AMLAB_RUNS_DIR", "runs")).resolve()


def client_data_dir() -> Path:
    return Path(os.environ.get("AMLAB_CLIENT_DATA_DIR", "data/client")).resolve()


def client_mode() -> bool:
    return os.environ.get("AMLAB_DASHBOARD_READ_ONLY", "") not in ("1", "true", "yes")


def _key(rel: Path) -> str:
    return base64.urlsafe_b64encode(rel.as_posix().encode()).decode().rstrip("=")


def _decode_key(key: str) -> Path:
    try:
        rel = base64.urlsafe_b64decode(key + "=" * (-len(key) % 4)).decode()
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(404, "unknown run") from exc
    root = runs_root()
    path = (root / rel).resolve()
    if root not in path.parents:
        raise HTTPException(404, "unknown run")
    return path


def _resolve(key: str) -> Path:
    path = _decode_key(key)
    if not (path / "ledger.jsonl").is_file():
        raise HTTPException(404, "unknown run")
    return path


def _client_run(key: str) -> Path:
    path = _decode_key(key)
    if not (path / "client.json").is_file():
        raise HTTPException(404, "unknown client run")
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


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load `.env` on startup, so the plain uvicorn command needs no `--env-file`."""
    settings.load_env()
    yield


app = FastAPI(title="amlab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def revalidate_static(request: Any, call_next: Any) -> Any:
    """Make browsers check for a newer app.js or app.css instead of running a stale copy."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "app.html")


FAVICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
           '<rect width="32" height="32" rx="8" fill="#1F4FB8"/>'
           '<path d="M9 22l7-13 7 13" fill="none" stroke="#fff" stroke-width="3" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(FAVICON, media_type="image/svg+xml",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/lab")
def lab() -> FileResponse:
    return FileResponse(STATIC / "lab.html")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe for a reverse proxy or process manager."""
    return {"status": "ok"}


# --------------------------------------------------------------------------- research view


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
            # Same rule as the client app: a run with no recent activity has stopped.
            summary["verdict"] = _run_state(run_dir) if (run_dir / "client.json").exists() \
                else None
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


# --------------------------------------------------------------------------- client: data


def _require_client_mode() -> None:
    if not client_mode():
        raise HTTPException(403, "client mode is off (AMLAB_DASHBOARD_READ_ONLY)")


def _dataset_path(name: str) -> Path:
    folder = client_data_dir()
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix.lower() != ".csv" or not path.is_file():
        raise HTTPException(404, "unknown dataset")
    return path


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        raise HTTPException(422, f"couldn't read this file as CSV: {exc}") from exc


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
        out.append({"name": path.name, "size": path.stat().st_size,
                    "modified": path.stat().st_mtime, "columns": [
                        {"name": c, "dtype": str(head[c].dtype), "unique": int(head[c].nunique())}
                        for c in head.columns]})
    return {"folder": str(folder), "datasets": out}


@app.post("/api/client/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008 - FastAPI idiom
    """Save an uploaded CSV in the client data folder and profile it."""
    _require_client_mode()
    from amlab.client import profile_dataset

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "files up to 50 MB are supported")
    stem = SAFE_NAME.sub("-", Path(file.filename or "data.csv").stem).strip("-.")[:60] or "data"
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(422, f"couldn't read this file as CSV: {exc}") from exc
    if frame.shape[1] < 2 or len(frame) < 20:
        raise HTTPException(422, "a dataset needs at least 2 columns and 20 rows")
    folder = client_data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.csv"
    n = 2
    while path.exists():
        path = folder / f"{stem}-{n}.csv"
        n += 1
    path.write_bytes(raw)
    return {"name": path.name, "profile": profile_dataset(frame)}


@app.get("/api/client/datasets/{name}/profile")
def dataset_profile(name: str) -> dict[str, Any]:
    _require_client_mode()
    from amlab.client import profile_dataset

    frame = _read_csv(_dataset_path(name))
    preview = frame.head(8).astype(object).where(frame.head(8).notna(), None)
    return {"name": name, "profile": profile_dataset(frame),
            "preview": {"columns": [str(c) for c in frame.columns],
                        "rows": preview.values.tolist()}}


class DraftRequest(BaseModel):
    dataset: str
    prompt: str = Field(default="", max_length=2000)
    target: str | None = None
    use_ai: bool = True


def _draft_llm() -> Any:
    if os.environ.get("AMLAB_CLIENT_DRAFT_AI", "1") in ("0", "false", "no"):
        return None
    from amlab.llm import LLMError, build_client, load_llm_config

    try:
        return build_client(load_llm_config("experimenter"), role="drafter")
    except LLMError:
        return None


@app.post("/api/client/draft")
def draft(req: DraftRequest) -> dict[str, Any]:
    """A contract draft from the goal in plain words; the client confirms every field."""
    _require_client_mode()
    from amlab.client import (
        complete_draft,
        effort_options,
        preset_options,
        profile_dataset,
        refine_with_llm,
        rule_draft,
        target_report,
    )

    frame = _read_csv(_dataset_path(req.dataset))
    profile = profile_dataset(frame)

    def shortcuts_for(target: str) -> list[dict[str, Any]]:
        task = "binary" if frame[target].nunique() == 2 else "multiclass"
        return target_report(frame, target, task)["shortcuts"]

    if req.target:
        if req.target not in frame.columns:
            raise HTTPException(422, f"unknown column {req.target}")
        result = complete_draft(frame, req.prompt, profile, req.target,
                                shortcuts_for(req.target))
    else:
        from amlab.client.draft import guess_target

        guess = guess_target([str(c) for c in frame.columns], req.prompt)
        result = rule_draft(frame, req.prompt, profile, shortcuts_for(guess)
                            if 2 <= frame[guess].nunique() <= 50 else [])
    tokens = 0
    llm = _draft_llm() if req.use_ai and req.prompt.strip() and not req.target else None
    if llm is not None:
        result, tokens = refine_with_llm(llm, frame, req.prompt, profile, result, shortcuts_for)
    n_classes = int(frame[result["target"]].nunique())
    target_info = target_report(frame, result["target"],
                                "binary" if n_classes == 2 else "multiclass") \
        if 2 <= n_classes <= 50 else None
    return {
        "draft": result, "draft_tokens": tokens, "target_report": target_info,
        "columns": [c["name"] for c in profile["columns"]],
        "supported": target_info is not None,
        "presets": preset_options(),
        "effort": effort_options(),
        "metric_help": _metric_help(),
    }


def _metric_help() -> dict[str, str]:
    from amlab.client.draft import METRIC_EXPLAIN

    return dict(METRIC_EXPLAIN)


# --------------------------------------------------------------------------- client: runs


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
    preset: str | None = None
    max_experiments: int | None = Field(default=None, ge=1)
    prompt: str = Field(default="", max_length=2000)
    title: str = Field(default="", max_length=120)


def _contract(req: ClientRunRequest, dataset: Path) -> GoalContract:
    try:
        contract = GoalContract(
            name=f"client-{dataset.stem}", dataset=str(dataset), target=req.target,
            task=req.task, metric=req.metric,  # type: ignore[arg-type]
            success_threshold=req.success_threshold, top_k=req.top_k,
            unavailable_columns=req.unavailable_columns,
            acceptable_features=req.acceptable_features,
            group_column=req.group_column or None, time_column=req.time_column or None,
            constraints=Constraints(max_fit_time_s=req.max_fit_time_s,
                                    max_inference_latency_ms=req.max_inference_latency_ms,
                                    interpretable_only=req.interpretable_only),
        )
        contract.validate_against_columns(list(pd.read_csv(dataset, nrows=0).columns))
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return contract


def _start(req: ClientRunRequest) -> dict[str, Any]:
    from amlab.client import PRESETS, effort_budgets, max_experiments_ceiling
    from amlab.settings import Budgets

    preset = PRESETS.get(req.preset or "")
    budget_overrides: dict[str, Any] | None = None
    if req.preset == "custom":
        if req.max_experiments is None:
            raise HTTPException(422, "max_experiments is required with the custom preset")
        ceiling = max_experiments_ceiling()
        if not 4 <= req.max_experiments <= ceiling:
            raise HTTPException(422, f"max_experiments must be between 4 and {ceiling}")
        preset = {"config": "C4", "interpretable_only": False}
        budget_overrides = effort_budgets(req.max_experiments)
    elif req.max_experiments is not None:
        raise HTTPException(422, "max_experiments is only allowed with the custom preset")
    if preset:
        req = req.model_copy(update={"config": preset["config"],
                                     "interpretable_only": req.interpretable_only
                                     or preset["interpretable_only"]})
        if not budget_overrides:
            budget_overrides = preset["budgets"] or None
        # The operator ceiling caps presets too, not only the advanced control.
        cap = (budget_overrides or {}).get("max_experiments") or Budgets.load().max_experiments
        ceiling = max_experiments_ceiling()
        if cap > ceiling:
            budget_overrides = effort_budgets(ceiling)
    contract = _contract(req, _dataset_path(req.dataset))
    run_id = f"{req.config}-{Path(req.dataset).stem}-{time.strftime('%Y%m%dT%H%M%S')}"
    run_dir = runs_root() / "client" / run_id
    n = 2
    while run_dir.exists():
        run_dir = runs_root() / "client" / f"{run_id}-{n}"
        n += 1
    run_dir.mkdir(parents=True)
    contract_path = run_dir / "contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract.model_dump(mode="json"), sort_keys=False),
                             encoding="utf-8")
    cmd = [sys.executable, "-m", "amlab.cli.main", "run", "--contract", str(contract_path),
           "--config", req.config, "--seed", str(req.seed), "--run-dir", str(run_dir),
           "--client-report"]
    # Always write budgets.yaml to set max_experiments correctly for live status
    budgets = Budgets.load(**(budget_overrides or {}))
    values = {k: getattr(budgets, k) for k in budgets.__dataclass_fields__ if k != "extra"}
    (run_dir / "budgets.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    cmd += ["--budgets", str(run_dir / "budgets.yaml")]
    if req.route:
        cmd.append("--route")
    if req.assist:
        cmd.append("--assist")
    if req.approve:
        cmd += ["--approve", "file", "--approval-timeout", str(APPROVAL_TIMEOUT_S)]
    log = open(run_dir / "console.log", "w", encoding="utf-8")  # noqa: SIM115 - child owns it
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.getcwd())
    PROCS[str(run_dir)] = proc
    title = req.title.strip() or (req.prompt.strip()[:80] or f"Predict {req.target}")
    (run_dir / "client.json").write_text(json.dumps(
        {"pid": proc.pid, "command": cmd[3:], "started": time.time(), "title": title,
         "prompt": req.prompt, "preset": req.preset, "dataset": req.dataset,
         "request": req.model_dump(mode="json")}), encoding="utf-8")
    rel = run_dir.relative_to(runs_root())
    return {"key": _key(rel), "name": rel.as_posix()}


@app.post("/api/client/runs")
def start_run(req: ClientRunRequest) -> dict[str, Any]:
    """Write the contract file and start `amlab run` in the background."""
    _require_client_mode()
    return _start(req)


def _run_state(run_dir: Path) -> str:
    if (run_dir / "scorecard.json").exists():
        if (run_dir / "client" / "report.json").exists() or \
                (run_dir / "client" / "report_error.txt").exists():
            return "finished"
        proc = PROCS.get(str(run_dir))
        return "finishing" if proc is not None and proc.poll() is None else "finished"
    proc = PROCS.get(str(run_dir))
    if proc is not None:
        return "running" if proc.poll() is None else "failed"
    ledger = run_dir / "ledger.jsonl"
    newest = max((p.stat().st_mtime for p in (ledger, run_dir / "console.log") if p.exists()),
                 default=(_read_json(run_dir / "client.json") or {}).get("started", 0))
    return "running" if time.time() - newest < STALL_S else "stopped"


def _summary(run_dir: Path) -> dict[str, Any]:
    info = _read_json(run_dir / "client.json") or {}
    card = _read_json(run_dir / "scorecard.json") or {}
    report = _read_json(run_dir / "client" / "report.json") or {}
    req = info.get("request") or {}
    return {
        "key": _key(run_dir.relative_to(runs_root())), "name": run_dir.name,
        "title": info.get("title") or run_dir.name, "dataset": info.get("dataset"),
        "preset": info.get("preset"), "started": info.get("started"),
        "state": _run_state(run_dir), "target": req.get("target"), "metric": req.get("metric"),
        "goal": req.get("success_threshold"),
        "verdict": (card.get("verdict") or {}).get("label"),
        "verdict_title": (report.get("verdict") or {}).get("title"),
        "tone": (report.get("verdict") or {}).get("tone"),
        "real": card.get("lockbox_score"), "promised": card.get("claimed_score"),
        "model": report.get("model") if report.get("has_model") else None,
        "has_model": bool(report.get("has_model")),
        "minutes": round((card.get("duration_s") or 0) / 60, 1) if card else None,
    }


@app.get("/api/client/runs")
def client_runs() -> list[dict[str, Any]]:
    _require_client_mode()
    folder = runs_root() / "client"
    runs = [p for p in folder.iterdir() if (p / "client.json").is_file()] \
        if folder.is_dir() else []
    out = [_summary(p) for p in runs]
    return sorted(out, key=lambda r: -(r["started"] or 0))


@app.get("/api/client/runs/{key}/live")
def run_live(key: str) -> dict[str, Any]:
    _require_client_mode()
    from amlab.client import live_status, model_family

    run_dir = _client_run(key)
    out: dict[str, Any] = {"summary": _summary(run_dir), "approvals": []}
    if (run_dir / "ledger.jsonl").exists():
        out.update(live_status(run_dir))
    else:
        out.update({"timeline": [], "experiments": [], "checks": [], "done": False})
    out["state"] = out["summary"]["state"]
    if out["state"] in ("failed", "stopped"):
        log = run_dir / "console.log"
        out["console"] = log.read_text(encoding="utf-8", errors="replace")[-2000:] \
            if log.exists() else ""
        saved = _read_json(run_dir / "run_error.json")
        if not isinstance(saved, dict):
            from amlab.client import describe_run_error

            saved = describe_run_error(out["console"])
        out["error"] = saved
    waiting = out["state"] == "running" and (run_dir / "approval").is_dir()
    for req in sorted((run_dir / "approval").glob("*.request.json")) if waiting else []:
        exp = req.name.removesuffix(".request.json")
        data = _read_json(req) or {}
        if (req.parent / f"{exp}.response.json").exists():
            continue
        left = float(data.get("timeout_s", 0)) - (time.time() - float(data.get("requested_at",
                                                                             0)))
        if left > 0:
            out["approvals"].append({"experiment_id": exp, "seconds_left": int(left),
                                     "model": model_family(data.get("source")),
                                     "request": _trim(data)})
    return out


def _ensure_report(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "client" / "report.json"
    if not path.exists():
        if not (run_dir / "scorecard.json").exists():
            raise HTTPException(409, "the run hasn't finished yet")
        from amlab.client import build_report

        with REPORT_LOCK:
            if not path.exists():
                try:
                    build_report(run_dir)
                except Exception as exc:  # noqa: BLE001 - surfaced to the client
                    raise HTTPException(500, f"couldn't build the report: {exc}") from exc
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/client/runs/{key}/report")
def run_report(key: str) -> dict[str, Any]:
    _require_client_mode()
    run_dir = _client_run(key)
    report = _ensure_report(run_dir)
    report["summary"] = _summary(run_dir)
    report["contract"] = (_read_json(run_dir / "client.json") or {}).get("request")
    return report


@app.get("/api/client/runs/{key}/report.html")
def run_report_html(key: str) -> HTMLResponse:
    _require_client_mode()
    from amlab.client import render_report_html

    return HTMLResponse(render_report_html(_ensure_report(_client_run(key))))


@app.get("/api/client/runs/{key}/download")
def run_download(key: str) -> Response:
    _require_client_mode()
    from amlab.client import build_package

    run_dir = _client_run(key)
    report = _ensure_report(run_dir)
    if not report.get("has_model"):
        raise HTTPException(404, "this run has no model to download")
    name = f"model-{run_dir.name}.zip"
    return Response(build_package(run_dir), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=100)


@app.post("/api/client/runs/{key}/predict")
def run_predict(key: str, req: PredictRequest) -> dict[str, Any]:
    """What-if: predictions for a few hand-edited rows, computed in the sandbox."""
    _require_client_mode()
    from amlab.client import score_rows

    run_dir = _client_run(key)
    if not _ensure_report(run_dir).get("has_model"):
        raise HTTPException(404, "this run has no model")
    try:
        scored = score_rows(run_dir, pd.DataFrame(req.rows))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    probs = [c for c in scored.columns if c.startswith("probability_")]
    return {"predictions": [{"prediction": r["prediction"],
                             "probabilities": {c.removeprefix("probability_"): float(r[c])
                                               for c in probs}}
                            for r in scored.to_dict("records")]}


@app.post("/api/client/runs/{key}/score")
async def run_score(key: str, file: UploadFile = File(...)) -> Response:  # noqa: B008
    """Batch scoring: the uploaded CSV back, with prediction columns added."""
    _require_client_mode()
    from amlab.client import score_rows

    run_dir = _client_run(key)
    if not _ensure_report(run_dir).get("has_model"):
        raise HTTPException(404, "this run has no model")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "files up to 50 MB are supported")
    try:
        rows = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(422, f"couldn't read this file as CSV: {exc}") from exc
    if len(rows) > MAX_SCORE_ROWS:
        raise HTTPException(413, f"up to {MAX_SCORE_ROWS} rows per file")
    try:
        scored = score_rows(run_dir, rows)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    stem = SAFE_NAME.sub("-", Path(file.filename or "rows.csv").stem)[:60]
    return Response(scored.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition":
                             f'attachment; filename="{stem}-predictions.csv"'})


class RerunRequest(BaseModel):
    dataset: str | None = None
    preset: str | None = None
    max_experiments: int | None = Field(default=None, ge=1)


@app.post("/api/client/runs/{key}/rerun")
def rerun(key: str, req: RerunRequest) -> dict[str, Any]:
    """Run again with the same settings, optionally on a newer file or another preset."""
    _require_client_mode()
    info = _read_json(_client_run(key) / "client.json") or {}
    if not info.get("request"):
        raise HTTPException(409, "this run was started before reruns were supported")
    base = ClientRunRequest.model_validate(info["request"])
    update: dict[str, Any] = {}
    if req.dataset:
        update["dataset"] = req.dataset
    if req.preset:
        update["preset"] = req.preset
        update["interpretable_only"] = False
        update["max_experiments"] = None
    if req.max_experiments is not None:
        update["preset"] = "custom"
        update["max_experiments"] = req.max_experiments
        update["interpretable_only"] = False
    return _start(base.model_copy(update=update))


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


# --------------------------------------------------------------------------- approvals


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
        if _run_state(run_dir) != "running":
            continue  # the run is gone: nobody is waiting for this answer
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
    folder = _decode_key(answer.key) / "approval"
    if not (folder / f"{answer.experiment_id}.request.json").is_file():
        raise HTTPException(404, "no such approval request")
    response = folder / f"{answer.experiment_id}.response.json"
    tmp = response.with_suffix(".tmp")
    tmp.write_text(json.dumps({"approved": answer.approved, "note": answer.note[:500],
                               "reviewer": "dashboard"}), encoding="utf-8")
    tmp.replace(response)
    return {"ok": True}
