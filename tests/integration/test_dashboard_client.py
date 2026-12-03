"""Dashboard client mode (stretch): contract form, run start, approvals."""

from __future__ import annotations

import json
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from amlab.assist import FileApprover
from amlab.ledger import Ledger
from amlab.orchestration import load_contract
from tests.helpers import make_frame


@pytest.fixture
def client(tmp_path, monkeypatch):
    data = tmp_path / "client-data"
    data.mkdir()
    make_frame().to_csv(data / "churn.csv", index=False)
    monkeypatch.setenv("AMLAB_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("AMLAB_CLIENT_DATA_DIR", str(data))
    from apps.dashboard.app import app

    return TestClient(app)


FORM = {"dataset": "churn.csv", "target": "label", "task": "binary", "metric": "roc_auc",
        "success_threshold": 0.8, "unavailable_columns": ["x5"], "interpretable_only": True,
        "config": "C4", "approve": True, "assist": True}


def test_startup_loads_dotenv(monkeypatch):
    calls = []
    monkeypatch.setattr("amlab.settings.load_env", lambda: calls.append(True))
    from apps.dashboard.app import app

    with TestClient(app):
        pass
    assert calls == [True]


def test_form_writes_the_cli_contract_and_starts_a_run(client, tmp_path, monkeypatch):
    started = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, **kw):
        started["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen", fake_popen)
    ds = client.get("/api/client/datasets").json()["datasets"]
    assert ds[0]["name"] == "churn.csv" and "label" in [c["name"] for c in ds[0]["columns"]]
    out = client.post("/api/client/runs", json=FORM).json()
    run_dir = tmp_path / "runs" / out["name"]
    contract = load_contract(run_dir / "contract.yaml")  # the same loader as `amlab run`
    assert contract.unavailable_columns == ["x5"] and contract.constraints.interpretable_only
    cmd = started["cmd"]
    assert cmd[1:4] == ["-m", "amlab.cli.main", "run"]
    assert "--assist" in cmd and cmd[cmd.index("--approve") + 1] == "file"
    assert cmd[cmd.index("--approval-timeout") + 1] == "1800"  # 30 minutes to decide
    from apps.dashboard.app import APPROVAL_TIMEOUT_S, STALL_S

    assert STALL_S > APPROVAL_TIMEOUT_S  # a run waiting for an answer never looks stalled
    assert "--route" not in cmd
    assert json.loads((run_dir / "client.json").read_text())["pid"] == 4242
    status = client.get(f"/api/client/console/{out['name']}").json()
    assert status["done"] is False


def test_form_rejects_bad_contracts_and_paths(client):
    assert client.post("/api/client/runs", json={**FORM, "target": "nope"}).status_code == 422
    bad_metric = {**FORM, "metric": "top_k_accuracy"}  # needs top_k and multiclass
    assert client.post("/api/client/runs", json=bad_metric).status_code == 422
    assert client.post("/api/client/runs",
                       json={**FORM, "dataset": "../churn.csv"}).status_code == 404
    assert client.get("/api/client/console/../../etc").status_code == 404


def test_read_only_mode_turns_client_mode_off(client, monkeypatch):
    monkeypatch.setenv("AMLAB_DASHBOARD_READ_ONLY", "1")
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/client/datasets").status_code == 403
    assert client.post("/api/client/runs", json=FORM).status_code == 403
    assert client.get("/api/approvals").status_code == 403


def test_approval_round_trip(client, tmp_path):
    run_dir = tmp_path / "runs" / "client" / "r1"
    Ledger(run_dir / "ledger.jsonl", "r1").append("run_started", {})
    folder = run_dir / "approval"
    folder.mkdir(parents=True)
    (folder / "exp-3.request.json").write_text(json.dumps({
        "experiment_id": "exp-3", "metric": "roc_auc", "score": 0.81, "gates": [],
        "requested_at": time.time(), "timeout_s": 60}))
    (folder / "exp-1.request.json").write_text(json.dumps({  # expired: not shown
        "experiment_id": "exp-1", "requested_at": time.time() - 999, "timeout_s": 5}))
    pending = client.get("/api/approvals").json()
    assert [p["request"]["experiment_id"] for p in pending] == ["exp-3"]
    key = pending[0]["key"]
    bad = client.post("/api/approvals", json={"key": key, "experiment_id": "../x",
                                              "approved": True})
    assert bad.status_code == 422
    ok = client.post("/api/approvals", json={"key": key, "experiment_id": "exp-3",
                                             "approved": False, "note": "too complex"})
    assert ok.status_code == 200 and client.get("/api/approvals").json() == []
    answer = json.loads((folder / "exp-3.response.json").read_text())
    assert answer == {"approved": False, "note": "too complex", "reviewer": "dashboard"}
    # the run-side approver reads the same file (it rewrites the request, keeps no stale answer)
    (folder / "exp-3.response.json").write_text(json.dumps({"approved": True}))
    assert FileApprover(folder, timeout_s=0.05, poll_s=0.01).request(
        {"experiment_id": "exp-3"}).reviewer == "timeout"


def test_stopped_run_shows_no_approval_and_favicon_is_served(client, tmp_path):
    run_dir = tmp_path / "runs" / "client" / "old"
    run_dir.mkdir(parents=True)
    (run_dir / "client.json").write_text(json.dumps({"started": time.time() - 99_999}))
    (run_dir / "approval").mkdir()
    (run_dir / "approval" / "exp-1.request.json").write_text(json.dumps({
        "experiment_id": "exp-1", "requested_at": time.time(), "timeout_s": 600}))
    assert client.get("/api/approvals").json() == []  # nobody is waiting for this answer
    runs = client.get("/api/runs").json()
    assert [r["verdict"] for r in runs if r["name"] == "client/old"] in ([], ["stopped"])
    icon = client.get("/favicon.ico")
    assert icon.status_code == 200 and icon.headers["content-type"].startswith("image/svg")


def test_upload_profile_and_draft(client, tmp_path, monkeypatch):
    monkeypatch.setenv("AMLAB_CLIENT_DRAFT_AI", "0")
    frame = make_frame(leak=0.995)
    up = client.post("/api/client/upload",
                     files={"file": ("My Churn!.csv", frame.to_csv(index=False), "text/csv")})
    assert up.status_code == 200 and up.json()["name"] == "My-Churn.csv"
    again = client.post("/api/client/upload",
                        files={"file": ("My Churn!.csv", frame.to_csv(index=False), "text/csv")})
    assert again.json()["name"] == "My-Churn-2.csv"  # never overwrites
    bad = client.post("/api/client/upload", files={"file": ("x.csv", "a\n1\n", "text/csv")})
    assert bad.status_code == 422
    prof = client.get("/api/client/datasets/My-Churn.csv/profile").json()
    assert prof["profile"]["n_rows"] == len(frame) and len(prof["preview"]["rows"]) == 8
    out = client.post("/api/client/draft", json={"dataset": "My-Churn.csv",
                                                 "prompt": "predict the label"}).json()
    assert out["draft"]["target"] == "label" and out["supported"]
    assert [u["column"] for u in out["draft"]["unavailable"]] == ["refund_issued"]
    assert {p["id"] for p in out["presets"]} == {"balanced", "fast", "explainable", "custom"}
    assert out["metric_help"]["roc_auc"].startswith("ranks positive cases")
    custom = next(p for p in out["presets"] if p["id"] == "custom")
    assert custom["config"] == "C4" and custom["estimate"]["tokens"] == 60_000
    effort = out["effort"]
    assert effort["min"] == 4 and effort["max"] == 40 and effort["default"] == 16
    assert effort["estimates"]["16"]["tokens"] > effort["estimates"]["4"]["tokens"]
    changed = client.post("/api/client/draft", json={"dataset": "My-Churn.csv", "prompt": "",
                                                     "target": "segment"}).json()
    assert changed["draft"]["task"] == "multiclass"


def test_preset_writes_budgets_and_the_run_is_listed(client, tmp_path, monkeypatch):
    class FakeProc:
        pid = 7

        def poll(self):
            return None

    started = {}
    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen",
                        lambda cmd, **kw: started.setdefault("cmd", cmd) and FakeProc())
    out = client.post("/api/client/runs", json={**FORM, "preset": "fast",
                                                "prompt": "Who will churn?"}).json()
    cmd = started["cmd"]
    assert cmd[cmd.index("--config") + 1] == "C3" and "--client-report" in cmd
    budgets = (tmp_path / "runs" / out["name"] / "budgets.yaml").read_text()
    assert "max_experiments: 4" in budgets
    runs = client.get("/api/client/runs").json()
    assert runs[0]["title"] == "Who will churn?" and runs[0]["state"] == "running"
    live = client.get(f"/api/client/runs/{out['key']}/live").json()
    assert live["state"] == "running" and live["timeline"] == []
    assert client.get(f"/api/client/runs/{out['key']}/report").status_code == 409
    assert client.get("/api/client/runs/bm9wZQ/live").status_code == 404


def test_failed_run_explains_provider_credit(client, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "client" / "failed"
    run_dir.mkdir(parents=True)
    (run_dir / "client.json").write_text(json.dumps({
        "pid": 1, "started": time.time(), "title": "Failed run",
        "dataset": "churn.csv", "request": {}}))
    (run_dir / "console.log").write_text(
        'LLMUnavailable: quota exhausted: HTTP 402: {"error":{"type":'
        '"insufficient_quota"}}')

    class DeadProc:
        def poll(self):
            return 1

    from apps.dashboard.app import PROCS

    monkeypatch.setitem(PROCS, str(run_dir.resolve()), DeadProc())
    key = client.get("/api/client/runs").json()[0]["key"]
    live = client.get(f"/api/client/runs/{key}/live").json()
    assert live["state"] == "failed"
    assert live["error"]["kind"] == "provider_credit"
    assert "out of credit" in live["error"]["title"].lower()

    (run_dir / "run_error.json").write_text(json.dumps({
        "kind": "provider_auth", "title": "The AI provider rejected the API key",
        "message": "Fix the key.", "detail": "HTTP 401"}))
    saved = client.get(f"/api/client/runs/{key}/live").json()["error"]
    assert saved["kind"] == "provider_auth" and saved["title"].startswith("The AI provider")


def test_custom_sixteen_writes_its_budgets(client, tmp_path, monkeypatch):
    class FakeProc:
        pid = 11

        def poll(self):
            return None

    started = {}
    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen",
                        lambda cmd, **kw: started.setdefault("cmd", cmd) and FakeProc())
    out = client.post("/api/client/runs", json={**FORM, "preset": "custom",
                                                "max_experiments": 16,
                                                "prompt": "Search hard"}).json()
    cmd = started["cmd"]
    assert cmd[cmd.index("--config") + 1] == "C4"
    budgets = yaml.safe_load((tmp_path / "runs" / out["name"] / "budgets.yaml").read_text())
    assert budgets["max_experiments"] == 16
    assert budgets["wall_time_s"] == 2400
    assert budgets["experimenter_tokens"] == 800_000
    assert budgets["critic_tokens"] == 300_000



def test_ceiling_caps_presets_too(client, tmp_path, monkeypatch):
    class FakeProc:
        pid = 12

        def poll(self):
            return None

    monkeypatch.setenv("AMLAB_MAX_EXPERIMENTS", "6")
    started = {}
    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen",
                        lambda cmd, **kw: started.setdefault("cmd", cmd) and FakeProc())
    out = client.post("/api/client/runs", json={**FORM, "preset": "balanced"}).json()
    budgets = yaml.safe_load((tmp_path / "runs" / out["name"] / "budgets.yaml").read_text())
    assert budgets["max_experiments"] == 6
    assert budgets["wall_time_s"] == 900
    assert budgets["experimenter_tokens"] == 300_000
    assert budgets["critic_tokens"] == 150_000


def test_custom_limit_derives_coupled_budgets(client, tmp_path, monkeypatch):
    class FakeProc:
        pid = 9

        def poll(self):
            return None

    started = {}
    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen",
                        lambda cmd, **kw: started.setdefault("cmd", cmd) and FakeProc())
    out = client.post("/api/client/runs", json={**FORM, "preset": "custom",
                                                "max_experiments": 12,
                                                "prompt": "Search longer"}).json()
    cmd = started["cmd"]
    assert cmd[cmd.index("--config") + 1] == "C4"
    budgets = yaml.safe_load((tmp_path / "runs" / out["name"] / "budgets.yaml").read_text())
    assert budgets["max_experiments"] == 12
    assert budgets["wall_time_s"] == 1800
    assert budgets["experimenter_tokens"] == 600_000
    assert budgets["critic_tokens"] == 225_000
    saved = json.loads((tmp_path / "runs" / out["name"] / "client.json").read_text())
    assert saved["request"]["preset"] == "custom" and saved["request"]["max_experiments"] == 12


def test_custom_limit_is_bounded(client, monkeypatch):
    class FakeProc:
        pid = 10

        def poll(self):
            return None

    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen", lambda cmd, **kw: FakeProc())
    url = "/api/client/runs"
    assert client.post(url, json={**FORM, "preset": "custom"}).status_code == 422
    assert client.post(url, json={**FORM, "preset": "custom",
                                  "max_experiments": 3}).status_code == 422
    assert client.post(url, json={**FORM, "preset": "fast",
                                  "max_experiments": 12}).status_code == 422
    monkeypatch.setenv("AMLAB_MAX_EXPERIMENTS", "6")
    assert client.post(url, json={**FORM, "preset": "custom",
                                  "max_experiments": 8}).status_code == 422
    assert client.post(url, json={**FORM, "preset": "custom",
                                  "max_experiments": 6}).status_code == 200


@pytest.mark.slow
def test_finished_run_report_predict_score_download(client, tmp_path, monkeypatch, contract,
                                                    budgets, executor):
    import io
    import zipfile

    import pandas as pd
    import yaml

    from amlab.llm.providers import ScriptedClient
    from amlab.orchestration import run_llm_config
    from tests.helpers import GUARDED_SOURCE, decisions

    data = tmp_path / "client-data" / "churn.csv"
    contract = contract.model_copy(update={"dataset": str(data)})
    run_dir = tmp_path / "runs" / "client" / "C4-churn-done"
    run_dir.mkdir(parents=True)
    (run_dir / "contract.yaml").write_text(yaml.safe_dump(contract.model_dump(mode="json")))
    run = {"action": "run", "rationale": "boosting",
           "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}
    run_llm_config(contract, pd.read_csv(data), "C4", 0, run_dir=run_dir, budgets=budgets,
                   experimenter_llm=ScriptedClient(decisions(
                       run, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})),
                   critic_llm=ScriptedClient(decisions(
                       {"decision": "approve", "concerns": [], "verification_requests": []})),
                   executor=executor)
    (run_dir / "client.json").write_text(json.dumps({
        "pid": 1, "started": time.time(), "title": "Churn", "dataset": "churn.csv",
        "request": {k: v for k, v in FORM.items()}}))
    monkeypatch.setattr("amlab.client.analysis.make_executor", lambda d: executor)
    key = client.get("/api/client/runs").json()[0]["key"]
    assert client.get(f"/api/client/runs/{key}/live").json()["state"] == "finished"
    report = client.get(f"/api/client/runs/{key}/report").json()
    assert report["has_model"] and report["summary"]["title"] == "Churn"
    row = {i["name"]: i["default"] for i in report["inputs"]}
    pred = client.post(f"/api/client/runs/{key}/predict", json={"rows": [row]}).json()
    assert set(pred["predictions"][0]["probabilities"]) == {"0", "1"}
    bad = client.post(f"/api/client/runs/{key}/predict", json={"rows": [{"x0": 1}]})
    assert bad.status_code == 422 and "missing columns" in bad.json()["detail"]
    new_rows = make_frame(n=12, seed=9).drop(columns=["label"]).to_csv(index=False)
    scored = client.post(f"/api/client/runs/{key}/score",
                         files={"file": ("new.csv", new_rows, "text/csv")})
    assert scored.status_code == 200 and "prediction" in scored.text.splitlines()[0]
    zipped = client.get(f"/api/client/runs/{key}/download")
    assert zipped.headers["content-type"] == "application/zip"
    assert "model/predict.py" in zipfile.ZipFile(io.BytesIO(zipped.content)).namelist()
    html = client.get(f"/api/client/runs/{key}/report.html")
    assert html.status_code == 200 and "Trust checks" in html.text
    started = {}

    class FakeProc:
        pid = 8

        def poll(self):
            return None

    monkeypatch.setattr("apps.dashboard.app.subprocess.Popen",
                        lambda cmd, **kw: started.setdefault("cmd", cmd) and FakeProc())
    again = client.post(f"/api/client/runs/{key}/rerun", json={"preset": "explainable"})
    assert again.status_code == 200 and "C4" in again.json()["name"]
    custom = client.post(f"/api/client/runs/{key}/rerun", json={"max_experiments": 20})
    assert custom.status_code == 200
    custom_dir = tmp_path / "runs" / custom.json()["name"]
    custom_budgets = yaml.safe_load((custom_dir / "budgets.yaml").read_text())
    assert custom_budgets["max_experiments"] == 20
    assert custom_budgets["wall_time_s"] == 3000
    # Switching back to a preset must clear the custom limit instead of failing validation.
    fast = client.post(f"/api/client/runs/{key}/rerun", json={"preset": "fast"})
    assert fast.status_code == 200
    assert client.get("/").status_code == 200 and client.get("/lab").status_code == 200
