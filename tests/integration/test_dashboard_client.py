"""Dashboard client mode (stretch): contract form, run start, approvals."""

from __future__ import annotations

import json
import time

import pytest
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
