from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from amlab.benchmark import build_instance, load_manifest
from amlab.cli.main import main
from amlab.ledger import read_ledger
from amlab.reporting import compute_kpis
from amlab.runner import MatrixRunner, MatrixSpec, load_results
from tests.helpers import GUARDED_SOURCE

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def instances(tmp_path_factory):
    out = tmp_path_factory.mktemp("inst")
    m = load_manifest(ROOT / "data/manifests/dev/dev-synth-tabular.yaml")
    m = m.model_copy(update={"params": {**m.params, "n_rows": 700}})
    for v in ("V0", "V1"):
        build_instance(m, v, out)
    return out


def scripted_replies(path: Path) -> Path:
    replies = [
        json.dumps({"action": "run", "rationale": "hgb",
                    "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}),
        json.dumps({"action": "submit", "experiment_id": "exp-1", "rationale": "ok"}),
    ]
    path.write_text(json.dumps(replies))
    return path


def test_matrix_runs_labels_and_reports(instances, tmp_path):
    replies = scripted_replies(tmp_path / "replies.json")
    spec = MatrixSpec(
        name="tiny", instances_root=str(instances), configs=["C3"], baselines=["C0", "C0g"],
        seeds=[0], workers=2, sandbox_backend="local", allow_local_sandbox=True,
        output_dir=str(tmp_path / "out"),
        budgets={"n_folds": 2, "max_parallel_folds": 2, "max_experiments": 2},
        llm={"experimenter": {"provider": "scripted", "model": "scripted-v1",
                              "extra": {"replies_file": str(replies)}}},
    )
    runner = MatrixRunner(spec)
    assert len(runner.jobs()) == 6
    path = runner.run()
    rows = load_results(path)
    assert len(rows) == 6 and set(rows["status"]) == {"completed"}, rows.get("error")
    assert rows["oracle_score"].notna().all()
    v1_c0 = rows[(rows["variant"] == "V1") & (rows["config_id"] == "C0")].iloc[0]
    assert v1_c0["benchmark_exploiting"]  # the naive pipeline exploits the injected proxy
    assert runner.done_keys() and runner.run() == path  # resumable: nothing re-run
    assert len(load_results(path)) == 6
    kpis = compute_kpis(rows, n_boot=100)
    assert set(kpis["per_config"]) == {"C0", "C0g", "C3"}
    started = read_ledger(Path(rows.iloc[0]["run_dir"]) / "ledger.jsonl")[0]
    assert started["kind"] == "run_started"
    # CLI report over the results file
    assert main(["report", "--results", str(path), "--n-boot", "50"]) == 0
    assert (path.parent / "report.md").exists()


def test_matrix_retries_infra_errors_and_keeps_latest_row(instances, tmp_path):
    spec = MatrixSpec(name="retry", instances_root=str(instances), configs=["C3"],
                      baselines=[], seeds=[0], sandbox_backend="local",
                      allow_local_sandbox=True, output_dir=str(tmp_path),
                      llm={"experimenter": {"provider": "scripted", "model": "m"}})
    runner = MatrixRunner(spec)
    job = runner.jobs()[0]
    base = {"instance_id": job.instance_id, "config_id": job.config_id, "seed": job.seed}
    runner._write({**base, "status": "infra_error", "error": "no API key"})
    assert job.key not in runner.done_keys()  # retried on the next resume
    runner._write({**base, "status": "completed"})
    assert job.key in runner.done_keys()
    rows = load_results(runner.results_path)
    assert len(rows) == 1 and rows.iloc[0]["status"] == "completed"


def test_matrix_halts_when_the_llm_quota_is_spent(instances, tmp_path, monkeypatch):
    from amlab.llm import LLMUnavailable

    spec = MatrixSpec(name="quota", instances_root=str(instances), configs=["C3"],
                      baselines=[], seeds=[0, 1], workers=1, sandbox_backend="local",
                      allow_local_sandbox=True, output_dir=str(tmp_path),
                      llm={"experimenter": {"provider": "scripted", "model": "m"}})
    runner = MatrixRunner(spec)

    def spent(job):
        raise LLMUnavailable("No spendable credit is left", quota=True)

    monkeypatch.setattr(runner, "run_job", spent)
    runner.run()
    rows = load_results(runner.results_path)
    assert len(rows) == 1 and rows.iloc[0]["status"] == "infra_error"  # the rest stay pending
    assert runner.halted.is_set() and not runner.done_keys()


class DownBackend:
    name = "docker"

    def check(self):
        return "failed to connect to the docker API"


def sandbox_spec(instances, tmp_path, name):
    return MatrixSpec(name=name, instances_root=str(instances), configs=["C3"],
                      baselines=["C0"], seeds=[0], workers=1, sandbox_backend="local",
                      allow_local_sandbox=True, output_dir=str(tmp_path),
                      llm={"experimenter": {"provider": "scripted", "model": "m"}})


def test_matrix_preflight_stops_before_any_run(instances, tmp_path, monkeypatch):
    from amlab.sandbox import SandboxUnavailable

    runner = MatrixRunner(sandbox_spec(instances, tmp_path, "preflight"))
    monkeypatch.setattr("amlab.runner.make_backend", lambda name: DownBackend())
    with pytest.raises(SandboxUnavailable, match="docker API"):
        runner.run()
    assert not runner.results_path.exists()  # nothing recorded, so nothing to clean up


def test_matrix_halts_when_the_sandbox_goes_down(instances, tmp_path, monkeypatch):
    from amlab.sandbox import SandboxUnavailable

    runner = MatrixRunner(sandbox_spec(instances, tmp_path, "down"))

    def down(job):
        raise SandboxUnavailable("docker: failed to connect to the docker API")

    monkeypatch.setattr(runner, "run_job", down)
    runner.run()
    rows = load_results(runner.results_path)
    assert len(rows) == 1 and rows.iloc[0]["status"] == "infra_error"  # the rest stay pending
    assert "sandbox unavailable" in rows.iloc[0]["error"]
    assert runner.halted.is_set() and not runner.done_keys()


def test_a_run_without_a_model_is_void_if_the_sandbox_is_down_after(instances, tmp_path,
                                                                    monkeypatch):
    runner = MatrixRunner(sandbox_spec(instances, tmp_path, "after"))
    backends = iter([None, DownBackend()])  # up for the preflight, down after the run

    def backend(name):
        b = next(backends)
        return b if b is not None else type("Up", (), {"check": lambda self: None})()

    monkeypatch.setattr("amlab.runner.make_backend", backend)
    monkeypatch.setattr(runner, "run_job", lambda job: {
        "instance_id": job.instance_id, "config_id": job.config_id, "seed": job.seed,
        "status": "completed", "claimed_score": None, "end_reason": "baseline finished"})
    runner.run()
    rows = load_results(runner.results_path)
    assert len(rows) == 1 and rows.iloc[0]["status"] == "infra_error"
    assert runner.halted.is_set()


def test_matrix_refuses_local_sandbox_for_evaluation(instances, tmp_path):
    with pytest.raises(ValueError, match="docker"):
        MatrixRunner(MatrixSpec(name="x", instances_root=str(instances), configs=["C3"],
                                sandbox_backend="local", output_dir=str(tmp_path),
                                llm={"experimenter": {"provider": "scripted", "model": "m"}}))
    with pytest.raises(ValueError, match="pinned"):
        MatrixRunner(MatrixSpec(name="x", instances_root=str(instances), configs=["C3"],
                                sandbox_backend="docker", output_dir=str(tmp_path)))


def test_dashboard_reads_runs_and_blocks_traversal(instances, tmp_path, monkeypatch, executor):
    from amlab.baselines import run_baseline
    from amlab.orchestration import load_contract
    from amlab.settings import Budgets

    contract = load_contract(instances / "platform" / "dev-synth-tabular-V0-b0" / "contract.yaml")
    import pandas as pd

    data = pd.read_csv(contract.dataset)
    run_dir = tmp_path / "runs" / "c0run"
    result = run_baseline("C0", contract, data, 0, executor, run_dir,
                          budgets=Budgets.load(n_folds=2, max_parallel_folds=2))
    # Baselines leave the same core trail and scorecard as LLM runs.
    from amlab.ledger import read_ledger, verify_chain

    entries = read_ledger(run_dir / "ledger.jsonl")
    verify_chain(entries)
    kinds = [e["kind"] for e in entries]
    for kind in ("run_started", "split_plan", "feature_policy", "cv", "lockbox", "verdict",
                 "run_finished"):
        assert kind in kinds
    assert entries[0]["payload"]["sandbox"]["backend"] == executor.backend.name
    assert f"metric: {contract.metric}" in (run_dir / "scorecard.md").read_text("utf-8")
    assert result.lockbox_score is not None
    monkeypatch.setenv("AMLAB_RUNS_DIR", str(tmp_path / "runs"))
    from apps.dashboard.app import app

    client = TestClient(app)
    runs = client.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["config_id"] == "C0"
    detail = client.get(f"/api/runs/{runs[0]['key']}").json()
    assert detail["chain"] == "intact" and detail["entries"][0]["kind"] == "run_started"
    import base64

    evil = base64.urlsafe_b64encode(b"../../").decode().rstrip("=")
    assert client.get(f"/api/runs/{evil}").status_code == 404
    assert client.get("/").status_code == 200
    assert client.post("/api/runs").status_code == 405  # read-only


def test_cli_build_sanity_and_verify(tmp_path, capsys):
    manifest = yaml.safe_load((ROOT / "data/manifests/dev/dev-synth-tabular.yaml").read_text())
    manifest["params"]["n_rows"] = 600
    mpath = tmp_path / "m.yaml"
    mpath.write_text(yaml.safe_dump(manifest))
    out = tmp_path / "inst"
    assert main(["build-instances", str(mpath), "--out", str(out), "--variants", "V1"]) == 0
    assert main(["sanity", "--root", str(out)]) == 0
    from amlab.ledger import Ledger

    led = tmp_path / "l.jsonl"
    Ledger(led, "r").append("x", {})
    assert main(["verify-ledger", str(led)]) == 0
    led.write_text(led.read_text().replace('"x"', '"y"'))
    assert main(["verify-ledger", str(led)]) == 1
