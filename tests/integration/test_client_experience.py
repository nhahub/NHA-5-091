"""Client experience: data health, goal drafting, results page, scoring and download."""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest
import yaml

from amlab.client import (
    build_package,
    build_report,
    estimate,
    live_status,
    profile_dataset,
    refine_with_llm,
    rule_draft,
    score_rows,
    target_report,
)
from amlab.client.analysis import coerce_rows
from amlab.llm.providers import ScriptedClient
from amlab.orchestration import run_llm_config
from tests.helpers import GUARDED_SOURCE, decisions, make_frame

RUN = {"action": "run", "rationale": "boosting baseline",
       "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}
SUBMIT = {"action": "submit", "experiment_id": "exp-1", "rationale": "best so far"}
APPROVE = {"decision": "approve", "concerns": [], "verification_requests": []}


def test_profile_and_target_report_flag_ids_gaps_and_shortcuts():
    frame = make_frame(leak=0.995)
    frame["customer_id"] = range(len(frame))
    frame.loc[:200, "x3"] = None
    profile = profile_dataset(frame)
    cols = {c["name"]: c for c in profile["columns"]}
    assert cols["customer_id"]["id_like"] and cols["x0"]["histogram"]["counts"]
    assert cols["segment"]["top"]["values"] and cols["x3"]["missing"] > 0.3
    texts = " ".join(w["text"] for w in profile["warnings"])
    assert "looks like an ID" in texts and "empty" in texts
    report = target_report(frame, "label")
    assert report["n_classes"] == 2 and sum(c["count"] for c in report["classes"]) == len(frame)
    assert [s["column"] for s in report["shortcuts"]] == ["refund_issued"]


def test_rule_draft_reads_the_goal_and_blocks_after_event_columns():
    frame = make_frame(leak=0.995).rename(columns={"label": "churned"})
    frame["signup_date"] = pd.date_range("2024-01-01", periods=len(frame), freq="D").astype(str)
    profile = profile_dataset(frame)
    shortcuts = target_report(frame, "churned")["shortcuts"]
    draft = rule_draft(frame, "Which customers churned last month?", profile, shortcuts)
    assert draft["target"] == "churned" and draft["task"] == "binary"
    assert draft["metric"] == "roc_auc" and 0 < draft["success_threshold"] < 1
    assert draft["time_column"] == "signup_date"
    assert [b["column"] for b in draft["unavailable"]] == ["refund_issued"]
    assert estimate("fast")["tokens"] < estimate("balanced")["tokens"]
    assert estimate("balanced", 16)["tokens"] == 60_000
    assert estimate("balanced", 40)["tokens"] > estimate("balanced", 8)["tokens"]
    assert estimate("balanced", 16)["minutes_high"] >= 40
    assert estimate("balanced", 4)["minutes_high"] >= 10


def test_llm_refinement_keeps_only_valid_fields():
    frame = make_frame()
    profile = profile_dataset(frame)
    draft = rule_draft(frame, "predict label", profile)
    answer = {"target": "label", "metric": "accuracy", "success_threshold": 7,
              "unavailable": [{"column": "x5", "reason": "recorded after the sale"},
                              {"column": "nope", "reason": "made up"}],
              "time_column": "not-a-column", "explanation": "Accuracy is easy to read."}
    llm = ScriptedClient([f"Sure: {json.dumps(answer)}"])
    out, tokens = refine_with_llm(llm, frame, "predict label", profile, draft, lambda t: [])
    assert out["metric"] == "accuracy" and out["success_threshold"] == draft["success_threshold"]
    assert [b["column"] for b in out["unavailable"]] == ["x5"]
    assert out["time_column"] is None and out["source"] == "ai" and tokens >= 0
    assert out["summary"] == "Accuracy is easy to read."


@pytest.fixture
def finished_run(tmp_path, contract, budgets, executor):
    data = tmp_path / "churn.csv"
    make_frame().to_csv(data, index=False)
    contract = contract.model_copy(update={"dataset": str(data)})
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "contract.yaml").write_text(yaml.safe_dump(contract.model_dump(mode="json")))
    run_llm_config(contract, pd.read_csv(data), "C4", 0, run_dir=run_dir, budgets=budgets,
                   experimenter_llm=ScriptedClient(decisions(RUN, SUBMIT)),
                   critic_llm=ScriptedClient(decisions(APPROVE)), executor=executor)
    return run_dir


@pytest.mark.slow
def test_results_page_scoring_and_download(finished_run, executor):
    live = live_status(finished_run)
    assert live["done"] and live["experiments"][0]["model"] == "Gradient boosting"
    assert any("hidden test data" in t["text"] for t in live["timeline"])

    report = build_report(finished_run, executor)
    assert report["has_model"] and report["verdict"]["tone"] in ("success", "warning")
    assert report["holdout_score"] == pytest.approx(report["real"], abs=1e-4)
    assert len(report["confusion"]) == 2 and sum(map(sum, report["confusion"])) == \
        report["n_holdout"]
    assert {r["feature"] for r in report["importance"]} == set(report["features"])
    assert report["binary"]["thresholds"][0]["flagged"] == 1.0
    assert [c["gate"] for c in report["checks"]][:2] == ["G0", "G1"]
    inputs = {i["name"]: i for i in report["inputs"]}
    assert inputs["segment"]["kind"] == "category" and inputs["x0"]["kind"] == "number"

    rows = make_frame(n=20, seed=3).drop(columns=["label"])
    scored = score_rows(finished_run, rows, executor)
    assert len(scored) == 20 and set(scored["prediction"]) <= {"0", "1"}
    assert scored[["probability_0", "probability_1"]].sum(axis=1).round(4).eq(1).all()
    with pytest.raises(ValueError, match="missing columns"):
        score_rows(finished_run, rows.drop(columns=["x0"]), executor)

    blob = build_package(finished_run)
    names = set(zipfile.ZipFile(io.BytesIO(blob)).namelist())
    assert {"model/model.pkl", "model/predict.py", "model/agent_pipeline.py",
            "model/requirements.txt", "model/report.html", "model/features.json"} <= names


@pytest.mark.slow
def test_downloaded_predict_script_runs_on_its_own(finished_run, executor, tmp_path):
    import subprocess
    import sys

    build_report(finished_run, executor)
    folder = tmp_path / "unzipped"
    zipfile.ZipFile(io.BytesIO(build_package(finished_run))).extractall(folder)
    rows = make_frame(n=15, seed=4).drop(columns=["label"])
    rows.to_csv(tmp_path / "new.csv", index=False)
    out = subprocess.run([sys.executable, str(folder / "model" / "predict.py"),
                          str(tmp_path / "new.csv"), str(tmp_path / "pred.csv")],
                         capture_output=True, text=True, cwd=folder / "model", check=False)
    assert out.returncode == 0, out.stderr
    pred = pd.read_csv(tmp_path / "pred.csv")
    assert len(pred) == 15 and "prediction" in pred
    # same numbers as the sandboxed scoring
    sandboxed = score_rows(finished_run, rows, executor)
    assert (pred["probability_1"] - sandboxed["probability_1"]).abs().max() < 1e-4


def test_coerce_rows_matches_training_types():
    train = pd.DataFrame({"n": [1, 2, 3], "f": [0.5, 1.5, 2.0], "c": ["a", "b", "a"]})
    rows = pd.DataFrame({"n": ["4"], "f": ["2.5"], "c": [1], "extra": [0]})
    out = coerce_rows(rows, train, ["n", "f", "c"])
    assert out["n"].dtype == train["n"].dtype and out["f"].dtype.kind == "f"
    assert out["c"].iloc[0] == "1" and list(out.columns) == ["n", "f", "c"]


def test_report_html_is_standalone(finished_run, executor):
    from amlab.client import render_report_html

    html = render_report_html(build_report(finished_run, executor))
    assert "<script" not in html and "http" not in html.split("<main>")[1]
    assert "Trust checks" in html and "Models compared" in html
