"""Stretch features: routing, approval, explainability constraint, notes, memory, cost."""

from __future__ import annotations

import json
import threading
import time

import pytest

from amlab.agents.common import contract_summary
from amlab.assist import (
    ConsoleApprover,
    ExperienceMemory,
    FileApprover,
    NoteRetriever,
    RoutedClient,
    RoutingPolicy,
    dataset_signature,
    estimators_in,
    render_guidance,
)
from amlab.assist.knowledge import load_notes
from amlab.contracts import GoalContract
from amlab.gates.interpretability import interpretability_problems
from amlab.ledger import Ledger
from amlab.llm import ChatMessage
from amlab.llm.providers import ScriptedClient
from amlab.reporting import cost_report, render_cost_report


def test_routing_policy_escalates_on_plan_setback_and_final_turns():
    p = RoutingPolicy(final_turns=2)
    assert p.choose(n_experiments=0, experiments_left=8, last_status=None,
                    last_flagged=False)[0] == "strong"
    assert p.choose(n_experiments=2, experiments_left=6, last_status="ok",
                    last_flagged=False)[0] == "cheap"
    assert p.choose(n_experiments=2, experiments_left=6, last_status="error",
                    last_flagged=False)[0] == "strong"
    assert p.choose(n_experiments=2, experiments_left=6, last_status="ok",
                    last_flagged=True)[0] == "strong"
    assert p.choose(n_experiments=6, experiments_left=2, last_status="ok",
                    last_flagged=False)[0] == "strong"


def test_routed_client_delegates_to_the_chosen_tier():
    cheap, strong = ScriptedClient(["c"], model="small"), ScriptedClient(["s"], model="big")
    router = RoutedClient(cheap=cheap, strong=strong)
    assert router.model == "big"
    router.use("cheap")
    assert router.model == "small"
    assert router.complete("sys", [ChatMessage("user", "q")]).text == "c"
    router.use("strong")
    assert router.complete("sys", [ChatMessage("user", "q")]).text == "s"
    assert router.calls == {"cheap": 1, "strong": 1}


@pytest.mark.parametrize(("source", "ok"), [
    ("from sklearn.linear_model import LogisticRegression\n"
     "def build_pipeline():\n    return LogisticRegression(max_iter=200)\n", True),
    ("from sklearn.tree import DecisionTreeClassifier\n"
     "def build_pipeline():\n    return DecisionTreeClassifier(max_depth=3)\n", True),
    ("from sklearn.tree import DecisionTreeClassifier\n"
     "def build_pipeline():\n    return DecisionTreeClassifier()\n", False),
    ("from sklearn.tree import DecisionTreeClassifier\n"
     "def build_pipeline():\n    return DecisionTreeClassifier(max_depth=12)\n", False),
    ("from sklearn.ensemble import RandomForestClassifier\n"
     "def build_pipeline():\n    return RandomForestClassifier()\n", False),
    ("import sklearn.ensemble as e\n"
     "def build_pipeline():\n    return e.HistGradientBoostingClassifier()\n", False),
    ("import lightgbm\n"
     "def build_pipeline():\n    return lightgbm.LGBMClassifier()\n", False),
])
def test_interpretability_check(source, ok):
    assert (interpretability_problems(source, max_tree_depth=5) == []) is ok


def test_contract_summary_states_the_explainability_rule():
    c = GoalContract(dataset="d.csv", target="y", task="binary", metric="roc_auc",
                     success_threshold=0.7,
                     constraints={"interpretable_only": True, "max_tree_depth": 4})
    assert "interpretable models only" in contract_summary(c)
    assert "max_depth of at most 4" in contract_summary(c)
    plain = c.model_copy(update={"constraints": c.constraints.model_copy(
        update={"interpretable_only": False})})
    assert "interpretable" not in contract_summary(plain)


def test_note_retrieval_finds_the_relevant_note():
    notes = load_notes()
    assert len(notes) >= 10 and all(n.body for n in notes)
    hits = NoteRetriever(notes).search("column recorded after the outcome target leakage")
    assert hits and "leakage" in hits[0].title.lower()
    assert NoteRetriever(notes).search("") == []
    entity = NoteRetriever(notes).search("customer id entity grouped split", k=1)
    assert entity and "Entities" in entity[0].title


def test_memory_recalls_same_dataset_first(tmp_path):
    mem = ExperienceMemory(tmp_path / "m.jsonl")
    sig = dataset_signature(["a", "b", "y"], "y", "binary")
    assert sig == dataset_signature(["b", "a", "y"], "y", "binary")
    mem.remember({"signature": "other", "target": "y", "task": "binary", "verdict": "x"})
    mem.remember({"signature": sig, "target": "y", "task": "binary", "verdict": "v1",
                  "lessons": ["G4 Suspect: one feature dominates"], "estimators": ["LR"]})
    mem.remember({"signature": "far", "target": "z", "task": "multiclass", "verdict": "x"})
    (tmp_path / "m.jsonl").open("a").write("not json\n")
    got = mem.recall(sig, "y", "binary")
    assert [r["signature"] for r in got] == [sig, "other"] and got[0]["same_dataset"]
    text = render_guidance([], got)
    assert "this dataset" in text and "one feature dominates" in text


def test_estimators_in_source():
    src = "from sklearn.linear_model import LogisticRegression\nLogisticRegression()\n" \
          "HistGradientBoostingClassifier()"
    assert estimators_in(src) == ["HistGradientBoostingClassifier", "LogisticRegression"]
    assert estimators_in(None) == []


def test_console_approver():
    shown = []
    yes = ConsoleApprover(ask=lambda _: "y", show=shown.append)
    req = {"experiment_id": "exp-1", "metric": "roc_auc", "score": 0.8, "features": ["a"],
           "gates": [{"gate": "G4", "status": "Pass", "summary": "ok"}], "critic": None}
    assert yes.request(req).approved and "exp-1" in shown[0]
    answers = iter(["n", "uses a post-event column"])
    no = ConsoleApprover(ask=lambda _: next(answers), show=lambda _: None)
    decision = no.request(req)
    assert not decision.approved and decision.note == "uses a post-event column"


def test_file_approver_reads_the_answer_and_times_out(tmp_path):
    approver = FileApprover(tmp_path, timeout_s=5, poll_s=0.02)

    def answer():
        for _ in range(200):
            if (tmp_path / "exp-2.request.json").exists():
                (tmp_path / "exp-2.response.json").write_text(
                    json.dumps({"approved": True, "note": "fine"}))
                return
            time.sleep(0.01)

    t = threading.Thread(target=answer)
    t.start()
    decision = approver.request({"experiment_id": "exp-2"})
    t.join()
    assert decision.approved and decision.note == "fine"
    late = FileApprover(tmp_path, timeout_s=0.1, poll_s=0.02).request({"experiment_id": "x"})
    assert not late.approved and late.reviewer == "timeout"


def test_cost_report_prices_calls_per_model(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", "r1")
    price = {"input_per_1m": 2.0, "output_per_1m": 10.0, "currency": "EGP"}
    ledger.append("run_started", {"config": {"config_id": "C4"}, "llm": {
        "experimenter": {"model": "big", "pricing": price},
        "experimenter_cheap": {"model": "small", "pricing": {**price, "output_per_1m": 1.0}},
        "critic": {"model": "big", "pricing": price}}})
    for role, model, i, o in [("experimenter", "big", 1_000_000, 100_000),
                              ("experimenter", "small", 1_000_000, 1_000_000),
                              ("critic", "big-2026", 500_000, 0)]:
        ledger.append("llm_call", {"role": role, "model": model, "input_tokens": i,
                                   "output_tokens": o, "latency_s": 1.0, "error": None})
    ledger.append("routing", {"tier": "cheap"})
    ledger.append("routing", {"tier": "strong"})
    report = cost_report(tmp_path / "ledger.jsonl")
    costs = {(r["role"], r["model"]): r["cost"] for r in report["rows"]}
    assert costs[("experimenter", "big")] == pytest.approx(3.0)
    assert costs[("experimenter", "small")] == pytest.approx(3.0)
    assert costs[("critic", "big-2026")] == pytest.approx(1.0)  # matched by prefix
    assert report["total_cost"] == pytest.approx(7.0) and report["currency"] == "EGP"
    assert report["routing"] == {"cheap": 1, "strong": 1}
    assert "7.0000 EGP" in render_cost_report(report)


def test_cost_report_without_prices(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", "r1")
    ledger.append("run_started", {"config": {"config_id": "C2"}, "llm": {
        "experimenter": {"model": "m"}}})
    ledger.append("llm_call", {"role": "experimenter", "model": "m", "input_tokens": 10,
                               "output_tokens": 5, "latency_s": 0.1, "error": None})
    report = cost_report(tmp_path / "ledger.jsonl")
    assert report["total_cost"] is None and report["total_tokens"] == 15
    assert "not priced" in render_cost_report(report)


def test_cohen_kappa_and_audit_sample(tmp_path):
    import pandas as pd

    from amlab.reporting.audit import agreement, cohen_kappa, sample_runs, write_sheet

    assert cohen_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) == 1.0
    assert cohen_kappa(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"]) == 0.0
    assert cohen_kappa(["", ""], ["yes", "no"]) is None
    rows = pd.DataFrame([
        {"run_id": f"r{i}", "instance_id": f"i{i % 3}", "config_id": c, "variant": v,
         "seed": i, "status": "completed", "run_dir": str(tmp_path / f"r{i}")}
        for i, (c, v) in enumerate([(c, v) for c in ("C2", "C4", "C0") for v in ("V0", "V1")]
                                   * 4)])
    sample = sample_runs(rows, n=6, seed=1)
    assert len(sample) == 6 and "C0" not in set(sample["config_id"])
    assert set(map(tuple, sample[["config_id", "variant"]].drop_duplicates().values)) == {
        ("C2", "V0"), ("C2", "V1"), ("C4", "V0"), ("C4", "V1")}
    a, b = write_sheet(sample, tmp_path / "sheet.csv")
    for path, answers in ((a, ["yes"] * 6), (b, ["yes"] * 5 + ["no"])):
        sheet = pd.read_csv(path, dtype=str)
        sheet["accepted_model_valid"] = answers
        sheet.to_csv(path, index=False)
    result = agreement(a, b)
    assert result["n_runs"] == 6 and len(result["accepted_model_valid"]["disagreements"]) == 1


def test_timeline_shows_the_refusal_note_and_the_extra_try():
    from amlab.client.analysis import timeline

    entries = [
        {"kind": "human_approval", "ts": None,
         "payload": {"approved": False, "note": "drop region", "reviewer": "dashboard"}},
        {"kind": "budget_extended", "ts": None, "payload": {"extra_experiments": 1}},
        {"kind": "human_approval", "ts": None,
         "payload": {"approved": False, "note": "no answer within 900s", "reviewer": "timeout"}},
    ]
    items = timeline(entries, "roc_auc")
    assert items[0]["detail"] == "Your note: drop region"
    assert "change its approach" in items[0]["text"]
    assert "one more experiment" in items[1]["text"].lower()
    assert "detail" not in items[2]  # a timeout has no note from the person


def test_what_if_slider_steps_are_round_numbers():
    from amlab.client.analysis import _nice_step

    assert _nice_step(116.0215) == 2.0
    assert _nice_step(1.0) == 0.01
    assert _nice_step(0.37) == 0.005
