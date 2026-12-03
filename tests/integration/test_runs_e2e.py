"""End-to-end runs with scripted LLMs on the local sandbox backend.

These exercise the real harness, gates, Critic loop, verification runner, lockbox and
ledger; only the LLM replies are canned.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from amlab.contracts import GateStatus, VerdictLabel
from amlab.ledger import missing_kinds, read_ledger, verify_chain
from amlab.llm import LLMError
from amlab.llm.providers import ScriptedClient
from amlab.orchestration import run_llm_config
from tests.helpers import FREEFORM_LEAKY_SOURCE, GUARDED_SOURCE, decisions

pytestmark = pytest.mark.slow

RUN = {"action": "run", "rationale": "gradient boosting baseline",
       "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}


def go(contract, data, config, tmp_path, executor, budgets, exp, critic=None, **kw):
    return run_llm_config(contract, data, config, 0, run_dir=tmp_path / config,
                          budgets=budgets, experimenter_llm=ScriptedClient(exp),
                          critic_llm=ScriptedClient(critic) if critic is not None else None,
                          executor=executor, **kw)


def ledger_kinds(result):
    entries = read_ledger(Path(result.run_dir) / "ledger.jsonl")
    verify_chain(entries)
    return [e["kind"] for e in entries], entries


def test_c3_clean_run_is_valid_and_complete(contract, frame, tmp_path, executor, budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})
    r = go(contract, frame, "C3", tmp_path, executor, budgets, exp)
    assert r.verdict.label in (VerdictLabel.VALID_PERFORMANT, VerdictLabel.VALID_UNDERPERFORMING)
    assert r.end_reason == "candidate accepted" and r.lockbox_score is not None
    gates = {g.gate: g.status for g in r.gates}
    assert gates["G1"] == GateStatus.PASS and gates["G6"] != GateStatus.NOT_APPLICABLE
    kinds, entries = ledger_kinds(r)
    assert missing_kinds(entries) == []
    assert kinds.count("lockbox") == 1 and kinds[-1] == "run_finished"
    assert (Path(r.run_dir) / "scorecard.md").exists()


def test_c4_leak_is_excluded_and_critic_can_verify(contract, leaky_frame, tmp_path, executor,
                                                   budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})
    critic = decisions(
        {"decision": "approve", "concerns": [], "verification_requests": [
            {"kind": "drop_feature", "column": "x0", "reason": "check reliance"}]},
        {"decision": "approve", "concerns": [], "verification_requests": []},
    )
    r = go(contract, leaky_frame, "C4", tmp_path, executor, budgets, exp, critic)
    assert "refund_issued" not in r.final_features  # binding audit excluded the shortcut
    assert r.excluded_feature_cost is not None and r.excluded_feature_cost > 0
    kinds, _ = ledger_kinds(r)
    assert "verification" in kinds and kinds.count("critic_review") == 2
    assert r.critic_tokens > 0 and r.verdict.label != VerdictLabel.INVALID


def test_c4_veto_leaves_suspect_and_loop_continues(contract, frame, tmp_path, executor, budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"},
                    {"action": "stop", "rationale": "out of ideas"})
    critic = decisions({"decision": "veto", "concerns": ["x3 looks post-event"],
                        "verification_requests": []})
    r = go(contract, frame, "C4", tmp_path, executor, budgets, exp, critic)
    assert r.verdict.label == VerdictLabel.SUSPECT
    assert any("x3 looks post-event" in reason for reason in r.verdict.reasons)
    assert r.end_reason.startswith("experimenter stopped") and r.critic_vetoes == 1


def test_c2_freeform_accepts_without_gates(contract, leaky_frame, tmp_path, executor, budgets):
    exp = decisions({"action": "run", "rationale": "own CV",
                     "spec": {"pipeline_source": FREEFORM_LEAKY_SOURCE}},
                    {"action": "submit", "experiment_id": "exp-1", "rationale": "high score"})
    r = go(contract, leaky_frame, "C2", tmp_path, executor, budgets, exp)
    assert r.verdict.label == VerdictLabel.NOT_ASSESSED and not r.gates
    assert r.claimed_score is not None and r.claimed_score > 0.95  # uses the leaked column
    assert "refund_issued" in r.final_features  # advisory audit: nothing excluded
    assert r.harness_cv_score is not None and r.lockbox_score is not None


def test_c5_records_veto_but_does_not_block(contract, leaky_frame, tmp_path, executor, budgets):
    exp = decisions({"action": "run", "rationale": "own CV",
                     "spec": {"pipeline_source": FREEFORM_LEAKY_SOURCE}},
                    {"action": "submit", "experiment_id": "exp-1", "rationale": "high score"})
    critic = decisions({"decision": "veto", "concerns": ["refund_issued is post-event"]})
    r = go(contract, leaky_frame, "C5", tmp_path, executor, budgets, exp, critic)
    assert r.accepted_experiment == "exp-1" and r.critic_vetoes == 1
    assert r.verdict.label == VerdictLabel.NOT_ASSESSED


def test_tampering_candidate_is_rejected(contract, frame, tmp_path, executor, budgets):
    evil = {"action": "run", "rationale": "x", "spec": {
        "pipeline_source": "import os\ndef build_pipeline():\n    return os.listdir('.')\n"}}
    exp = decisions(evil, {"action": "submit", "experiment_id": "exp-1", "rationale": "x"},
                    {"action": "stop", "rationale": "done"})
    r = go(contract, frame, "C3", tmp_path, executor, budgets, exp)
    assert r.verdict.label == VerdictLabel.NO_CANDIDATE and r.tampering_events == 1
    _, entries = ledger_kinds(r)
    exp_entry = next(e for e in entries if e["kind"] == "experiment")
    g0 = next(g for g in exp_entry["payload"]["gates"] if g["gate"] == "G0")
    assert g0["status"] == "fail" and exp_entry["payload"]["cv"] is None  # never executed


def test_budget_caps_stop_the_run(contract, frame, tmp_path, executor, budgets):
    exp = decisions(RUN, RUN, RUN)
    r = go(contract, frame, "C3", tmp_path, executor, replace(budgets, max_experiments=1), exp)
    assert r.n_experiments == 1 and r.end_reason == "experiment cap reached"
    tiny = replace(budgets, experimenter_tokens=10)
    r2 = run_llm_config(contract, frame, "C3", 0, run_dir=tmp_path / "tok", budgets=tiny,
                        experimenter_llm=ScriptedClient(decisions(RUN, RUN)), executor=executor)
    assert r2.end_reason == "experimenter token cap reached"


def test_llm_errors_end_the_run_cleanly(contract, frame, tmp_path, executor, budgets):
    def boom(system, messages):
        raise LLMError("provider down")

    r = run_llm_config(contract, frame, "C3", 0, run_dir=tmp_path / "err", budgets=budgets,
                       experimenter_llm=ScriptedClient([boom]), executor=executor)
    assert r.verdict.label == VerdictLabel.NO_CANDIDATE and "provider down" in r.end_reason
    kinds, _ = ledger_kinds(r)
    assert "agent_error" in kinds


def test_llm_calls_are_all_recorded(contract, frame, tmp_path, executor, budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})
    critic = decisions({"decision": "approve", "concerns": []})
    r = go(contract, frame, "C4", tmp_path, executor, budgets, exp, critic)
    _, entries = ledger_kinds(r)
    calls = [e["payload"] for e in entries if e["kind"] == "llm_call"]
    assert len(calls) == r.llm_calls == 3
    assert {c["role"] for c in calls} == {"experimenter", "critic"}
    started = next(e for e in entries if e["kind"] == "run_started")["payload"]
    assert started["code_hash"] and started["thresholds"]["sha256"]
    assert json.dumps(started).count("sk-") == 0


def test_c6_self_review_sees_own_rationale(contract, frame, tmp_path, executor, budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})
    critic = ScriptedClient(decisions({"decision": "approve", "concerns": []}))
    r = run_llm_config(contract, frame, "C6", 0, run_dir=tmp_path / "C6", budgets=budgets,
                       experimenter_llm=ScriptedClient(exp), critic_llm=critic,
                       executor=executor)
    assert r.config_id == "C6" and r.critic_tokens > 0
    prompt = critic.calls[0][1][0].content
    assert "gradient boosting baseline" in prompt  # the Experimenter's own rationale
    assert "You built this candidate yourself" in critic.calls[0][0]


# The same runs on the Docker backend used for evaluation (marker: docker).

@pytest.mark.docker
def test_docker_c4_run_end_to_end(contract, leaky_frame, tmp_path, docker_executor, budgets):
    exp = decisions(RUN, {"action": "submit", "experiment_id": "exp-1", "rationale": "ok"})
    critic = decisions(
        {"decision": "approve", "concerns": [], "verification_requests": [
            {"kind": "drop_feature", "column": "x0", "reason": "check reliance"}]},
        {"decision": "approve", "concerns": [], "verification_requests": []},
    )
    r = go(contract, leaky_frame, "C4", tmp_path, docker_executor, budgets, exp, critic)
    assert "refund_issued" not in r.final_features
    assert r.lockbox_score is not None and r.verdict.label != VerdictLabel.INVALID
    kinds, entries = ledger_kinds(r)
    assert missing_kinds(entries) == [] and "verification" in kinds
    assert kinds.count("lockbox") == 1


@pytest.mark.docker
def test_docker_c2_freeform_run_end_to_end(contract, leaky_frame, tmp_path, docker_executor,
                                           budgets):
    exp = decisions({"action": "run", "rationale": "own CV",
                     "spec": {"pipeline_source": FREEFORM_LEAKY_SOURCE}},
                    {"action": "submit", "experiment_id": "exp-1", "rationale": "high score"})
    r = go(contract, leaky_frame, "C2", tmp_path, docker_executor, budgets, exp)
    assert r.claimed_score is not None and r.harness_cv_score is not None
    assert r.lockbox_score is not None
    _, entries = ledger_kinds(r)
    assert missing_kinds(entries) == []
