"""Stretch features in a real (scripted-LLM) run: routing, approval, notes, memory, cost
report, and the explainability constraint in G8."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from amlab.assist import ApprovalDecision, Assist, ExperienceMemory, NoteRetriever
from amlab.contracts import VerdictLabel
from amlab.ledger import read_ledger, verify_chain
from amlab.llm import LLMConfig
from amlab.llm.providers import ScriptedClient
from amlab.orchestration import run_llm_config
from tests.helpers import GUARDED_SOURCE, decisions

pytestmark = pytest.mark.slow

RUN = {"action": "run", "rationale": "boosting baseline",
       "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}
SUBMIT = {"action": "submit", "experiment_id": "exp-1", "rationale": "best so far"}
SUBMIT_2 = {"action": "submit", "experiment_id": "exp-2", "rationale": "the reworked one"}
REWORKED = {"action": "run", "rationale": "simpler, as asked",
            "spec": {"features": None,
                     "pipeline_source": GUARDED_SOURCE + "\n# reworked after the refusal\n"}}
APPROVE = {"decision": "approve", "concerns": [], "verification_requests": []}


class ScriptedApprover:
    def __init__(self, *answers: bool) -> None:
        self.answers = list(answers)
        self.requests: list[dict] = []

    def request(self, request):
        self.requests.append(request)
        ok = self.answers.pop(0)
        return ApprovalDecision(ok, "" if ok else "want a simpler model", reviewer="test")


def kinds(run_dir):
    entries = read_ledger(Path(run_dir) / "ledger.jsonl")
    verify_chain(entries)
    return entries


def test_assisted_run_routes_asks_and_remembers(contract, frame, tmp_path, executor, budgets,
                                                monkeypatch):
    # after the refusal, the refused experiment can't come back: the agent runs a new one
    strong = ScriptedClient(decisions(RUN, REWORKED, SUBMIT_2), model="strong-model")
    cheap = ScriptedClient(decisions(SUBMIT), model="cheap-model")
    monkeypatch.setattr("amlab.orchestration.api.build_client",
                        lambda cfg, role, allow_cache=False: cheap)
    approver = ScriptedApprover(False, True)
    memory = ExperienceMemory(tmp_path / "memory.jsonl")
    assist = Assist(approver=approver, notes=NoteRetriever(), memory=memory)
    result = run_llm_config(
        contract, frame, "C4", 0, run_dir=tmp_path / "run", budgets=budgets,
        experimenter_llm=strong, critic_llm=ScriptedClient(decisions(APPROVE, APPROVE)),
        executor=executor, assist=assist,
        cheap_config=LLMConfig(provider="scripted", model="cheap-model"))

    assert result.verdict.label in (VerdictLabel.VALID_PERFORMANT,
                                    VerdictLabel.VALID_UNDERPERFORMING)
    entries = kinds(result.run_dir)
    tiers = [e["payload"]["tier"] for e in entries if e["kind"] == "routing"]
    assert tiers == ["strong", "cheap", "strong", "strong"]  # plan, routine, refusal, final
    approvals = [e["payload"]["approved"] for e in entries if e["kind"] == "human_approval"]
    assert approvals == [False, True] and len(approver.requests) == 2
    outcomes = [e["payload"]["outcome"] for e in entries if e["kind"] == "submission"]
    assert outcomes[0].startswith("refused by the human reviewer") and outcomes[-1] == "accepted"
    started = entries[0]["payload"]
    assert started["assist"]["approval"] == "ScriptedApprover"
    assert started["llm"]["experimenter_cheap"]["model"] == "cheap-model"
    first_prompt = strong.calls[0][1][0].content
    assert "Reference notes (advisory" in first_prompt
    assert "Feedback from the person" not in first_prompt
    after_refusal = strong.calls[1][1][0].content
    assert "Feedback from the person who will use the model" in after_refusal
    assert "exp-1 was refused: want a simpler model" in after_refusal
    # cost report written next to the scorecard, with both Experimenter models
    report = json.loads((Path(result.run_dir) / "cost_report.json").read_text())
    models = {(r["role"], r["model"]) for r in report["rows"]}
    assert {("experimenter", "strong-model"), ("experimenter", "cheap-model")} <= models
    assert report["routing"] == {"strong": 3, "cheap": 1}

    # memory: the lesson is recalled by the next run on the same dataset
    recs = memory.records()
    assert len(recs) == 1 and recs[0]["verdict"] == result.verdict.label.value
    second = ScriptedClient(decisions({"action": "stop", "rationale": "done"}))
    run_llm_config(contract, frame, "C3", 0, run_dir=tmp_path / "run2", budgets=budgets,
                   experimenter_llm=second, executor=executor,
                   assist=Assist(memory=memory))
    assert "Lessons from earlier runs" in second.calls[0][1][0].content
    recall = [e for e in kinds(tmp_path / "run2") if e["kind"] == "memory_recall"]
    assert recall[0]["payload"]["records"] == 1


def test_refused_experiment_cannot_be_resubmitted_and_a_timeout_stops_the_run(
        contract, frame, tmp_path, executor, budgets):
    class Silent:
        def request(self, request):
            return ApprovalDecision(False, "no answer", reviewer="timeout")

    exp = ScriptedClient(decisions(RUN, SUBMIT, SUBMIT, SUBMIT))
    result = run_llm_config(
        contract, frame, "C3", 0, run_dir=tmp_path / "silent", budgets=budgets,
        experimenter_llm=exp, executor=executor, assist=Assist(approver=Silent()))
    entries = kinds(result.run_dir)
    assert [e["kind"] for e in entries].count("human_approval") == 1
    assert result.end_reason == "the human reviewer did not answer in time"
    assert result.verdict.label == VerdictLabel.NO_CANDIDATE
    assert len(exp.calls) == 2  # no decision after the timeout


def test_refusal_feedback_binds_the_agent_and_buys_one_more_try(
        contract, frame, tmp_path, executor, budgets):
    # Budget of 2: both slots are used when the person refuses exp-2, so the run grants one
    # extra experiment. An unchanged copy of a refused candidate is refused without asking.
    budgets = dataclasses.replace(budgets, max_experiments=2)
    approver = ScriptedApprover(False, True)
    copy_run = {"action": "run", "rationale": "same again",
                "spec": {"features": None, "pipeline_source": GUARDED_SOURCE}}
    fixed = {"action": "run", "rationale": "drop the column they named",
             "spec": {"features": None,
                      "pipeline_source": GUARDED_SOURCE + "\n# addresses the note\n"}}
    exp = ScriptedClient(decisions(
        RUN, copy_run, SUBMIT_2,            # exp-1, exp-2 (same code), submit exp-2: refused
        SUBMIT,                             # exp-1 is identical to the refused exp-2: blocked
        fixed, {"action": "submit", "experiment_id": "exp-3", "rationale": "fixed"}))
    result = run_llm_config(
        contract, frame, "C3", 0, run_dir=tmp_path / "retry", budgets=budgets,
        experimenter_llm=exp, executor=executor, assist=Assist(approver=approver))
    entries = kinds(result.run_dir)
    outcomes = [(e["payload"]["experiment_id"], e["payload"]["outcome"])
                for e in entries if e["kind"] == "submission"]
    assert outcomes[0][0] == "exp-2" and outcomes[0][1].startswith("refused by the human")
    assert outcomes[1][0] == "exp-1" and "identical" in outcomes[1][1]
    assert outcomes[-1] == ("exp-3", "accepted")
    assert len(approver.requests) == 2  # the blocked copy never reached the person
    extended = [e["payload"] for e in entries if e["kind"] == "budget_extended"]
    assert len(extended) == 1 and extended[0]["extra_experiments"] == 1
    assert result.n_experiments == 3
    assert "exp-2 was refused: want a simpler model" in exp.calls[-1][1][0].content


def test_evaluated_runs_have_no_assist_trace(contract, frame, tmp_path, executor, budgets):
    exp = ScriptedClient(decisions({"action": "stop", "rationale": "nothing"}))
    r = run_llm_config(contract, frame, "C3", 0, run_dir=tmp_path / "plain", budgets=budgets,
                       experimenter_llm=exp, executor=executor)
    entries = kinds(r.run_dir)
    assert "assist" not in entries[0]["payload"]
    assert not {"routing", "human_approval", "memory_recall"} & {e["kind"] for e in entries}
    assert "Reference notes" not in exp.calls[0][1][0].content


def test_interpretable_only_contract_fails_g8_for_boosting(contract, frame, tmp_path, executor,
                                                          budgets):
    strict = contract.model_copy(update={"constraints": contract.constraints.model_copy(
        update={"interpretable_only": True})})
    exp = ScriptedClient(decisions(RUN, {"action": "stop", "rationale": "blocked"}))
    r = run_llm_config(strict, frame, "C3", 0, run_dir=tmp_path / "strict", budgets=budgets,
                       experimenter_llm=exp, executor=executor)
    experiment = next(e for e in kinds(r.run_dir) if e["kind"] == "experiment")["payload"]
    g8 = next(g for g in experiment["gates"] if g["gate"] == "G8")
    assert experiment["status"] == "rejected" and g8["status"] == "fail"
    assert any("HistGradientBoostingClassifier" in p for p in g8["evidence"]["problems"])
    assert "interpretable models only" in exp.calls[0][1][0].content
