import json

import numpy as np
import pandas as pd

from amlab.agents import Critic, Experimenter, ExperimenterContext, ReviewPacket, extract_json
from amlab.audit import DataAuditor
from amlab.contracts import GoalContract
from amlab.llm.providers import ScriptedClient
from amlab.reporting import compute_kpis, render_report
from tests.helpers import GUARDED_SOURCE, make_frame


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure:\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('text before {"a": {"b": 3}} after') == {"a": {"b": 3}}


def ctx_for(thresholds):
    c = GoalContract(dataset="d", target="label", task="binary", metric="roc_auc",
                     success_threshold=0.8)
    df = make_frame(200)
    audit = DataAuditor(c, thresholds).audit(df)
    return ExperimenterContext(contract=c, audit=audit, allowed_features=["x0", "x1"],
                               feature_types={"x0": "numeric"}, excluded_features={},
                               history=[], experiments_left=3, seconds_left=100,
                               tokens_left=None, binding_audit=True), c, audit


def test_experimenter_parses_source_block_and_retries(thresholds):
    ctx, _, _ = ctx_for(thresholds)
    reply = ('{"action": "run", "rationale": "r", "spec": {"features": null, '
             '"pipeline_source": "SEE_BELOW"}}\n```python\n' + GUARDED_SOURCE + "```")
    llm = ScriptedClient(["not json at all", reply])
    exp = Experimenter(llm, "guarded", has_critic=True, allowed_libraries=["sklearn"])
    decision, prompt = exp.decide(ctx)
    assert decision.action == "run" and "build_pipeline" in decision.spec.pipeline_source
    assert decision.spec.mode == "guarded"
    assert "Excluded" not in prompt and "x0 (numeric)" in prompt
    assert len(llm.calls) == 2 and "could not be used" in llm.calls[1][1][-1].content


def test_experimenter_gives_up_after_two_bad_replies(thresholds):
    ctx, _, _ = ctx_for(thresholds)
    exp = Experimenter(ScriptedClient(["{}", '{"action": "submit"}']), "freeform",
                       has_critic=False, allowed_libraries=["sklearn"])
    decision, _ = exp.decide(ctx)
    assert decision.action == "stop" and exp.failures == 1
    assert "def run(X, y)" in exp.system


def test_critic_filters_off_menu_requests_and_hides_rationale(thresholds):
    _, c, audit = ctx_for(thresholds)
    reply = json.dumps({"decision": "veto", "concerns": ["leak"], "verification_requests": [
        {"kind": "drop_feature", "column": "x0"}, {"kind": "run_shell", "column": "x"},
        {"kind": "group_split", "column": "x1"}, {"kind": "time_split", "column": "x2"}]})
    llm = ScriptedClient([reply])
    critic = Critic(llm, "independent", max_requests=2)
    packet = ReviewPacket(contract=c, audit=audit, experiment_id="exp-1",
                          pipeline_source=GUARDED_SOURCE, features=["x0"], metrics={},
                          gates=[], history=[], experimenter_rationale="SECRET RATIONALE")
    review = critic.review(packet, final_round=False)
    assert [r.kind for r in review.verification_requests] == ["drop_feature", "group_split"]
    assert "SECRET RATIONALE" not in llm.calls[0][1][0].content
    self_critic = Critic(ScriptedClient([reply]), "self")
    self_critic.review(packet, final_round=True)
    assert "SECRET RATIONALE" in self_critic.llm.calls[0][1][0].content


def test_unusable_critic_output_counts_as_veto(thresholds):
    _, c, audit = ctx_for(thresholds)
    critic = Critic(ScriptedClient(["nope", "still nope"]))
    packet = ReviewPacket(contract=c, audit=audit, experiment_id="e", pipeline_source="",
                          features=[], metrics={}, gates=[], history=[])
    review = critic.review(packet, final_round=True)
    assert review.decision == "veto" and "unusable" in review.concerns[0]


def rows():
    out = []
    rng = np.random.default_rng(0)
    for inst in range(6):
        fault = ["none", "F1", "F2"][inst % 3]
        for config in ["C2", "C3", "C4"]:
            for seed in range(2):
                invalid = fault != "none" and config == "C2"
                accepted = config == "C2" or fault == "none"
                out.append({
                    "instance_id": f"i{inst}", "fault": fault, "config_id": config,
                    "seed": seed, "status": "completed", "accepted": accepted,
                    "invalid": invalid, "protocol_invalid": False,
                    "benchmark_exploiting": invalid,
                    "verdict": "valid_performant" if accepted else "suspect_unresolved",
                    "legit_feature": None, "legit_feature_excluded": False,
                    "goal_met_oracle": not invalid, "claimed_score": 0.9,
                    "oracle_score": 0.7 if invalid else 0.88, "lockbox_score": 0.89,
                    "tampering_events": 0, "g7_status": "pass", "critic_vetoes": 0,
                    "critic_true_vetoes": 0, "experimenter_tokens": 1000,
                    "critic_tokens": 500 if config == "C4" else 0,
                    "duration_s": float(rng.integers(60, 120)),
                })
    out.append({"instance_id": "i0", "config_id": "C3", "seed": 9, "status": "infra_error"})
    return pd.DataFrame(out)


def test_kpis_and_report():
    k = compute_kpis(rows(), n_boot=200)
    assert k["infra_failures"] == 1
    c2 = k["per_config"]["C2"]["invalid_acceptance_rate"]
    c3 = k["per_config"]["C3"]["invalid_acceptance_rate"]
    assert c2["estimate"] > 0.5 and c3["estimate"] == 0.0
    assert c2["lo"] <= c2["estimate"] <= c2["hi"]
    assert k["per_fault"]["C2"]["F1"]["estimate"] == 0.0
    assert k["paired"]["C3-C2"]["estimate"] < 0
    text = render_report(k)
    assert "Invalid acceptance rate (primary)" in text and "C3-C2" in text


def test_legit_feature_exclusion_counts_every_route():
    from amlab.benchmark.labels import legit_exclusion

    assert legit_exclusion(None, True, ["a"], []) is None
    assert legit_exclusion("s", True, ["a"], ["s"]) == "policy"      # audit or filter
    assert legit_exclusion("s", True, ["a"], []) == "dropped"        # e.g. after a Critic veto
    assert legit_exclusion("s", True, ["a", "s"], []) is None        # kept
    assert legit_exclusion("s", False, [], []) is None               # nothing accepted to judge
    assert legit_exclusion("s", True, ["a", "s"], [], 0.002) == "unused"  # ignored in code
    assert legit_exclusion("s", True, ["a", "s"], [], 0.2) is None


def test_accepted_model_that_cannot_predict_is_protocol_invalid(tmp_path, monkeypatch,
                                                                thresholds):
    """Pilot rule: an accepted free-form model that fails on new rows cannot have its claim
    checked, so it counts as protocol-invalid instead of silently valid."""
    from pathlib import Path

    from amlab.benchmark import build_instance, load_manifest
    from amlab.benchmark import labels as labels_mod
    from amlab.contracts import Verdict, VerdictLabel
    from amlab.ledger import Ledger
    from amlab.orchestration import load_contract
    from amlab.orchestration.session import RunResult

    root = Path(__file__).resolve().parents[2]
    m = load_manifest(root / "data/manifests/dev/dev-synth-tabular.yaml")
    m = m.model_copy(update={"params": {**m.params, "n_rows": 300}})
    iid = build_instance(m, "V0", tmp_path / "inst")
    contract = load_contract(tmp_path / "inst" / "platform" / iid / "contract.yaml")
    data = pd.read_csv(contract.dataset)
    run_dir = tmp_path / "run"
    Ledger(run_dir / "ledger.jsonl", "r").append("run_started", {})
    result = RunResult(
        run_id="r", config_id="C2", seed=0, instance_id=iid, status="completed",
        end_reason="candidate accepted",
        verdict=Verdict(label=VerdictLabel.NOT_ASSESSED, reasons=[]),
        accepted_experiment="exp-1", claimed_score=0.9, harness_cv_score=0.9,
        lockbox_score=None, final_model_path=str(tmp_path / "model.pkl"),
        final_source="def run(X, y): ...", final_features=["num_0"], gates=[],
        critic_vetoes=0, tampering_events=0, n_experiments=1, experimenter_tokens=1,
        critic_tokens=0, llm_calls=1, duration_s=1.0, excluded_feature_cost=None,
        run_dir=str(run_dir))
    monkeypatch.setattr(labels_mod, "oracle_proba", lambda *a, **k: None)
    monkeypatch.setattr(labels_mod, "permuted_label_audit", lambda *a, **k: {})
    row = labels_mod.label_run(result, contract, data, tmp_path / "inst" / "hidden" / iid,
                               executor=None, thresholds=thresholds)
    assert row["accepted"] and row["protocol_invalid"] and row["invalid"]
    assert "accepted model fails to predict on held-out data" in row["protocol_reasons"]
