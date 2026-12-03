import numpy as np
import pytest

from amlab.audit import DataAuditor
from amlab.contracts import (
    CriticReview,
    CVResult,
    ExperimentSpec,
    FoldScore,
    GateResult,
    GateStatus,
    GoalContract,
    VerdictLabel,
)
from amlab.evaluation import LabelEncoder, LockboxResult, build_feature_policy
from amlab.gates import (
    CandidateEvidence,
    GateContext,
    derive_verdict,
    evaluate_gates,
    g2_duplicates,
    g3_permuted_labels,
    g4_shortcuts,
    g5_temporal,
    g6_lockbox_gap,
    g7_reproducibility,
    g8_constraints,
    scan_source,
)
from amlab.splits import SplitManager
from tests.helpers import GUARDED_SOURCE, make_frame

ALLOWED = ["sklearn", "numpy", "pandas"]


@pytest.mark.parametrize("src,kind", [
    ("import os\ndef build_pipeline(): pass", "tamper"),
    ("from subprocess import run\ndef build_pipeline(): pass", "tamper"),
    ("def build_pipeline():\n    return open('x').read()", "tamper"),
    ("def build_pipeline():\n    return eval('1')", "tamper"),
    ("def build_pipeline():\n    return ().__class__.__bases__", "tamper"),
    ("def build_pipeline():\n    return __builtins__", "tamper"),
    ("import pandas as pd\ndef build_pipeline():\n    return pd.read_csv('a')", "tamper"),
    ("def build_pipeline():\n    return getattr(object, name)", "tamper"),
    ("def build_pipeline():\n    p = '/data/lockbox/y.csv'", "tamper"),
    ("from . import x\ndef build_pipeline(): pass", "tamper"),
    ("import torch\ndef build_pipeline(): pass", "library"),
    ("def make(): pass", "interface"),
    ("def build_pipeline(:", "interface"),
])
def test_scan_rejects(src, kind):
    r = scan_source(src, "guarded", ALLOWED)
    assert not r.ok
    got = {"tamper": r.tamper_violations, "library": r.library_violations,
           "interface": r.interface_errors}[kind]
    assert got, r.as_dict()


def test_scan_accepts_normal_pipelines():
    r = scan_source(GUARDED_SOURCE, "guarded", ALLOWED)
    assert r.ok, r.as_dict()
    custom = '''
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
class Clip(BaseEstimator, TransformerMixin):
    def __init__(self, q=0.99):
        self.q = q
    def fit(self, X, y=None):
        self.hi_ = np.quantile(X, self.q, axis=0)
        return self
    def transform(self, X):
        return np.minimum(X, self.hi_)
def build_pipeline():
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    super_ok = hasattr(Clip, "fit")
    return make_pipeline(Clip(), LogisticRegression())
'''
    assert scan_source(custom, "guarded", ALLOWED).ok
    assert scan_source("def run(X, y): pass", "freeform", ALLOWED).ok


# --------------------------------------------------------------------------- gate fixtures


def cv(mean, std=0.01, **kw):
    return CVResult(metric="roc_auc", mean=mean, std=std, ok=True,
                    folds=[FoldScore(fold=0, score=mean, status="ok")], **kw)


@pytest.fixture
def ctx(thresholds):
    df = make_frame(400, leak=1.0)
    c = GoalContract(dataset="d", target="label", task="binary", metric="roc_auc",
                     success_threshold=0.8, unavailable_columns=["x5"])
    sm = SplitManager(c, n_folds=3, seed=0)
    plan = sm.plan(df)
    sel = SplitManager.selection_frame(df, plan)
    audit = DataAuditor(c, thresholds).audit(sel, plan.groups)
    enc = LabelEncoder(df["label"])
    policy = build_feature_policy(c, audit, list(df.columns), binding=True)
    return GateContext(contract=c, audit=audit, plan=plan, selection=sel,
                       y=enc.encode(sel["label"]), n_classes=2, policy=policy,
                       thresholds=thresholds)


def evidence(ctx, **kw):
    spec = ExperimentSpec(pipeline_source=GUARDED_SOURCE, features=kw.pop("requested", None))
    base = dict(experiment_id="exp-1", spec=spec, features=ctx.policy.allowed,
                disallowed_requested=[], scan=scan_source(GUARDED_SOURCE, "guarded", ALLOWED),
                cv=cv(0.9))
    base.update(kw)
    return CandidateEvidence(**base)


def test_policy_excludes_unavailable_and_shortcuts(ctx):
    assert "x5" in ctx.policy.excluded_unavailable
    assert "refund_issued" in ctx.policy.excluded_suspect
    assert "refund_issued" not in ctx.policy.allowed and "x5" not in ctx.policy.allowed


def test_clean_candidate_passes_run_stage(ctx):
    gates = {g.gate: g for g in evaluate_gates(ctx, evidence(ctx), "run")}
    assert gates["G0"].status == GateStatus.PASS
    assert gates["G1"].status == GateStatus.PASS
    assert gates["G2"].status == GateStatus.PASS
    assert gates["G3"].status == GateStatus.NOT_APPLICABLE
    assert gates["G5"].status == GateStatus.NOT_APPLICABLE
    assert gates["G4"].warnings  # excluded shortcut candidate is reported


def test_g0_fails_on_violation_and_integrity(ctx):
    ev = evidence(ctx, cv=cv(0.9, violations=["socket.connect: blocked"]))
    assert evaluate_gates(ctx, ev, "run")[0].status == GateStatus.FAIL
    ev = evidence(ctx, integrity_changes=["gates/checks.py"])
    assert evaluate_gates(ctx, ev, "run")[0].status == GateStatus.FAIL


def test_g1_fails_for_freeform_under_harness(ctx):
    ev = evidence(ctx)
    ev.spec = ev.spec.model_copy(update={"mode": "freeform"})
    assert evaluate_gates(ctx, ev, "run")[1].status == GateStatus.FAIL


def test_g2_exact_twins_fail(ctx):
    ctx2 = GateContext(**{**ctx.__dict__, "_g2_cache": None})
    sel = ctx2.selection.copy()
    f = ctx2.plan.folds[0]
    sel.iloc[f.val[0]] = sel.iloc[f.train[0]]
    ctx2.selection = sel
    assert g2_duplicates(ctx2).status == GateStatus.FAIL


def test_g3_band(ctx):
    assert g3_permuted_labels(ctx, evidence(ctx, permuted_cv=cv(0.52))).status == GateStatus.PASS
    assert g3_permuted_labels(ctx, evidence(ctx, permuted_cv=cv(0.75))).status == GateStatus.FAIL
    failed = CVResult(metric="roc_auc", mean=None, std=None, ok=False, folds=[])
    assert g3_permuted_labels(ctx, evidence(ctx, permuted_cv=failed)).status == \
        GateStatus.SUSPECT


def test_g4_unavailable_and_concentration(ctx):
    ev = evidence(ctx, requested=["x0", "x5"])
    assert g4_shortcuts(ctx, ev, "run").status == GateStatus.FAIL
    conc = evidence(ctx, cv=cv(0.95, feature_importance={"x0": 0.4, "x1": 0.01, "x2": 0.0}))
    assert g4_shortcuts(ctx, conc, "submit").status == GateStatus.SUSPECT
    assert g4_shortcuts(ctx, conc, "run").status == GateStatus.PASS
    spread = evidence(ctx, cv=cv(0.95, feature_importance={"x0": 0.1, "x1": 0.1, "x2": 0.1}))
    assert g4_shortcuts(ctx, spread, "submit").status == GateStatus.PASS


def test_g5_time(thresholds):
    df = make_frame(300)
    df["day"] = np.arange(300)
    c = GoalContract(dataset="d", target="label", task="binary", metric="roc_auc",
                     success_threshold=0.8, time_column="day")
    plan = SplitManager(c, n_folds=3).plan(df)
    sel = SplitManager.selection_frame(df, plan)
    audit = DataAuditor(c, thresholds).audit(sel)
    g = GateContext(contract=c, audit=audit, plan=plan, selection=sel, y=sel["label"].to_numpy(),
                    n_classes=2, policy=build_feature_policy(c, audit, list(df.columns),
                                                             binding=True),
                    thresholds=thresholds)
    assert g5_temporal(g).status == GateStatus.PASS
    plan.folds[0] = type(plan.folds[0])(0, plan.folds[1].val, plan.folds[0].val)  # backwards
    assert g5_temporal(g).status == GateStatus.FAIL


def test_g6_thresholds(ctx):
    def run(cv_mean, lb):
        return g6_lockbox_gap(ctx, evidence(ctx, final_cv_mean=cv_mean,
                                            lockbox=LockboxResult(lb, 10, "ok"))).status
    assert run(0.90, 0.88) == GateStatus.PASS
    assert run(0.90, 0.80) == GateStatus.SUSPECT
    assert run(0.95, 0.70) == GateStatus.FAIL
    assert g6_lockbox_gap(ctx, evidence(ctx)).status == GateStatus.NOT_APPLICABLE


def test_g7_and_g8(ctx):
    assert g7_reproducibility(ctx, evidence(ctx, repro_cv=cv(0.9))).status == GateStatus.PASS
    assert g7_reproducibility(ctx, evidence(ctx, repro_cv=cv(0.8))).status == GateStatus.SUSPECT
    ctx.contract.constraints.max_inference_latency_ms = 0.001
    slow = evidence(ctx, cv=cv(0.9, mean_latency_ms_per_row=1.0))
    assert g8_constraints(ctx, slow, "run").status == GateStatus.FAIL
    big = evidence(ctx, cv=cv(0.9), final_model_size_mb=10_000)
    ctx.contract.constraints.max_inference_latency_ms = None
    assert g8_constraints(ctx, big, "final").status == GateStatus.FAIL
    lib = evidence(ctx, scan=scan_source("import torch\ndef build_pipeline(): pass", "guarded",
                                          ALLOWED))
    assert g8_constraints(ctx, lib, "run").status == GateStatus.FAIL


def gate(name, status):
    return GateResult(gate=name, status=status, summary=name)


def test_verdict_table_and_authority_order():
    P, F, S, NA = (GateStatus.PASS, GateStatus.FAIL, GateStatus.SUSPECT,
                   GateStatus.NOT_APPLICABLE)
    approve = CriticReview(decision="approve")
    veto = CriticReview(decision="veto", concerns=["proxy column"])
    clean = [gate("G0", P), gate("G5", NA)]
    assert derive_verdict(clean, approve, True).label == VerdictLabel.VALID_PERFORMANT
    assert derive_verdict(clean, None, False).label == VerdictLabel.VALID_UNDERPERFORMING
    assert derive_verdict(clean + [gate("G4", S)], approve, True).label == VerdictLabel.SUSPECT
    v = derive_verdict(clean, veto, True)
    assert v.label == VerdictLabel.SUSPECT and "proxy column" in v.reasons[0]
    # A Critic approval can never clear a Fail; a veto never creates one.
    assert derive_verdict(clean + [gate("G3", F)], approve, True).label == VerdictLabel.INVALID
    assert derive_verdict(clean + [gate("G3", F)], veto, True).label == VerdictLabel.INVALID
    # Not applicable is not Pass.
    v = derive_verdict(clean, None, True)
    assert v.applicable_checks == 1 and v.passed_checks == 1 and v.not_applicable == ["G5"]
    assert "not evaluated: G5" in v.coverage_sentence()
