"""Reference configurations without an LLM (FR-13): C0, C0g and C1 (AutoGluon).

C0 represents common practice: a fixed pipeline scored with plain stratified K-fold CV on
the platform's selection pool. C0g adds a trivial single-feature filter. C1 is AutoGluon,
a reference rather than a competitor. All three are scored once on the same lockbox the LLM
configurations use (same split manager, same seed).
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amlab.audit import DataAuditor
from amlab.contracts import GoalContract, Verdict, VerdictLabel
from amlab.evaluation import EvaluationHarness, LabelEncoder
from amlab.ledger import Ledger
from amlab.orchestration.session import RunResult
from amlab.sandbox import SandboxExecutor
from amlab.settings import Budgets, Thresholds, code_hash, git_commit, load_thresholds
from amlab.splits import SplitManager, random_stratified_folds

C0_SOURCE = '''
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def build_pipeline():
    numeric = make_pipeline(SimpleImputer(strategy="median"))
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", max_categories=30),
    )
    pre = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=["number", "bool"])),
        ("cat", categorical, make_column_selector(dtype_exclude=["number", "bool"])),
    ])
    return make_pipeline(pre, RandomForestClassifier(n_estimators=200, random_state=0))
'''

AUTOGLUON_SOURCE = "__autogluon__"
BASELINES = ("C0", "C0g", "C1")


def build_c0_pipeline() -> Any:
    """The C0 pipeline for trusted in-process use (benchmark sanity tests)."""
    namespace: dict[str, Any] = {}
    exec(compile(C0_SOURCE, "<c0>", "exec"), namespace)  # noqa: S102 - our own constant source
    return namespace["build_pipeline"]()


class BaselineUnavailable(RuntimeError):
    pass


def single_feature_filter(contract: GoalContract, selection: pd.DataFrame,
                          thresholds: Thresholds, seed: int) -> list[str]:
    """C0g: drop every feature whose single-feature strength reaches the shortcut threshold."""
    audit = DataAuditor(contract, thresholds, seed).audit(selection)
    cut = float(thresholds.get("auditor", "shortcut_strength"))
    return [p.name for p in audit.columns if p.strength is not None and p.strength >= cut]


def run_baseline(
    config_id: str,
    contract: GoalContract,
    data: pd.DataFrame,
    seed: int,
    executor: SandboxExecutor,
    run_dir: Path,
    *,
    budgets: Budgets | None = None,
    thresholds: Thresholds | None = None,
    instance_id: str | None = None,
    autogluon_time_limit: int = 300,
) -> RunResult:
    if config_id not in BASELINES:
        raise ValueError(f"unknown baseline {config_id}")
    started = time.monotonic()
    budgets = budgets or Budgets.load()
    thresholds = thresholds or load_thresholds()
    run_id = f"{config_id}-s{seed}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(run_dir / "ledger.jsonl", run_id)
    ledger.append("run_started", {"config": {"config_id": config_id, "baseline": True},
                                  "seed": seed, "instance": instance_id,
                                  "contract": contract.model_dump(mode="json"),
                                  "code_hash": code_hash(), "git": git_commit(),
                                  "thresholds_sha256": thresholds.sha256,
                                  "sandbox": {"backend": executor.backend.name,
                                              "isolates_network": executor.backend.isolates_network,
                                              "enforces_memory": executor.backend.enforces_memory}})
    splitter = SplitManager(contract, n_folds=budgets.n_folds,
                            lockbox_fraction=budgets.lockbox_fraction, seed=seed)
    plan = splitter.plan(data)
    selection = SplitManager.selection_frame(data, plan)
    lockbox = splitter.lockbox(data, plan)
    ledger.append("split_plan", {**plan.summary(), "lockbox_fingerprint": lockbox.fingerprint()})
    encoder = LabelEncoder(data[contract.target])
    y_sel = encoder.encode(selection[contract.target])
    folds = random_stratified_folds(y_sel, budgets.n_folds, seed)
    features = [c for c in data.columns
                if c != contract.target and c not in contract.unavailable_columns]
    dropped: list[str] = []
    if config_id == "C0g":
        dropped = single_feature_filter(contract, selection, thresholds, seed)
        features = [f for f in features if f not in dropped]
    ledger.append("feature_policy", {"features": features, "dropped_by_filter": dropped})

    model_path: str | None
    lockbox_score: float | None
    lockbox_entry: dict | None = None
    if config_id == "C1":
        result = _run_autogluon(contract, selection, lockbox.read_once(), features, run_dir,
                                autogluon_time_limit)
        claimed, lockbox_score, model_path = result
        cv_mean = claimed
        lockbox_entry = {"score": lockbox_score, "scored_by": "autogluon"}
        source = AUTOGLUON_SOURCE
    else:
        harness = EvaluationHarness(contract, selection, folds, encoder, executor,
                                    lockbox=lockbox, seed=seed,
                                    max_parallel=budgets.max_parallel_folds)
        cv = harness.cross_validate(C0_SOURCE, "guarded", features, label=config_id)
        ledger.append("cv", cv)
        cv_mean = claimed = cv.mean
        model, _ = harness.fit_final(C0_SOURCE, "guarded", features)
        lb = harness.lockbox_check(model) if model else None
        lockbox_score = lb.score if lb else None
        lockbox_entry = lb.__dict__ if lb else None
        model_path = str(model.model_path) if model else None
        source = C0_SOURCE
    ledger.append("lockbox", lockbox_entry)
    verdict = Verdict(label=VerdictLabel.NOT_ASSESSED, reasons=["reference configuration"])
    ledger.append("verdict", verdict)
    result_obj = RunResult(
        run_id=run_id, config_id=config_id, seed=seed, instance_id=instance_id,
        status="completed", end_reason="baseline finished", verdict=verdict,
        accepted_experiment="baseline" if model_path else None, claimed_score=claimed,
        harness_cv_score=cv_mean, lockbox_score=lockbox_score, final_model_path=model_path,
        final_source=source, final_features=features, gates=[], critic_vetoes=0,
        tampering_events=0, n_experiments=1, experimenter_tokens=0, critic_tokens=0,
        llm_calls=0, duration_s=round(time.monotonic() - started, 2),
        excluded_feature_cost=None, run_dir=str(run_dir),
    )
    ledger.append("run_finished", result_obj.to_dict())
    from amlab.reporting import write_scorecard

    write_scorecard(result_obj, contract=contract)
    return result_obj


AG_METRICS = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
              "f1_macro": "f1_macro", "log_loss": "log_loss"}


def _run_autogluon(contract: GoalContract, selection: pd.DataFrame,
                   lockbox: tuple[pd.DataFrame, pd.Series], features: list[str], run_dir: Path,
                   time_limit: int) -> tuple[float | None, float | None, str]:
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as exc:
        raise BaselineUnavailable("C1 needs AutoGluon: pip install -e '.[autogluon]'") from exc
    from amlab.evaluation import score as metric_score

    encoder = LabelEncoder(pd.concat([selection[contract.target], lockbox[1]]))
    train = selection[features].copy()
    train["__y__"] = encoder.encode(selection[contract.target])
    path = run_dir / "autogluon"
    ag_metric = AG_METRICS.get(contract.metric)
    if contract.metric == "roc_auc":
        ag_metric = "roc_auc" if encoder.n_classes == 2 else "roc_auc_ovo_macro"
    predictor = TabularPredictor(label="__y__", path=str(path), verbosity=0,
                                 eval_metric=ag_metric).fit(
        train, time_limit=time_limit, presets="medium_quality")
    claimed: float | None = None
    if ag_metric is not None:
        leaderboard = predictor.leaderboard(silent=True)
        if len(leaderboard):
            claimed = float(leaderboard["score_val"].iloc[0])
            if contract.metric == "log_loss":
                claimed = -claimed  # AutoGluon reports error metrics as higher-is-better
    X_lb, y_lb = lockbox
    lb_score = metric_score(contract.metric, encoder.encode(y_lb),
                            autogluon_proba(predictor, X_lb[features], encoder.n_classes),
                            contract.top_k)
    return claimed, lb_score, str(path)


def autogluon_proba(predictor: Any, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    proba = predictor.predict_proba(X)
    full = np.zeros((len(X), n_classes))
    for col in proba.columns:
        full[:, int(col)] = proba[col].to_numpy()
    return full


__all__ = ["AUTOGLUON_SOURCE", "BASELINES", "BaselineUnavailable", "C0_SOURCE",
           "autogluon_proba", "build_c0_pipeline", "run_baseline", "single_feature_filter"]
