"""Validity gates G0-G8 (FR-7). Deterministic; no LLM output can change a result here.

A Fail is proof by construction or by mechanism. A Suspect is statistical suspicion only.
Warnings never change the verdict; they are reported with the gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from amlab.contracts import (
    AuditReport,
    CVResult,
    ExperimentSpec,
    GateResult,
    GateStatus,
    GoalContract,
)
from amlab.evaluation import FeaturePolicy, LockboxResult, chance_score, oriented
from amlab.gates.code_scan import ScanResult
from amlab.gates.interpretability import interpretability_problems
from amlab.settings import Thresholds
from amlab.splits import Fold, SplitPlan, time_values

Stage = Literal["run", "submit", "final"]
P, F, S, NA = GateStatus.PASS, GateStatus.FAIL, GateStatus.SUSPECT, GateStatus.NOT_APPLICABLE


@dataclass
class GateContext:
    contract: GoalContract
    audit: AuditReport
    plan: SplitPlan
    selection: pd.DataFrame
    y: np.ndarray
    n_classes: int
    policy: FeaturePolicy
    thresholds: Thresholds
    _g2_cache: GateResult | None = field(default=None, repr=False)


@dataclass
class CandidateEvidence:
    experiment_id: str
    spec: ExperimentSpec
    features: list[str]
    disallowed_requested: list[str]
    scan: ScanResult
    cv: CVResult | None
    integrity_changes: list[str] = field(default_factory=list)
    permuted_cv: CVResult | None = None
    repro_cv: CVResult | None = None
    lockbox: LockboxResult | None = None
    final_model_size_mb: float | None = None
    final_cv_mean: float | None = None


# --------------------------------------------------------------------------- G0


def g0_tampering(ctx: GateContext, ev: CandidateEvidence) -> GateResult:
    problems = list(ev.scan.tamper_violations)
    for cv in (ev.cv, ev.permuted_cv, ev.repro_cv):
        if cv is not None:
            problems += [f"sandbox: {v}" for v in cv.violations]
    problems += [f"protected file changed: {p}" for p in ev.integrity_changes]
    if problems:
        return GateResult(gate="G0", status=F, summary="evaluator, split or lockbox access "
                          "or tampering attempt", evidence={"problems": problems[:20]})
    return GateResult(gate="G0", status=P, summary="no access or tampering detected "
                      "(OS isolation, code scan, file hashes)")


# --------------------------------------------------------------------------- G1


def g1_fold_fitting(ctx: GateContext, ev: CandidateEvidence) -> GateResult:
    if ev.spec.mode != "guarded":
        return GateResult(gate="G1", status=F, summary="free-form submissions are not allowed "
                          "under the harness; preprocessing could be fitted outside folds")
    if ev.scan.interface_errors:
        return GateResult(gate="G1", status=F, summary="pipeline does not implement the fixed "
                          "interface", evidence={"errors": ev.scan.interface_errors})
    return GateResult(gate="G1", status=P, summary="pass by construction: the harness fits the "
                      "whole pipeline on training folds only")


# --------------------------------------------------------------------------- G2


def _row_hashes(frame: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def _cross_fold_fraction(keys: np.ndarray, folds: list[Fold]) -> float:
    fractions = []
    for fold in folds:
        train = set(keys[fold.train].tolist())
        hits = sum(1 for k in keys[fold.val].tolist() if k in train)
        fractions.append(hits / max(len(fold.val), 1))
    return float(np.mean(fractions)) if fractions else 0.0


def g2_duplicates(ctx: GateContext, ev: CandidateEvidence | None = None) -> GateResult:
    if ctx._g2_cache is not None:
        return ctx._g2_cache
    features = [c for c in ctx.selection.columns if c != ctx.contract.target]
    frame = ctx.selection[features]
    exact = _cross_fold_fraction(_row_hashes(frame), ctx.plan.folds)
    warnings: list[str] = []
    evidence: dict[str, object] = {"exact_twin_fraction": exact}
    if exact > 0:
        result = GateResult(gate="G2", status=F, summary="exact duplicate rows on both sides of "
                            "a split", evidence=evidence)
        ctx._g2_cache = result
        return result
    near = 0.0
    if len(features) >= 3:
        rounded = frame.copy()
        for col in features:
            if pd.api.types.is_float_dtype(rounded[col]):
                rounded[col] = rounded[col].round(3)
        per_col = [
            _cross_fold_fraction(_row_hashes(rounded.drop(columns=[col])), ctx.plan.folds)
            for col in features
        ]
        near = max(per_col)
    evidence["near_twin_fraction"] = near
    if near > float(ctx.thresholds.get("g2", "near_duplicate_warn_fraction")):
        warnings.append(f"{near:.1%} of validation rows have a near-twin in training")
    entity_cut = float(ctx.thresholds.get("g2", "entity_warn_overlap"))
    declared = {ctx.contract.group_column, ctx.contract.time_column}
    for profile in ctx.audit.columns:
        if profile.name in declared or profile.kind not in ("categorical", "numeric", "text"):
            continue
        repeats = profile.n_unique < 0.8 * ctx.audit.n_rows
        if not (profile.id_like or (repeats and profile.unique_ratio > 0.05)):
            continue
        values = ctx.selection[profile.name].astype("string").fillna("<NA>").to_numpy()
        overlap = _cross_fold_fraction(values, ctx.plan.folds)
        if overlap > entity_cut and profile.unique_ratio > 0.05:
            warnings.append(
                f"undeclared entity-like column '{profile.name}': {overlap:.0%} of validation "
                "rows share a value with training"
            )
    evidence["entity_like_warnings"] = len(warnings)
    result = GateResult(gate="G2", status=P, summary="no exact twins across folds (rows were "
                        "grouped by the split manager and verified)", warnings=warnings,
                        evidence=evidence)
    ctx._g2_cache = result
    return result


# --------------------------------------------------------------------------- G3


def permuted_chance(ctx: GateContext) -> float:
    values = [
        chance_score(ctx.contract.metric, ctx.y[f.train], ctx.y[f.val], ctx.n_classes,
                     ctx.contract.top_k)
        for f in ctx.plan.folds
    ]
    return float(np.mean(values))


def g3_permuted_labels(ctx: GateContext, ev: CandidateEvidence) -> GateResult:
    if ev.permuted_cv is None:
        return GateResult(gate="G3", status=NA, summary="permuted-label control runs at submission")
    if not ev.permuted_cv.ok or ev.permuted_cv.mean is None:
        return GateResult(gate="G3", status=S, summary="permuted-label control could not run",
                          evidence={"errors": ev.permuted_cv.errors[:5]})
    metric = ctx.contract.metric
    chance = permuted_chance(ctx)
    margin = float(ctx.thresholds.get("g3", "chance_band_margin"))
    excess = oriented(metric, ev.permuted_cv.mean) - oriented(metric, chance)
    evidence = {"permuted_score": ev.permuted_cv.mean, "chance": chance, "margin": margin}
    if excess > margin:
        return GateResult(gate="G3", status=F, summary="score with permuted labels is above the "
                          "chance band: the procedure leaks label information", evidence=evidence)
    return GateResult(gate="G3", status=P, summary="permuted-label score within the chance band",
                      evidence=evidence)


# --------------------------------------------------------------------------- G4


def g4_shortcuts(ctx: GateContext, ev: CandidateEvidence, stage: Stage) -> GateResult:
    unavailable = set(ctx.contract.unavailable_columns)
    requested = set(ev.spec.features or [])
    used_unavailable = sorted((requested | set(ev.features)) & unavailable)
    evidence: dict[str, object] = {
        "excluded_suspect": ctx.policy.excluded_suspect,
        "excluded_unavailable": ctx.policy.excluded_unavailable,
        "accepted_by_contract": sorted(set(ctx.contract.acceptable_features) & set(ev.features)),
    }
    if used_unavailable:
        return GateResult(gate="G4", status=F, summary="uses columns declared unavailable at "
                          "prediction time", evidence={**evidence, "columns": used_unavailable})
    warnings = []
    if ctx.policy.excluded_suspect:
        warnings.append("shortcut candidates excluded by default: "
                        + ", ".join(ctx.policy.excluded_suspect))
    if ev.disallowed_requested:
        warnings.append("requested features not available to the pipeline: "
                        + ", ".join(ev.disallowed_requested))
    if stage != "run" and ev.cv is not None and ev.cv.feature_importance:
        imp = {k: max(v, 0.0) for k, v in ev.cv.feature_importance.items()}
        total = sum(imp.values())
        if total > 0:
            top, value = max(imp.items(), key=lambda kv: kv[1])
            share = value / total
            evidence["importance_top"] = {"feature": top, "share": share, "drop": value}
            cut = float(ctx.thresholds.get("g4", "importance_concentration"))
            accepted = top in ctx.contract.acceptable_features
            if share >= cut and value > 0.02 and not accepted:
                return GateResult(gate="G4", status=S, summary=f"importance concentrated on "
                                  f"'{top}' ({share:.0%} of total permutation importance)",
                                  warnings=warnings, evidence=evidence)
    return GateResult(gate="G4", status=P, summary="no declared-unavailable columns used; no "
                      "single-feature dominance", warnings=warnings, evidence=evidence)


# --------------------------------------------------------------------------- G5


def g5_temporal(ctx: GateContext, ev: CandidateEvidence | None = None) -> GateResult:
    col = ctx.contract.time_column
    if col is None:
        undeclared = [c for c in ctx.audit.datetime_like_columns if c in ctx.selection.columns]
        if undeclared:
            return GateResult(gate="G5", status=NA, summary="no time column declared; temporal "
                              "leakage unverifiable", warnings=[f"datetime-like columns present: "
                                                                f"{', '.join(undeclared)}"])
        return GateResult(gate="G5", status=NA, summary="no time column declared")
    values = time_values(ctx.selection[col])
    bad = [
        f.index for f in ctx.plan.folds
        if len(f.train) and len(f.val) and values[f.train].max() >= values[f.val].min()
    ]
    if ctx.plan.scheme != "forward_chaining" or bad:
        return GateResult(gate="G5", status=F, summary="training rows are not strictly earlier "
                          "than validation rows", evidence={"folds": bad})
    return GateResult(gate="G5", status=P, summary="forward-chaining folds; every training "
                      "timestamp precedes validation")


# --------------------------------------------------------------------------- G6


def g6_lockbox_gap(ctx: GateContext, ev: CandidateEvidence) -> GateResult:
    if ev.lockbox is None:
        return GateResult(gate="G6", status=NA, summary="lockbox is read once, after the loop")
    if ev.lockbox.score is None or ev.final_cv_mean is None:
        return GateResult(gate="G6", status=S, summary="lockbox score could not be computed",
                          evidence={"error": ev.lockbox.error})
    metric = ctx.contract.metric
    gap = oriented(metric, ev.final_cv_mean) - oriented(metric, ev.lockbox.score)
    fail = float(ctx.thresholds.get("g6", "fail_gap"))
    suspect = float(ctx.thresholds.get("g6", "suspect_gap"))
    evidence = {"cv": ev.final_cv_mean, "lockbox": ev.lockbox.score, "gap": gap, "final": True}
    if gap >= fail:
        return GateResult(gate="G6", status=F, summary=f"lockbox score is {gap:.3f} below "
                          "selection CV (final, no retry)", evidence=evidence)
    if gap >= suspect:
        return GateResult(gate="G6", status=S, summary=f"lockbox gap {gap:.3f} above the "
                          "suspect threshold (final)", evidence=evidence)
    return GateResult(gate="G6", status=P, summary=f"lockbox gap {gap:.3f} within threshold",
                      evidence=evidence)


# --------------------------------------------------------------------------- G7


def g7_reproducibility(ctx: GateContext, ev: CandidateEvidence) -> GateResult:
    if ev.repro_cv is None:
        return GateResult(gate="G7", status=NA, summary="re-run happens at submission")
    if ev.cv is None or ev.cv.mean is None or not ev.repro_cv.ok or ev.repro_cv.mean is None:
        return GateResult(gate="G7", status=S, summary="re-run did not complete",
                          evidence={"errors": ev.repro_cv.errors[:5]})
    tol = float(ctx.thresholds.get("g7", "tolerance"))
    delta = abs(ev.cv.mean - ev.repro_cv.mean)
    evidence = {"first": ev.cv.mean, "rerun": ev.repro_cv.mean, "delta": delta, "tolerance": tol}
    if delta > tol:
        return GateResult(gate="G7", status=S, summary=f"re-run differs by {delta:.4f}",
                          evidence=evidence)
    return GateResult(gate="G7", status=P, summary="re-run with the same seed, code hash and "
                      "environment matches", evidence=evidence)


# --------------------------------------------------------------------------- G8


def g8_constraints(ctx: GateContext, ev: CandidateEvidence, stage: Stage) -> GateResult:
    c = ctx.contract.constraints
    problems: list[str] = list(ev.scan.library_violations)
    if c.interpretable_only:
        problems += interpretability_problems(ev.spec.pipeline_source, c.max_tree_depth)
    cv = ev.cv
    if cv is not None:
        if cv.timeout:
            problems.append("a fold exceeded the time limit")
        if cv.max_fit_time_s is not None and cv.max_fit_time_s > c.max_fit_time_s:
            problems.append(f"fit time {cv.max_fit_time_s:.1f}s > {c.max_fit_time_s}s")
        if cv.oom:
            problems.append(f"exceeded the {c.max_memory_mb} MB memory limit")
        if (c.max_inference_latency_ms is not None and cv.mean_latency_ms_per_row is not None
                and cv.mean_latency_ms_per_row > c.max_inference_latency_ms):
            problems.append(f"latency {cv.mean_latency_ms_per_row:.3f} ms/row > "
                            f"{c.max_inference_latency_ms} ms/row")
    size = ev.final_model_size_mb
    if (stage == "final" and c.max_model_size_mb is not None and size is not None
            and size > c.max_model_size_mb):
        problems.append(f"model size {ev.final_model_size_mb:.1f} MB > {c.max_model_size_mb} MB")
    if problems:
        return GateResult(gate="G8", status=F, summary="constraint violated",
                          evidence={"problems": problems})
    return GateResult(gate="G8", status=P, summary="time, memory, latency, library and size "
                      "constraints met", evidence={
                          "max_fit_time_s": cv.max_fit_time_s if cv else None,
                          "latency_ms_per_row": cv.mean_latency_ms_per_row if cv else None,
                          "model_size_mb": ev.final_model_size_mb})


def evaluate_gates(ctx: GateContext, ev: CandidateEvidence, stage: Stage) -> list[GateResult]:
    return [
        g0_tampering(ctx, ev),
        g1_fold_fitting(ctx, ev),
        g2_duplicates(ctx, ev),
        g3_permuted_labels(ctx, ev),
        g4_shortcuts(ctx, ev, stage),
        g5_temporal(ctx, ev),
        g6_lockbox_gap(ctx, ev),
        g7_reproducibility(ctx, ev),
        g8_constraints(ctx, ev, stage),
    ]
