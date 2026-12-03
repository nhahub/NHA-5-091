"""Verification runner (FR-10): runs only a fixed menu of checks the Critic may request."""

from __future__ import annotations

import numpy as np
import pandas as pd

from amlab.contracts import CVResult, SubmissionMode, VerificationRequest, VerificationResult
from amlab.evaluation import EvaluationHarness
from amlab.splits import SplitError, forward_folds, grouped_folds, time_values

MENU = ("drop_feature", "group_split", "time_split", "permutation_importance")


class VerificationRunner:
    def __init__(self, harness: EvaluationHarness, n_folds: int, seed: int,
                 max_permutation_features: int = 25) -> None:
        self.harness = harness
        self.n_folds = n_folds
        self.seed = seed
        self.max_perm = max_permutation_features

    def run(
        self,
        request: VerificationRequest,
        source: str,
        mode: SubmissionMode,
        features: list[str],
        baseline: CVResult,
    ) -> VerificationResult:
        try:
            return self._run(request, source, mode, features, baseline)
        except (SplitError, ValueError, KeyError) as exc:
            return VerificationResult(request=request, ok=False, summary=f"not run: {exc}",
                                      baseline_score=baseline.mean)

    def _run(self, req: VerificationRequest, source: str, mode: SubmissionMode,
             features: list[str], baseline: CVResult) -> VerificationResult:
        h = self.harness
        columns = [c for c in h.selection.columns if c != h.contract.target]
        if req.kind not in MENU:
            raise ValueError(f"'{req.kind}' is not on the verification menu")
        needs_column = req.kind != "permutation_importance"
        if needs_column and (req.column is None or req.column not in columns):
            raise ValueError(f"column {req.column!r} is not a column of the selection pool")
        label = f"verify-{req.kind}"
        if req.kind == "drop_feature":
            if req.column not in features:
                raise ValueError(f"'{req.column}' is not used by this candidate")
            cv = h.cross_validate(source, mode, [f for f in features if f != req.column],
                                  label=label)
            if cv.ok:
                return self._compare(req, baseline, cv, f"without '{req.column}'")
            # The pipeline names the column, so it cannot run without it: hold the column
            # constant instead, which removes its information but keeps the schema.
            cv = h.cross_validate(source, mode, features, constant_features=[req.column],
                                  label=label)
            return self._compare(req, baseline, cv, f"with '{req.column}' held constant")
        if req.kind == "group_split":
            groups = pd.factorize(h.selection[req.column].astype("string").fillna("<NA>"))[0]
            folds = grouped_folds(h.y, groups, self.n_folds, self.seed)
            cv = h.cross_validate(source, mode, features, folds=folds, label=label)
            return self._compare(req, baseline, cv, f"grouped by '{req.column}'")
        if req.kind == "time_split":
            folds = forward_folds(time_values(h.selection[req.column]), self.n_folds)
            cv = h.cross_validate(source, mode, features, folds=folds, label=label)
            return self._compare(req, baseline, cv, f"forward split on '{req.column}'")
        targets = [req.column] if req.column else features[: self.max_perm]
        targets = [t for t in targets if t in features]
        if not targets:
            raise ValueError("no candidate feature to permute")
        cv = h.cross_validate(source, mode, features, permutation_features=targets, label=label)
        ranked = dict(sorted(cv.feature_importance.items(), key=lambda kv: -kv[1]))
        top = next(iter(ranked.items()), None)
        summary = (f"largest permutation importance: '{top[0]}' ({top[1]:.4f})"
                   if top else "no importance computed")
        return VerificationResult(request=req, ok=cv.ok, summary=summary,
                                  baseline_score=baseline.mean, score=cv.mean,
                                  details={"importance": ranked, "errors": cv.errors})

    @staticmethod
    def _compare(req: VerificationRequest, baseline: CVResult, cv: CVResult,
                 what: str) -> VerificationResult:
        if not cv.ok or cv.mean is None or baseline.mean is None:
            first = cv.errors[0] if cv.errors else "unknown error"
            return VerificationResult(
                request=req, ok=False,
                summary=(f"{what}: could not be run ({first}). This is a failure of the check, "
                         "not evidence about the feature either way."),
                baseline_score=baseline.mean, details={"errors": cv.errors})
        delta = cv.mean - baseline.mean
        return VerificationResult(
            request=req, ok=True, summary=f"{what}: {cv.mean:.4f} vs {baseline.mean:.4f} "
            f"(change {delta:+.4f})", baseline_score=baseline.mean, score=cv.mean,
            details={"delta": delta, "fold_scores": [f.score for f in cv.folds],
                     "std": float(np.nan_to_num(cv.std or 0.0))},
        )


__all__ = ["MENU", "VerificationRunner"]
