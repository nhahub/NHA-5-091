"""Evaluation harness (FR-6): runs pipelines fold by fold in the sandbox and scores them here.

The sandbox only ever receives training rows with labels and held-out rows without labels.
Every metric is computed in this process. The lockbox is scored once, after the loop.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from amlab.contracts import AuditReport, CVResult, FoldScore, GoalContract, SubmissionMode
from amlab.evaluation.metrics import oriented, score
from amlab.sandbox import SandboxExecutor, SandboxJob, SandboxResult
from amlab.settings import PACKAGE_ROOT, file_sha256
from amlab.splits import Fold, Lockbox

STARTUP_ALLOWANCE_S = 90.0


class LabelEncoder:
    """Fixed mapping from the platform's class labels to 0..K-1."""

    def __init__(self, labels: pd.Series) -> None:
        values = labels.dropna().unique()
        try:
            self.classes = sorted(values.tolist())
        except TypeError:
            self.classes = sorted(values.tolist(), key=str)
        self._index = {v: i for i, v in enumerate(self.classes)}

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def encode(self, labels: pd.Series) -> np.ndarray:
        codes = labels.map(self._index)
        if codes.isna().any():
            raise ValueError("labels outside the known class set")
        return codes.to_numpy(dtype=int)


@dataclass
class FeaturePolicy:
    allowed: list[str]
    binding: bool
    excluded_unavailable: list[str] = field(default_factory=list)
    excluded_suspect: list[str] = field(default_factory=list)
    excluded_entity: list[str] = field(default_factory=list)

    def resolve(self, requested: list[str] | None) -> tuple[list[str], list[str]]:
        """(features to use, requested features that are not allowed)."""
        if requested is None:
            return list(self.allowed), []
        bad = [f for f in requested if f not in self.allowed]
        return [f for f in requested if f in self.allowed], bad


def build_feature_policy(
    contract: GoalContract, audit: AuditReport, columns: list[str], *, binding: bool
) -> FeaturePolicy:
    features = [c for c in columns if c != contract.target]
    if not binding:
        return FeaturePolicy(allowed=features, binding=False)
    accepted = set(contract.acceptable_features)
    unavailable = [c for c in contract.unavailable_columns if c in features]
    suspect = [c for c in audit.shortcut_candidates if c not in accepted and c not in unavailable]
    entity = []
    if contract.group_column and contract.group_column not in accepted:
        entity.append(contract.group_column)
    dropped = set(unavailable) | set(suspect) | set(entity)
    return FeaturePolicy(
        allowed=[c for c in features if c not in dropped],
        binding=True,
        excluded_unavailable=unavailable,
        excluded_suspect=suspect,
        excluded_entity=entity,
    )


@dataclass
class FinalModel:
    model_path: Path
    source: str
    mode: SubmissionMode
    features: list[str]
    size_mb: float | None
    claimed_score: float | None = None


@dataclass
class LockboxResult:
    score: float | None
    n_rows: int
    status: str
    error: str | None = None


class IntegrityMonitor:
    """Hashes the evaluator, gates, splits, runner and thresholds; detects modification (G0)."""

    PROTECTED_PACKAGES = ("evaluation", "gates", "splits", "sandbox")

    def __init__(self, extra_files: list[Path] | None = None) -> None:
        files = [
            p
            for pkg in self.PROTECTED_PACKAGES
            for p in sorted((PACKAGE_ROOT / pkg).glob("*.py"))
        ]
        self.files = files + list(extra_files or [])
        self.baseline = self._snapshot()

    def _snapshot(self) -> dict[str, str]:
        return {str(p): file_sha256(p) if p.exists() else "missing" for p in self.files}

    def changed(self) -> list[str]:
        now = self._snapshot()
        return [path for path, digest in self.baseline.items() if now.get(path) != digest]


class EvaluationHarness:
    def __init__(
        self,
        contract: GoalContract,
        selection: pd.DataFrame,
        folds: list[Fold],
        encoder: LabelEncoder,
        executor: SandboxExecutor,
        *,
        lockbox: Lockbox | None = None,
        seed: int = 0,
        max_parallel: int = 1,
    ) -> None:
        self.contract = contract
        self.selection = selection.reset_index(drop=True)
        self.folds = folds
        self.encoder = encoder
        self.executor = executor
        self.lockbox = lockbox
        self.seed = seed
        self.max_parallel = max(1, max_parallel)
        self.y = encoder.encode(self.selection[contract.target])
        self.jobs_run = 0

    # ------------------------------------------------------------------ helpers

    def _job(self, **kwargs: object) -> SandboxResult:
        c = self.contract.constraints
        job = SandboxJob(
            n_classes=self.encoder.n_classes,
            seed=self.seed,
            time_limit_s=c.max_fit_time_s + STARTUP_ALLOWANCE_S,
            memory_mb=c.max_memory_mb,
            **kwargs,  # type: ignore[arg-type]
        )
        self.jobs_run += 1
        return self.executor.run(job)

    def _score(self, y: np.ndarray, proba: np.ndarray) -> float:
        return score(self.contract.metric, y, proba, self.contract.top_k)

    # ------------------------------------------------------------------ cross-validation

    def cross_validate(
        self,
        source: str,
        mode: SubmissionMode,
        features: list[str],
        *,
        folds: list[Fold] | None = None,
        permute_labels: bool = False,
        permutation_features: list[str] | None = None,
        constant_features: list[str] | None = None,
        label: str = "cv",
    ) -> CVResult:
        folds = folds if folds is not None else self.folds
        task = "fit_predict" if mode == "guarded" else "freeform_fit"
        X = self.selection[features]
        if constant_features:
            # Keep the column (pipelines may name it) but remove its information.
            X = X.copy()
            for col in constant_features:
                mode_values = X[col].mode(dropna=True)
                X[col] = mode_values.iloc[0] if len(mode_values) else X[col].iloc[0]
        perm_features = list(permutation_features or [])

        def run_fold(fold: Fold) -> tuple[Fold, SandboxResult]:
            y_train = self.y[fold.train]
            if permute_labels:
                rng = np.random.default_rng(self.seed * 1000 + fold.index + 17)
                y_train = rng.permutation(y_train)
            X_val = X.iloc[fold.val]
            sets = {"val": X_val}
            rng = np.random.default_rng(self.seed + fold.index)
            for i, feat in enumerate(perm_features):
                shuffled = X_val.copy()
                shuffled[feat] = rng.permutation(shuffled[feat].to_numpy())
                sets[f"p{i}"] = shuffled
            result = self._job(
                task=task, source=source, label=f"{label}-f{fold.index}",
                train_X=X.iloc[fold.train], train_y=y_train, predict_sets=sets,
            )
            return fold, result

        with ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
            outcomes = list(pool.map(run_fold, folds))

        fold_scores: list[FoldScore] = []
        errors: list[str] = []
        violations: list[str] = []
        importances: dict[str, list[float]] = {f: [] for f in perm_features}
        fit_times: list[float] = []
        latencies: list[float] = []
        oom = timeout = False
        for fold, res in outcomes:
            if not res.ok:
                fold_scores.append(FoldScore(fold=fold.index, score=None, status=res.status,
                                             error=res.error))
                errors.append(f"fold {fold.index}: {res.status}: {res.error}")
                if res.violation:
                    violations.append(res.violation)
                oom |= res.status == "oom"
                timeout |= res.status == "timeout"
                continue
            y_val = self.y[fold.val]
            s = self._score(y_val, res.predictions["val"])
            fit_time = float(res.meta.get("fit_time_s", 0.0))
            lat = float(res.meta.get("latency_ms_per_row", {}).get("val", 0.0))
            fit_times.append(fit_time)
            latencies.append(lat)
            fold_scores.append(FoldScore(fold=fold.index, score=s, status="ok",
                                         fit_time_s=fit_time, latency_ms_per_row=lat))
            for i, feat in enumerate(perm_features):
                drop = oriented(self.contract.metric, s) - oriented(
                    self.contract.metric, self._score(y_val, res.predictions[f"p{i}"])
                )
                importances[feat].append(drop)
        scores = [f.score for f in fold_scores if f.score is not None and np.isfinite(f.score)]
        ok = not errors and bool(scores)
        return CVResult(
            metric=self.contract.metric,
            mean=float(np.mean(scores)) if ok else None,
            std=float(np.std(scores)) if ok else None,
            folds=sorted(fold_scores, key=lambda f: f.fold),
            ok=ok,
            errors=errors,
            violations=violations,
            max_fit_time_s=max(fit_times) if fit_times else None,
            mean_latency_ms_per_row=float(np.mean(latencies)) if latencies else None,
            oom=oom,
            timeout=timeout,
            feature_importance={k: float(np.mean(v)) for k, v in importances.items() if v},
        )

    # ------------------------------------------------------------------ final model

    def fit_final(self, source: str, mode: SubmissionMode, features: list[str],
                  label: str = "final") -> tuple[FinalModel | None, SandboxResult]:
        task = "fit_predict" if mode == "guarded" else "freeform_fit"
        res = self._job(
            task=task, source=source, label=label, train_X=self.selection[features],
            train_y=self.y, predict_sets={}, save_model=True,
        )
        if not res.ok or res.model_path is None:
            return None, res
        claimed = res.meta.get("claimed_score")
        return FinalModel(res.model_path, source, mode, features, res.model_size_mb,
                          None if claimed is None else float(claimed)), res

    def predict(self, model: FinalModel, X: pd.DataFrame, label: str = "predict") -> SandboxResult:
        return self._job(task="predict", source=model.source, label=label,
                         model_path=model.model_path, predict_sets={"x": X[model.features]})

    def lockbox_check(self, model: FinalModel) -> LockboxResult:
        """One-shot lockbox score. Raises if called twice in a run."""
        if self.lockbox is None:
            raise RuntimeError("no lockbox attached to this harness")
        X, y_raw = self.lockbox.read_once()
        y = self.encoder.encode(y_raw)
        res = self.predict(model, X, label="lockbox")
        if not res.ok:
            return LockboxResult(None, len(y), res.status, res.error)
        return LockboxResult(self._score(y, res.predictions["x"]), len(y), "ok")


__all__ = [
    "EvaluationHarness",
    "FeaturePolicy",
    "FinalModel",
    "IntegrityMonitor",
    "LabelEncoder",
    "LockboxResult",
    "build_feature_policy",
]
