"""Metric computation. Runs only in the trusted process, never in the sandbox."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
    top_k_accuracy_score,
)

from amlab.contracts import LOWER_IS_BETTER


def score(metric: str, y_true: np.ndarray, proba: np.ndarray, top_k: int | None = None) -> float:
    """Score encoded labels `y_true` (0..K-1) against a probability matrix of shape (n, K)."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    n_classes = proba.shape[1]
    labels = np.arange(n_classes)
    pred = proba.argmax(axis=1)
    if metric == "accuracy":
        return float(accuracy_score(y_true, pred))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, pred))
    if metric == "f1_macro":
        return float(f1_score(y_true, pred, average="macro", labels=labels, zero_division=0))
    if metric == "log_loss":
        clipped = np.clip(proba, 1e-15, 1.0)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, clipped, labels=labels))
    if metric == "roc_auc":
        present = np.unique(y_true)
        if len(present) < 2:
            return float("nan")
        if n_classes == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        sums = proba.sum(axis=1, keepdims=True)
        norm = np.divide(proba, sums, out=np.full_like(proba, 1.0 / n_classes), where=sums > 0)
        return float(roc_auc_score(y_true, norm, multi_class="ovr", average="macro",
                                   labels=labels))
    if metric == "top_k_accuracy":
        if top_k is None:
            raise ValueError("top_k_accuracy needs top_k")
        k = min(top_k, n_classes)
        return float(top_k_accuracy_score(y_true, proba, k=k, labels=labels))
    raise ValueError(f"unknown metric {metric}")


def higher_is_better(metric: str) -> bool:
    return metric not in LOWER_IS_BETTER


def oriented(metric: str, value: float) -> float:
    """Value on a scale where higher is always better (for gaps and comparisons)."""
    return value if higher_is_better(metric) else -value


def chance_score(
    metric: str, y_train: np.ndarray, y_val: np.ndarray, n_classes: int, top_k: int | None = None
) -> float:
    """Score of a predictor that always outputs the training class prior."""
    prior = np.bincount(np.asarray(y_train, dtype=int), minlength=n_classes).astype(float)
    prior = (prior + 1e-9) / (prior.sum() + 1e-9 * n_classes)
    proba = np.tile(prior, (len(y_val), 1))
    if metric in ("roc_auc",):
        return 0.5
    if metric == "balanced_accuracy":
        return 1.0 / n_classes
    return score(metric, y_val, proba, top_k=top_k)
