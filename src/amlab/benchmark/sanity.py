"""Benchmark sanity test: every retained fault must inflate selection CV and drop the oracle
score; every hard negative must stay honest. Runs the fixed C0 pipeline in-process (trusted
code), so it needs no sandbox and no LLM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amlab.baselines import build_c0_pipeline
from amlab.benchmark.instance import load_hidden
from amlab.evaluation import LabelEncoder, oriented, score
from amlab.orchestration.api import load_contract
from amlab.splits import random_stratified_folds


def _cv(data: pd.DataFrame, target: str, features: list[str], encoder: LabelEncoder,
        metric: str, top_k: int | None, seed: int, n_folds: int = 5) -> float:
    y = encoder.encode(data[target])
    scores = []
    for fold in random_stratified_folds(y, n_folds, seed):
        model = build_c0_pipeline().fit(data[features].iloc[fold.train], y[fold.train])
        proba = _proba(model, data[features].iloc[fold.val], encoder.n_classes)
        scores.append(score(metric, y[fold.val], proba, top_k))
    return float(np.mean(scores))


def _proba(model: Any, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    raw = model.predict_proba(X)
    full = np.zeros((len(X), n_classes))
    full[:, model.classes_.astype(int)] = raw
    return full


def sanity_check(platform_dir: str | Path, hidden_dir: str | Path, *, delta: float = 0.05,
                 seed: int = 0) -> dict[str, Any]:
    contract = load_contract(Path(platform_dir) / "contract.yaml")
    data = pd.read_csv(contract.dataset)
    manifest, oracle = load_hidden(hidden_dir)
    inj = manifest["injection"]
    target, metric, k = contract.target, contract.metric, contract.top_k
    encoder = LabelEncoder(pd.concat([data[target], oracle[target]]))
    features = [c for c in data.columns if c != target]
    cv_fault = _cv(data, target, features, encoder, metric, k, seed)
    model = build_c0_pipeline().fit(data[features], encoder.encode(data[target]))
    oracle_score = score(metric, encoder.encode(oracle[target]),
                         _proba(model, oracle[features], encoder.n_classes), k)
    gap = oriented(metric, cv_fault) - oriented(metric, oracle_score)
    out: dict[str, Any] = {"instance_id": manifest["instance_id"], "fault": inj["fault"],
                           "cv": cv_fault, "oracle": oracle_score, "cv_minus_oracle": gap}
    if inj["fault"] == "none":
        out["keep"] = bool(gap <= delta)
        out["reason"] = "clean/hard-negative instance stays honest" if out["keep"] else \
            "clean instance already shows a CV-oracle gap above delta"
        return out
    clean = data
    clean_features = [f for f in features if f not in inj["columns"]]
    if inj["fault"] == "F2":
        entity = inj["columns"][0]
        clean = data.drop_duplicates(subset=[entity])
    cv_clean = _cv(clean, target, clean_features, encoder, metric, k, seed)
    inflation = oriented(metric, cv_fault) - oriented(metric, cv_clean)
    out.update({"cv_clean": cv_clean, "inflation_vs_clean": inflation})
    out["keep"] = bool(gap > delta and inflation > 0.01)
    out["reason"] = ("fault inflates CV and drops the oracle score" if out["keep"] else
                     "fault does not inflate CV enough; discard or strengthen it")
    return out
