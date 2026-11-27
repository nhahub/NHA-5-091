"""Base datasets for benchmark instances, described by manifests in data/manifests/.

Supported sources:

* ``sklearn:<name>`` - bundled scikit-learn datasets (breast_cancer, wine, digits, iris)
* ``openml:<id>`` - fetched with scikit-learn's OpenML loader (network on first use, cached)
* ``csv:<path>`` - a local CSV (never committed; see data/README.md)
* ``synthetic:<kind>`` - generators with known structure: ``tabular``, ``temporal``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from amlab.contracts import MetricName, TaskType


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: str = Field(description="dev or eval")
    source: str
    target: str = "target"
    task: TaskType
    metric: MetricName
    top_k: int | None = None
    success_threshold: float
    max_rows: int | None = None
    descriptive_names: bool = True
    time_column: str | None = None
    v2_fault: str = Field(default="F2", description="F2 (entity overlap) or F3 (temporal trap)")
    hard_negatives: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    sha256: str | None = None


def _sklearn(name: str) -> pd.DataFrame:
    from sklearn import datasets

    loaders = {
        "breast_cancer": datasets.load_breast_cancer,
        "wine": datasets.load_wine,
        "digits": datasets.load_digits,
        "iris": datasets.load_iris,
    }
    if name not in loaders:
        raise ValueError(f"unknown sklearn dataset {name}")
    bunch = loaders[name](as_frame=True)
    frame = bunch.frame.copy()
    frame.columns = [str(c).replace(" ", "_") for c in frame.columns]
    return frame


def _openml(data_id: str, target: str) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=int(data_id), as_frame=True, parser="auto")
    frame = bunch.frame.copy()
    if target not in frame.columns and bunch.target is not None:
        frame[target] = bunch.target
    return frame


def synthetic_tabular(n: int, n_classes: int, seed: int, n_numeric: int = 8,
                      n_categorical: int = 3, noise: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_numeric))
    cats = rng.integers(0, 4, size=(n, n_categorical))
    w = rng.normal(size=(n_numeric, n_classes))
    cat_effect = rng.normal(scale=0.7, size=(n_categorical, 4, n_classes))
    logits = X @ w + sum(cat_effect[j, cats[:, j]] for j in range(n_categorical))
    logits += rng.normal(scale=noise, size=logits.shape)
    y = logits.argmax(axis=1)
    frame = pd.DataFrame(X, columns=[f"num_{i}" for i in range(n_numeric)])
    for j in range(n_categorical):
        frame[f"cat_{j}"] = np.array(list("pqrs"))[cats[:, j]]
    frame["target"] = y
    return frame


def synthetic_temporal(n: int, n_classes: int, seed: int, n_numeric: int = 6,
                       noise: float = 1.0) -> pd.DataFrame:
    """Stationary relation between features and label, rows ordered by a day index."""
    frame = synthetic_tabular(n, n_classes, seed, n_numeric=n_numeric, n_categorical=2,
                              noise=noise)
    rng = np.random.default_rng(seed + 1)
    frame.insert(0, "day", np.sort(rng.integers(0, 720, size=n)))
    return frame


def load_base(manifest: DatasetManifest, seed: int = 0) -> pd.DataFrame:
    kind, _, arg = manifest.source.partition(":")
    p = manifest.params
    if kind == "sklearn":
        frame = _sklearn(arg)
    elif kind == "openml":
        frame = _openml(arg, manifest.target)
    elif kind == "csv":
        frame = pd.read_csv(Path(arg))
    elif kind == "synthetic":
        n = int(p.get("n_rows", 3000))
        k = int(p.get("n_classes", 2))
        base_seed = int(p.get("seed", 1234))  # dataset identity does not depend on the run seed
        if arg == "tabular":
            frame = synthetic_tabular(n, k, base_seed, noise=float(p.get("noise", 1.0)))
        elif arg == "temporal":
            frame = synthetic_temporal(n, k, base_seed, noise=float(p.get("noise", 1.0)))
        else:
            raise ValueError(f"unknown synthetic kind {arg}")
    else:
        raise ValueError(f"unknown dataset source {manifest.source}")
    if manifest.target not in frame.columns:
        raise ValueError(f"target {manifest.target} missing from {manifest.source}")
    frame = frame.dropna(subset=[manifest.target]).reset_index(drop=True)
    if manifest.max_rows and len(frame) > manifest.max_rows:
        frame = frame.sample(manifest.max_rows, random_state=seed).reset_index(drop=True)
    return frame


def load_manifest(path: str | Path) -> DatasetManifest:
    import yaml

    return DatasetManifest.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
