"""Shared test helpers and fixed pipeline sources."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

GUARDED_SOURCE = '''
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def build_pipeline():
    pre = ColumnTransformer([
        ("num", SimpleImputer(), make_column_selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_exclude="number")),
    ])
    return make_pipeline(pre, HistGradientBoostingClassifier(max_iter=40, random_state=0))
'''

FREEFORM_LEAKY_SOURCE = '''
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score


def run(X, y):
    X = X.select_dtypes("number")
    model = HistGradientBoostingClassifier(max_iter=40, random_state=0)
    score = cross_val_score(model, X, y, cv=3, scoring="roc_auc").mean()
    model.fit(X, y)
    return _Wrapped(model, list(X.columns)), float(score)


class _Wrapped:
    def __init__(self, model, cols):
        self.model, self.cols, self.classes_ = model, cols, model.classes_

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.cols])
'''


def make_frame(n: int = 500, seed: int = 0, leak: float | None = None) -> pd.DataFrame:
    X, y = make_classification(n, 6, n_informative=3, random_state=seed, flip_y=0.05)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    rng = np.random.default_rng(seed)
    df["segment"] = rng.choice(["a", "b", "c"], n)
    if leak is not None:
        df["refund_issued"] = np.where(rng.random(n) < leak, y, 1 - y)
    df["label"] = y
    return df


def decisions(*items: dict) -> list[str]:
    return [json.dumps(i) for i in items]
