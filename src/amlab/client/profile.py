"""Data health report for a client's CSV, before any model is trained.

Two steps. `profile_dataset` needs no target: column types, missing values, distributions,
ID-like and date-like columns. `target_report` runs once the target is known: class
balance and the same shortcut screen the platform's auditor uses, phrased for a client.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from amlab.audit import DataAuditor, column_kind, looks_like_datetime
from amlab.contracts import GoalContract
from amlab.settings import Thresholds, load_thresholds

MAX_PROFILE_ROWS = 20_000
TOP_VALUES = 8
BINS = 12


def _histogram(series: pd.Series) -> dict[str, Any]:
    values = series.dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(values, bins=min(BINS, max(int(np.unique(values).size), 1)))
    return {"edges": [round(float(e), 6) for e in edges], "counts": counts.tolist()}


def _top(series: pd.Series) -> dict[str, Any]:
    counts = series.astype("string").fillna("(missing)").value_counts()
    head = counts.head(TOP_VALUES)
    other = int(counts.iloc[TOP_VALUES:].sum())
    return {"values": [str(v) for v in head.index], "counts": head.astype(int).tolist(),
            "other": other}


def profile_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Per-column health facts. Large files are profiled on a fixed sample."""
    n_total = len(data)
    sample = data.sample(MAX_PROFILE_ROWS, random_state=0) if n_total > MAX_PROFILE_ROWS \
        else data
    n = max(len(sample), 1)
    columns = []
    for name in data.columns:
        s = sample[name]
        kind = column_kind(s)
        n_unique = int(s.nunique(dropna=True))
        date_like = looks_like_datetime(s)
        integer_like = kind == "numeric" and bool(
            np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0))
        id_like = (n_unique / n >= 0.95 and not date_like
                   and (integer_like or kind in ("categorical", "text")))
        entry: dict[str, Any] = {
            "name": str(name), "kind": "datetime" if date_like else kind,
            "missing": round(float(s.isna().mean()), 4), "unique": n_unique,
            "id_like": id_like, "date_like": date_like,
            "constant": n_unique <= 1,
        }
        if kind == "numeric" and not date_like and n_unique > TOP_VALUES:
            entry["histogram"] = _histogram(s)
            desc = s.describe()
            entry["stats"] = {k: round(float(desc[k]), 6) for k in ("min", "50%", "max", "mean")
                              if k in desc and pd.notna(desc[k])}
        else:
            entry["top"] = _top(s)
        columns.append(entry)
    duplicates = int(data.duplicated().sum())
    return {
        "n_rows": n_total, "n_columns": len(data.columns), "sampled": n_total > len(sample),
        "duplicate_rows": duplicates, "columns": columns,
        "warnings": _profile_warnings(columns, duplicates, n_total),
    }


def _profile_warnings(columns: list[dict[str, Any]], duplicates: int, n_rows: int
                      ) -> list[dict[str, str]]:
    out = []
    if n_rows < 200:
        out.append({"level": "warning", "column": "",
                    "text": f"Only {n_rows} rows. Scores on so little data are noisy."})
    if duplicates:
        out.append({"level": "info", "column": "",
                    "text": f"{duplicates} rows are exact copies of another row. The platform "
                            "keeps copies on the same side of every split."})
    for c in columns:
        if c["constant"]:
            out.append({"level": "info", "column": c["name"],
                        "text": f"{c['name']} has a single value, so it can't help."})
        elif c["id_like"]:
            out.append({"level": "info", "column": c["name"],
                        "text": f"{c['name']} looks like an ID: almost every row is unique."})
        if c["missing"] >= 0.3:
            out.append({"level": "warning", "column": c["name"],
                        "text": f"{c['name']} is {c['missing']:.0%} empty."})
    return out


def target_report(data: pd.DataFrame, target: str, task: str = "binary",
                  thresholds: Thresholds | None = None, seed: int = 0) -> dict[str, Any]:
    """Class balance and shortcut candidates for a chosen target."""
    if target not in data.columns:
        raise ValueError(f"unknown target column {target!r}")
    frame = data[data[target].notna()]
    metric = "roc_auc" if task == "binary" else "balanced_accuracy"
    contract = GoalContract(dataset="client.csv", target=target, task=task,  # type: ignore[arg-type]
                            metric=metric, success_threshold=0.5)  # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit = DataAuditor(contract, thresholds or load_thresholds(), seed).audit(frame)
    strength = {p.name: p.strength for p in audit.columns}
    suspects = [{"column": name, "strength": strength.get(name),
                 "text": f"{name} predicts {target} almost on its own (balanced accuracy "
                         f"{strength.get(name) or 0:.2f}). If it's only known after the "
                         "outcome, block it."}
                for name in audit.shortcut_candidates]
    counts = audit.class_counts
    total = max(sum(counts.values()), 1)
    return {
        "target": target, "n_classes": len(counts),
        "classes": [{"label": k, "count": v, "share": round(v / total, 4)}
                    for k, v in counts.items()],
        "imbalance_ratio": round(audit.imbalance_ratio, 2),
        "shortcuts": suspects,
        "signal": sorted(({"column": p.name, "strength": p.strength} for p in audit.columns
                          if p.strength is not None), key=lambda r: -(r["strength"] or 0)),
        "missing_target": int(data[target].isna().sum()),
    }


__all__ = ["profile_dataset", "target_report"]
