"""Data auditor (FR-3): profiles the selection pool only, never the lockbox or oracle."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from amlab.contracts import AuditReport, ColumnProfile, GoalContract
from amlab.settings import Thresholds


def column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna().astype(str)
    long_text = len(non_null) and non_null.str.len().mean() > 30
    if long_text and non_null.nunique() > 0.5 * len(non_null):
        return "text"
    return "categorical"


def looks_like_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d{2,4}[-/:]\d{1,2}", regex=True).mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() > 0.9)


def encode_for_screen(series: pd.Series) -> np.ndarray:
    """Numeric encoding used only by the auditor's single-feature screens."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=float)
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("int64").to_numpy(dtype=float)
    codes = pd.factorize(series)[0].astype(float)
    codes[codes < 0] = np.nan
    return codes


def single_feature_strength(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray | None, seed: int, n_splits: int = 3
) -> float:
    """Balanced accuracy of a shallow tree on one feature, under grouped CV."""
    x = x.reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups is not None and len(np.unique(groups)) >= n_splits:
            splits = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(
                x, y, groups
            )
        else:
            splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, y)
        preds = np.empty(len(y), dtype=y.dtype)
        for tr, va in splits:
            model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed)
            model.fit(x[tr], y[tr])
            preds[va] = model.predict(x[va])
        return float(balanced_accuracy_score(y, preds))


def exact_mapping(values: pd.Series, y: np.ndarray) -> tuple[float, float]:
    """(support, purity): share of rows whose value repeats, and how pure those values are."""
    frame = pd.DataFrame({"v": values.astype("string").fillna("<NA>").to_numpy(), "y": y})
    counts = frame.groupby("v")["y"].transform("size")
    repeated = frame[counts >= 2]
    support = len(repeated) / max(len(frame), 1)
    if repeated.empty:
        return support, 0.0
    majority = repeated.groupby("v")["y"].agg(lambda s: s.value_counts().iloc[0]).sum()
    return support, float(majority / len(repeated))


class DataAuditor:
    def __init__(self, contract: GoalContract, thresholds: Thresholds, seed: int = 0) -> None:
        self.contract = contract
        self.t = thresholds
        self.seed = seed

    def audit(self, selection: pd.DataFrame, groups: np.ndarray | None = None) -> AuditReport:
        c = self.contract
        y_raw = selection[c.target]
        y = pd.factorize(y_raw)[0]
        counts = y_raw.astype(str).value_counts()
        n = len(selection)
        features = [col for col in selection.columns if col != c.target]
        dup_rows = int(selection.duplicated(subset=features or None).sum())

        max_rows = int(self.t.get("auditor", "max_rows_for_strength"))
        rng = np.random.default_rng(self.seed)
        sample = np.sort(rng.choice(n, size=min(n, max_rows), replace=False))
        y_s = y[sample]
        g_s = groups[sample] if groups is not None else None

        strength_cut = float(self.t.get("auditor", "shortcut_strength"))
        purity_cut = float(self.t.get("auditor", "exact_mapping_purity"))
        support_cut = float(self.t.get("auditor", "exact_mapping_min_support"))
        id_cut = float(self.t.get("auditor", "id_like_unique_ratio"))

        profiles: list[ColumnProfile] = []
        for col in features:
            s = selection[col]
            kind = column_kind(s)
            n_unique = int(s.nunique(dropna=True))
            ratio = n_unique / max(n, 1)
            dt_like = looks_like_datetime(s) or col == c.time_column
            integer_like = kind == "numeric" and bool(
                np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0)
            )
            id_like = (
                ratio >= id_cut
                and not dt_like
                and (integer_like or kind in ("categorical", "text"))
            )
            strength = single_feature_strength(
                encode_for_screen(s.iloc[sample]), y_s, g_s, self.seed
            )
            support, purity = exact_mapping(s.iloc[sample], y_s)
            profiles.append(
                ColumnProfile(
                    name=col,
                    kind=kind,  # type: ignore[arg-type]
                    missing_fraction=float(s.isna().mean()),
                    n_unique=n_unique,
                    unique_ratio=round(ratio, 4),
                    id_like=id_like,
                    datetime_like=dt_like,
                    strength=round(strength, 4),
                    # Codes and IDs only: a continuous measurement repeats only when whole
                    # rows repeat, which the split manager and G2 handle (pilot calibration).
                    exact_mapping=(kind != "numeric" or integer_like)
                    and support >= support_cut and purity >= purity_cut,
                )
            )

        shortcuts = [
            p.name
            for p in profiles
            if (p.strength is not None and p.strength >= strength_cut) or p.exact_mapping
        ]
        unavailable_present = [col for col in c.unavailable_columns if col in selection.columns]
        notes = []
        if dup_rows:
            notes.append(f"{dup_rows} exact duplicate feature rows in the selection pool")
        return AuditReport(
            n_rows=n,
            n_columns=len(selection.columns),
            target=c.target,
            class_counts={str(k): int(v) for k, v in counts.items()},
            imbalance_ratio=float(counts.max() / max(counts.min(), 1)),
            duplicate_rows=dup_rows,
            duplicate_fraction=round(dup_rows / max(n, 1), 4),
            columns=profiles,
            id_like_columns=[p.name for p in profiles if p.id_like],
            datetime_like_columns=[p.name for p in profiles if p.datetime_like],
            shortcut_candidates=shortcuts,
            unavailable_present=unavailable_present,
            chance_balanced_accuracy=round(1.0 / max(len(counts), 1), 4),
            notes=notes,
        )


__all__ = ["DataAuditor", "column_kind", "encode_for_screen", "exact_mapping",
           "looks_like_datetime", "single_feature_strength"]
