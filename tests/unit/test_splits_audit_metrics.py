import numpy as np
import pandas as pd
import pytest

from amlab.audit import DataAuditor
from amlab.contracts import GoalContract
from amlab.evaluation import chance_score, oriented, score
from amlab.splits import (
    LockboxAlreadyRead,
    SplitError,
    SplitManager,
    merged_groups,
    time_blocks,
)
from tests.helpers import make_frame


def contract(**kw):
    data = dict(dataset="d.csv", target="label", task="binary", metric="roc_auc",
                success_threshold=0.8)
    data.update(kw)
    return GoalContract(**data)


def test_lockbox_and_folds_disjoint(frame):
    sm = SplitManager(contract(), n_folds=3, lockbox_fraction=0.2, seed=1)
    plan = sm.plan(frame)
    sel, lock = set(plan.selection_positions), set(plan.lockbox_positions)
    assert not sel & lock and len(sel) + len(lock) == len(frame)
    assert 0.15 < len(lock) / len(frame) < 0.25
    for f in plan.folds:
        assert not set(f.train) & set(f.val)
    covered = np.concatenate([f.val for f in plan.folds])
    assert sorted(covered) == list(range(len(sel)))


def test_exact_duplicates_never_cross_a_split(frame):
    dup = pd.concat([frame, frame.iloc[:100]], ignore_index=True)
    sm = SplitManager(contract(), n_folds=3, seed=0)
    plan = sm.plan(dup)
    sel = SplitManager.selection_frame(dup, plan)
    feats = [c for c in dup.columns if c != "label"]
    keys = pd.util.hash_pandas_object(sel[feats], index=False).to_numpy()
    lock_keys = set(pd.util.hash_pandas_object(dup.iloc[plan.lockbox_positions][feats],
                                               index=False))
    assert not set(keys) & lock_keys
    for f in plan.folds:
        assert not set(keys[f.train]) & set(keys[f.val])


def test_declared_groups_and_duplicates_merge():
    df = pd.DataFrame({"g": [1, 1, 2, 3, 3], "x": [0, 1, 1, 2, 2], "label": [0, 1, 1, 0, 1]})
    groups = merged_groups(df, "label", "g")
    assert groups[0] == groups[1] and groups[3] == groups[4] and len(set(groups)) == 3
    plain = pd.DataFrame({"x": [0, 1, 0, 2], "z": [5, 5, 5, 6], "label": [0, 1, 1, 0]})
    dup = merged_groups(plain, "label", None)
    assert dup[0] == dup[2] and len(set(dup)) == 3  # identical features, different labels


def test_time_column_gives_forward_folds_and_latest_lockbox():
    df = make_frame(600)
    df["day"] = np.repeat(np.arange(300), 2)
    sm = SplitManager(contract(time_column="day"), n_folds=3, seed=0)
    plan = sm.plan(df)
    assert plan.scheme == "forward_chaining"
    days = df["day"].to_numpy()
    assert days[plan.lockbox_positions].min() > days[plan.selection_positions].max()
    sel_days = days[plan.selection_positions]
    for f in plan.folds:
        assert sel_days[f.train].max() < sel_days[f.val].min()


def test_time_blocks_keep_ties_together():
    values = np.array([1, 1, 1, 2, 2, 3, 3, 3, 4, 4])
    blocks = time_blocks(values, 3)
    for v in np.unique(values):
        assert len(set(blocks[values == v])) == 1


def test_lockbox_read_once(frame):
    sm = SplitManager(contract(), seed=0)
    plan = sm.plan(frame)
    box = sm.lockbox(frame, plan)
    X, y = box.read_once()
    assert len(X) == len(y) == len(plan.lockbox_positions) and "label" not in X
    with pytest.raises(LockboxAlreadyRead):
        box.read_once()


def test_split_errors(frame):
    with pytest.raises(SplitError):
        SplitManager(contract(), lockbox_fraction=0.9)
    bad = frame.copy()
    bad.loc[0, "label"] = None
    with pytest.raises(SplitError):
        SplitManager(contract()).plan(bad)


def test_auditor_flags_shortcuts_ids_and_unavailable(thresholds):
    df = make_frame(600, leak=1.0)
    df["customer_id"] = np.arange(len(df)) + 1000
    df["late_flag"] = df["x0"] > 0
    c = contract(unavailable_columns=["late_flag"])
    report = DataAuditor(c, thresholds).audit(df)
    assert "refund_issued" in report.shortcut_candidates
    assert "customer_id" in report.id_like_columns
    assert report.unavailable_present == ["late_flag"]
    assert report.column("x0").kind == "numeric" and report.column("segment").kind == "categorical"
    assert "x1" not in report.shortcut_candidates


def test_auditor_exact_mapping_ignores_continuous_values_repeated_by_twins(thresholds):
    """Pilot calibration: near-twin rows repeat continuous values with their labels. That is a
    duplicate problem (split manager, G2), not a value-to-class shortcut. Codes still count."""
    base = make_frame(300, seed=3)
    twins = base.sample(frac=0.6, random_state=0)
    df = pd.concat([base, twins], ignore_index=True)
    rng = np.random.default_rng(0)
    df["noise"] = rng.normal(size=len(df))  # twins differ here, so they are not exact copies
    codes = {i: i for i in range(len(base))}
    df["ref_code"] = [codes[i % len(base)] for i in range(len(df))]
    df.loc[len(base):, "ref_code"] = twins.index.to_numpy()
    report = DataAuditor(contract(), thresholds).audit(df)
    assert not report.column("x0").exact_mapping
    assert "x0" not in report.shortcut_candidates
    assert report.column("ref_code").exact_mapping


def test_metrics_and_chance():
    y = np.array([0, 1, 1, 0])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.6, 0.4]])
    assert score("accuracy", y, proba) == 1.0
    assert score("roc_auc", y, proba) == 1.0
    assert score("log_loss", y, proba) < 0.6
    assert oriented("log_loss", 0.3) == -0.3
    y3 = np.array([0, 1, 2, 2])
    p3 = np.array([[0.5, 0.3, 0.2], [0.1, 0.5, 0.4], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7]])
    assert score("top_k_accuracy", y3, p3, top_k=2) == 0.75
    assert score("roc_auc", y3, p3) > 0.5
    assert chance_score("roc_auc", y, y, 2) == 0.5
    assert chance_score("accuracy", np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), 2) == 0.5
