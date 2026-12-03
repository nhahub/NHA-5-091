"""Split manager (FR-2): owns every fold and the hidden lockbox.

Agents never choose splits. Exact duplicate rows and rows that share a declared group are
kept on one side of every split; a declared time column gives forward-chaining folds and a
lockbox taken from the latest time block.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

from amlab.contracts import GoalContract


class SplitError(ValueError):
    pass


class LockboxAlreadyRead(RuntimeError):
    pass


@dataclass(frozen=True)
class Fold:
    index: int
    train: np.ndarray  # positions in the selection frame
    val: np.ndarray


@dataclass
class SplitPlan:
    scheme: str
    folds: list[Fold]
    selection_positions: np.ndarray  # positions in the platform dataset
    lockbox_positions: np.ndarray
    groups: np.ndarray  # group id per selection row (duplicates and declared groups merged)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        return {
            "scheme": self.scheme,
            "n_folds": len(self.folds),
            "n_selection": int(len(self.selection_positions)),
            "n_lockbox": int(len(self.lockbox_positions)),
            "fold_sizes": [[int(len(f.train)), int(len(f.val))] for f in self.folds],
            "notes": self.notes,
        }


class Lockbox:
    """Holds the lockbox rows. Its labels can be read exactly once (FR-2, FR-6)."""

    def __init__(self, frame: pd.DataFrame, target: str) -> None:
        self._frame = frame.reset_index(drop=True)
        self._target = target
        self._read = False

    @property
    def n_rows(self) -> int:
        return len(self._frame)

    @property
    def was_read(self) -> bool:
        return self._read

    def read_once(self) -> tuple[pd.DataFrame, pd.Series]:
        if self._read:
            raise LockboxAlreadyRead("the lockbox has already been read for this run")
        self._read = True
        return self._frame.drop(columns=[self._target]), self._frame[self._target]

    def fingerprint(self) -> str:
        return str(pd.util.hash_pandas_object(self._frame, index=False).sum())


def duplicate_groups(frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Id per row such that rows identical on `feature_columns` share an id."""
    if not feature_columns:
        return np.arange(len(frame))
    hashes = pd.util.hash_pandas_object(frame[feature_columns], index=False).to_numpy()
    return pd.factorize(hashes)[0]


def merged_groups(frame: pd.DataFrame, target: str, group_column: str | None) -> np.ndarray:
    """Connected components over 'same feature row' and 'same declared group' links."""
    features = [c for c in frame.columns if c != target]
    dup = duplicate_groups(frame, features)
    if group_column is None:
        return dup
    declared = pd.factorize(frame[group_column].astype("string").fillna("<NA>"))[0]
    n = len(frame)
    n_dup, n_decl = dup.max() + 1, declared.max() + 1
    # Bipartite graph: row -> duplicate node and row -> declared-group node.
    rows = np.concatenate([np.arange(n), np.arange(n)])
    cols = np.concatenate([n + dup, n + n_dup + declared])
    size = n + n_dup + n_decl
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))
    _, labels = connected_components(graph, directed=False)
    return pd.factorize(labels[:n])[0]


def time_values(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype=float)
    else:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        values = parsed.astype("int64").to_numpy(dtype=float)
        values[parsed.isna().to_numpy()] = np.nan
    if np.isnan(values).any():
        raise SplitError("the time column has missing or unparseable values")
    return values


def time_blocks(values: np.ndarray, n_blocks: int) -> np.ndarray:
    """Block id per row; rows with equal time always share a block."""
    order_values, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    before = np.concatenate([[0], np.cumsum(counts)[:-1]])  # rows strictly earlier
    block_of_unique = np.minimum((before * n_blocks) // len(values), n_blocks - 1)
    del order_values
    return block_of_unique[inverse]


def forward_folds(values: np.ndarray, n_folds: int) -> list[Fold]:
    blocks = time_blocks(values, n_folds + 1)
    folds: list[Fold] = []
    for i in range(n_folds):
        train = np.flatnonzero(blocks <= i)
        val = np.flatnonzero(blocks == i + 1)
        if len(train) and len(val):
            folds.append(Fold(len(folds), train, val))
    if len(folds) < 2:
        raise SplitError("not enough distinct time values for forward-chaining folds")
    return folds


def grouped_folds(
    y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int, *, stratify: bool = True
) -> list[Fold]:
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise SplitError(f"only {n_groups} groups for {n_folds} folds")
    dummy = np.zeros(len(y))
    if stratify:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(dummy, y, groups))
    else:
        # GroupKFold is deterministic; shuffle group labels for seed dependence.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(groups.max() + 1)
        splits = list(GroupKFold(n_splits=n_folds).split(dummy, y, perm[groups]))
    return [Fold(i, tr, va) for i, (tr, va) in enumerate(splits)]


def random_stratified_folds(y: np.ndarray, n_folds: int, seed: int) -> list[Fold]:
    """Plain stratified K-fold with no grouping (used only by the naive C0 reference)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(y)), y))
    return [Fold(i, tr, va) for i, (tr, va) in enumerate(splits)]


class SplitManager:
    def __init__(
        self, contract: GoalContract, *, n_folds: int = 5, lockbox_fraction: float = 0.2,
        seed: int = 0,
    ) -> None:
        if not 0.05 <= lockbox_fraction <= 0.5:
            raise SplitError("lockbox_fraction must be between 0.05 and 0.5")
        if n_folds < 2:
            raise SplitError("n_folds must be at least 2")
        self.contract = contract
        self.n_folds = n_folds
        self.lockbox_fraction = lockbox_fraction
        self.seed = seed

    def plan(self, data: pd.DataFrame) -> SplitPlan:
        c = self.contract
        if data[c.target].isna().any():
            raise SplitError("the target column has missing values")
        y = pd.factorize(data[c.target])[0]
        groups = merged_groups(data, c.target, c.group_column)
        notes: list[str] = []
        n_dup = len(groups) - len(np.unique(groups))
        if n_dup:
            notes.append(f"{n_dup} rows grouped with an identical or same-group row")

        if c.time_column:
            values = time_values(data[c.time_column])
            lock_blocks = max(2, round(1 / self.lockbox_fraction))
            blocks = time_blocks(values, lock_blocks)
            lockbox = np.flatnonzero(blocks == lock_blocks - 1)
            selection = np.flatnonzero(blocks < lock_blocks - 1)
            folds = forward_folds(values[selection], self.n_folds)
            scheme = "forward_chaining"
            notes.append("time column declared: lockbox is the latest time block")
        else:
            lock_splits = max(2, round(1 / self.lockbox_fraction))
            outer = grouped_folds(y, groups, lock_splits, self.seed)
            lockbox, selection = np.sort(outer[0].val), np.sort(outer[0].train)
            folds = grouped_folds(y[selection], groups[selection], self.n_folds, self.seed + 1)
            scheme = "stratified_group_kfold"
        if len(lockbox) == 0 or len(selection) == 0:
            raise SplitError("dataset too small to hold out a lockbox")
        return SplitPlan(
            scheme=scheme,
            folds=folds,
            selection_positions=selection,
            lockbox_positions=lockbox,
            groups=groups[selection],
            notes=notes,
        )

    @staticmethod
    def selection_frame(data: pd.DataFrame, plan: SplitPlan) -> pd.DataFrame:
        return data.iloc[plan.selection_positions].reset_index(drop=True)

    def lockbox(self, data: pd.DataFrame, plan: SplitPlan) -> Lockbox:
        return Lockbox(data.iloc[plan.lockbox_positions], self.contract.target)


__all__ = [
    "Fold",
    "Lockbox",
    "LockboxAlreadyRead",
    "SplitError",
    "SplitManager",
    "SplitPlan",
    "duplicate_groups",
    "forward_folds",
    "grouped_folds",
    "merged_groups",
    "random_stratified_folds",
    "time_blocks",
    "time_values",
]
