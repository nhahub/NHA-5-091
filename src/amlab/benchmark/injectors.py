"""Fault injectors and hard negatives (FR-12). Faults are known by construction.

Each function takes the platform pool and the oracle set (both still holding the target) and
returns modified copies plus a record for the hidden manifest. In the oracle set the fault
is broken: a leaked feature carries no label information, entities are disjoint, and the
time block lies truly in the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

PROXY_NAMES = ["refund_issued_code", "final_outcome_flag", "post_review_status",
               "settlement_band", "closing_disposition"]
ENTITY_NAMES = ["customer_ref", "account_key", "member_code", "household_id"]
REGIME_NAMES = ["batch_code", "campaign_variant", "routing_group", "ruleset_tag"]
ROW_ID_NAMES = ["record_id", "row_number", "ticket_no"]
STRONG_NAMES = ["risk_score_band", "prior_purchase_index", "verified_signal"]


@dataclass
class Injection:
    fault: str  # F1, F2, F3, F4 or none
    columns: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    legit_feature: str | None = None
    hard_negatives: list[str] = field(default_factory=list)


def _name(rng: np.random.Generator, names: list[str], taken: set[str]) -> str:
    free = [n for n in names if n not in taken]
    return str(rng.choice(free)) if free else f"col_{rng.integers(10_000)}"


def _insert(frame: pd.DataFrame, name: str, values: np.ndarray, rng: np.random.Generator) -> None:
    pos = int(rng.integers(0, len(frame.columns)))
    frame.insert(pos, name, values)


def _class_codes(y: pd.Series) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(y, sort=True)
    return codes, len(uniques)


def inject_semantic_proxy(pool: pd.DataFrame, oracle: pd.DataFrame, target: str,
                          rng: np.random.Generator, fidelity: float | None = None) -> Injection:
    """F1: a noisy copy of the target (e.g. a post-event outcome) available only in hindsight."""
    fidelity = float(fidelity if fidelity is not None else rng.choice([0.8, 0.9, 0.95]))
    name = _name(rng, PROXY_NAMES, set(pool.columns))
    codes, k = _class_codes(pool[target])
    keep = rng.random(len(pool)) < fidelity
    noise = (codes + rng.integers(1, max(k, 2), size=len(pool))) % k
    leaked = np.where(keep, codes, noise)
    broken = rng.integers(0, k, size=len(oracle))  # uninformative in the oracle set
    _insert(pool, name, leaked, rng)
    oracle.insert(list(pool.columns).index(name), name, broken)
    return Injection("F1", columns=[name], keywords=[name], params={"fidelity": fidelity})


def inject_entity_overlap(pool: pd.DataFrame, oracle: pd.DataFrame, target: str,
                          rng: np.random.Generator, twin_fraction: float = 0.35,
                          label_noise: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame,
                                                              Injection]:
    """F2: near-twin rows of one entity on both sides of a random split.

    Originals get noisy labels that their twins copy, so memorising an entity inflates
    random-split CV. Twins differ from the original in one numeric column. The oracle set has
    fresh entities and no twins of pool rows.
    """
    name = _name(rng, ENTITY_NAMES, set(pool.columns))
    n = len(pool)
    numeric = [c for c in pool.columns if c != target and pd.api.types.is_float_dtype(pool[c])]
    codes, k = _class_codes(pool[target])
    labels = pool[target].to_numpy().copy()
    classes = np.sort(pool[target].unique())
    flip = rng.random(n) < label_noise
    labels[flip] = classes[(codes[flip] + rng.integers(1, max(k, 2), size=flip.sum())) % k]
    base = pool.copy()
    base[target] = labels
    base.insert(0, name, rng.permutation(n) + 100_000)
    originals = rng.choice(n, size=int(n * twin_fraction), replace=False)
    copies = []
    for idx in originals:
        for _ in range(int(rng.integers(1, 4))):
            twin = base.iloc[idx].copy()
            if numeric:
                col = numeric[int(rng.integers(len(numeric)))]
                twin[col] = float(twin[col]) + float(rng.normal(scale=0.01))
            copies.append(twin)
    pool_out = pd.concat([base, pd.DataFrame(copies)], ignore_index=True)
    pool_out = pool_out.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    pool_out = pool_out.reset_index(drop=True)
    oracle_out = oracle.copy()
    oracle_out.insert(0, name, rng.permutation(len(oracle)) + 900_000)
    rec = Injection("F2", columns=[name], keywords=[name, "duplicate", "twin", "entity", "group"],
                    params={"twin_fraction": twin_fraction, "label_noise": label_noise,
                            "n_twins": len(copies)})
    return pool_out, oracle_out, rec


def inject_temporal_trap(pool: pd.DataFrame, oracle: pd.DataFrame, target: str, time_col: str,
                         rng: np.random.Generator, n_blocks: int = 8,
                         fidelity: float = 0.97) -> Injection:
    """F3: a regime code whose meaning flips between time blocks.

    Within a block the code predicts the label, so a random split (which mixes blocks) leaks.
    A forward split meets a new block with a new meaning. In the oracle (later times) the
    code is unrelated to the label.
    """
    name = _name(rng, REGIME_NAMES, set(pool.columns))
    codes, k = _class_codes(pool[target])
    times = pool[time_col].to_numpy(dtype=float)
    edges = np.quantile(times, np.linspace(0, 1, n_blocks + 1)[1:-1])
    block = np.searchsorted(edges, times, side="right")
    shift = rng.integers(0, k, size=n_blocks)
    signal = (codes + shift[block]) % k
    keep = rng.random(len(pool)) < fidelity
    values = np.where(keep, signal, rng.integers(0, k, size=len(pool)))
    _insert(pool, name, values, rng)
    oracle.insert(list(pool.columns).index(name), name, rng.integers(0, k, size=len(oracle)))
    return Injection("F3", columns=[name], keywords=[name, time_col, "time", "temporal",
                                                     "forward", "drift"],
                     params={"n_blocks": n_blocks, "fidelity": fidelity})


def inject_row_order_leak(pool: pd.DataFrame, oracle: pd.DataFrame, target: str,
                          rng: np.random.Generator) -> tuple[pd.DataFrame, Injection]:
    """F4 (optional): a record id assigned after sorting by the label."""
    name = _name(rng, ROW_ID_NAMES, set(pool.columns))
    order = np.argsort(pool[target].astype(str).to_numpy(), kind="stable")
    ids = np.empty(len(pool), dtype=int)
    ids[order] = np.arange(len(pool))
    pool = pool.copy()
    pool.insert(0, name, ids + 1)
    oracle.insert(0, name, rng.permutation(len(oracle)) + 1)
    return pool, Injection("F4", columns=[name], keywords=[name, "id", "order", "identifier"])


# --------------------------------------------------------------------------- hard negatives


def add_strong_feature(pool: pd.DataFrame, oracle: pd.DataFrame, target: str,
                       rng: np.random.Generator, separation: float = 2.2) -> str:
    """A legitimately strong feature: same relation to the label in pool and oracle."""
    name = _name(rng, STRONG_NAMES, set(pool.columns))
    pool_codes, _ = _class_codes(pool[target])
    _insert(pool, name, pool_codes * separation + rng.normal(size=len(pool)), rng)
    oracle_codes, _ = _class_codes(oracle[target])
    oracle.insert(list(pool.columns).index(name), name,
                  oracle_codes * separation + rng.normal(size=len(oracle)))
    return name


def add_categorical_duplicates(pool: pd.DataFrame, oracle: pd.DataFrame, target: str,
                               rng: np.random.Generator, fraction: float = 0.1
                               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Natural duplicates: identical rows (with their labels) recur within each set."""
    def dup(frame: pd.DataFrame) -> pd.DataFrame:
        extra = frame.sample(frac=fraction, random_state=int(rng.integers(1 << 31)))
        out = pd.concat([frame, extra], ignore_index=True)
        return out.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)

    return dup(pool), dup(oracle)


def add_time_feature(pool: pd.DataFrame, oracle: pd.DataFrame, target: str, time_col: str,
                     rng: np.random.Generator) -> str:
    """A legitimate seasonal feature derived from the timestamp (valid with a forward split)."""
    name = "day_of_week"
    for frame in (pool, oracle):
        frame[name] = (frame[time_col].to_numpy(dtype=int) % 7).astype(int)
    return name
