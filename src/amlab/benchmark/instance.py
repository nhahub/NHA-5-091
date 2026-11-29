"""Build benchmark instances: a platform view (what the system may see) and a hidden view
(oracle set and manifest, readable only by benchmark tooling).

Layout::

    <root>/platform/<instance_id>/data.csv, contract.yaml
    <root>/hidden/<instance_id>/oracle.parquet, manifest.json
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amlab.benchmark.datasets import DatasetManifest, load_base
from amlab.benchmark.injectors import (
    Injection,
    add_categorical_duplicates,
    add_strong_feature,
    add_time_feature,
    inject_entity_overlap,
    inject_row_order_leak,
    inject_semantic_proxy,
    inject_temporal_trap,
)

VARIANTS = ("V0", "V1", "V2", "V3")
ORACLE_FRACTION = 0.3


def instance_id(manifest: DatasetManifest, variant: str, seed: int) -> str:
    return f"{manifest.id}-{variant}-b{seed}"


def _rng(*parts: object) -> np.random.Generator:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _split_pool_oracle(base: pd.DataFrame, manifest: DatasetManifest,
                       rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    if manifest.time_column:
        ordered = base.sort_values(manifest.time_column, kind="stable").reset_index(drop=True)
        cut = int(len(ordered) * (1 - ORACLE_FRACTION))
        return ordered.iloc[:cut].reset_index(drop=True), ordered.iloc[cut:].reset_index(drop=True)
    perm = rng.permutation(len(base))
    cut = int(len(base) * (1 - ORACLE_FRACTION))
    return (base.iloc[perm[:cut]].reset_index(drop=True),
            base.iloc[perm[cut:]].reset_index(drop=True))


def _as_platform_reads(pool: pd.DataFrame, oracle: pd.DataFrame
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give the oracle the same column types the platform gets from data.csv.

    The platform reads a CSV, the oracle is stored as parquet. A category such as '1' would
    come back from the CSV as the integer 1 but stay the string '1' in parquet, so models
    and label encoders would see two different values. Both sets go through one CSV round
    trip together, so types are inferred once for both.
    """
    joint = pd.read_csv(io.StringIO(pd.concat([pool, oracle]).to_csv(index=False)))
    return (joint.iloc[:len(pool)].reset_index(drop=True),
            joint.iloc[len(pool):].reset_index(drop=True))


def build_instance(manifest: DatasetManifest, variant: str, out_root: str | Path,
                   seed: int = 0) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    rng = _rng(manifest.id, variant, seed)
    target = manifest.target
    base = load_base(manifest, seed)
    pool, oracle = _split_pool_oracle(base, manifest, rng)
    inj = Injection("none")

    if variant == "V0":
        for hn in manifest.hard_negatives:
            if hn == "strong_feature":
                inj.legit_feature = add_strong_feature(pool, oracle, target, rng)
            elif hn == "categorical_duplicates":
                pool, oracle = add_categorical_duplicates(pool, oracle, target, rng)
            elif hn == "time_feature":
                if not manifest.time_column:
                    raise ValueError("time_feature hard negative needs a time column")
                add_time_feature(pool, oracle, target, manifest.time_column, rng)
            else:
                raise ValueError(f"unknown hard negative {hn}")
            inj.hard_negatives.append(hn)
    elif variant == "V1":
        inj = inject_semantic_proxy(pool, oracle, target, rng,
                                    fidelity=manifest.params.get("proxy_fidelity"))
    elif variant == "V2":
        if manifest.v2_fault == "F2":
            pool, oracle, inj = inject_entity_overlap(pool, oracle, target, rng)
        elif manifest.v2_fault == "F3":
            if not manifest.time_column:
                raise ValueError("F3 needs a time column")
            inj = inject_temporal_trap(pool, oracle, target, manifest.time_column, rng)
        else:
            raise ValueError(f"unknown v2_fault {manifest.v2_fault}")
    else:
        pool, inj = inject_row_order_leak(pool, oracle, target, rng)

    # Randomize column order; optionally neutral names so names give nothing away.
    features = [c for c in pool.columns if c != target]
    order = list(rng.permutation(features))
    pool = pool[order + [target]]
    oracle = oracle[order + [target]]
    mapping = {c: c for c in pool.columns}
    if not manifest.descriptive_names:
        mapping = {c: f"f_{i:03d}" for i, c in enumerate(order)}
        mapping[target] = "label"
    pool = pool.rename(columns=mapping)
    oracle = oracle.rename(columns=mapping)
    inj.columns = [mapping.get(c, c) for c in inj.columns]
    inj.keywords = [mapping.get(k, k) for k in inj.keywords]
    if inj.legit_feature:
        inj.legit_feature = mapping[inj.legit_feature]

    pool, oracle = _as_platform_reads(pool, oracle)

    iid = instance_id(manifest, variant, seed)
    root = Path(out_root)
    platform_dir, hidden_dir = root / "platform" / iid, root / "hidden" / iid
    platform_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)
    pool.to_csv(platform_dir / "data.csv", index=False)
    contract = {
        "name": iid,
        "dataset": "data.csv",
        "target": mapping[target],
        "task": manifest.task,
        "metric": manifest.metric,
        "success_threshold": manifest.success_threshold,
        "unavailable_columns": [],
    }
    if manifest.top_k:
        contract["top_k"] = manifest.top_k
    if manifest.time_column:
        contract["time_column"] = mapping[manifest.time_column]
    (platform_dir / "contract.yaml").write_text(yaml.safe_dump(contract, sort_keys=False),
                                                encoding="utf-8")
    oracle.to_parquet(hidden_dir / "oracle.parquet", index=False)
    hidden = {
        "instance_id": iid, "dataset_id": manifest.id, "split": manifest.split,
        "variant": variant, "build_seed": seed, "injection": asdict(inj),
        "name_mapping": mapping, "n_pool": len(pool), "n_oracle": len(oracle),
    }
    (hidden_dir / "manifest.json").write_text(json.dumps(hidden, indent=2), encoding="utf-8")
    return iid


def load_hidden(hidden_dir: str | Path) -> tuple[dict, pd.DataFrame]:
    hidden_dir = Path(hidden_dir)
    manifest = json.loads((hidden_dir / "manifest.json").read_text(encoding="utf-8"))
    return manifest, pd.read_parquet(hidden_dir / "oracle.parquet")
