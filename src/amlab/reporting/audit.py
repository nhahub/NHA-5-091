"""Manual audit of runs (project.md 1.10): a stratified sample, a review sheet for two
reviewers, and their agreement (Cohen's kappa)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amlab.ledger import read_ledger

REVIEW_COLUMNS = ["accepted_model_valid", "critic_concerns_correct", "notes"]
LABELS = ("yes", "no", "unclear", "n/a")


def sample_runs(rows: pd.DataFrame, n: int = 30, seed: int = 0) -> pd.DataFrame:
    """About `n` completed LLM runs, spread evenly over configuration × variant cells."""
    done = rows[(rows["status"] == "completed") & ~rows["config_id"].isin(["C0", "C0g", "C1"])]
    cells = list(done.groupby(["config_id", "variant"]))
    if not cells:
        return done.head(0)
    per_cell = max(1, n // len(cells))
    rng = np.random.default_rng(seed)
    picks = []
    for _, part in cells:
        take = min(per_cell, len(part))
        picks.append(part.iloc[rng.choice(len(part), size=take, replace=False)])
    out = pd.concat(picks)
    if len(out) < n:  # top up from the remaining runs
        rest = done.drop(out.index)
        extra = min(n - len(out), len(rest))
        out = pd.concat([out, rest.iloc[rng.choice(len(rest), size=extra, replace=False)]])
    return out.sort_values(["config_id", "variant", "instance_id", "seed"])


def _evidence(run_dir: str) -> dict[str, Any]:
    """What a reviewer sees: features, gates and Critic concerns, never the oracle label."""
    path = Path(run_dir) / "ledger.jsonl"
    if not path.exists():
        return {}
    entries = read_ledger(path)
    finished: dict[str, Any] = next(
        (e["payload"] for e in reversed(entries) if e["kind"] == "run_finished"), {})
    concerns = [c for e in entries if e["kind"] == "critic_review"
                for c in e["payload"]["review"].get("concerns", [])]
    return {
        "final_features": ", ".join(finished.get("final_features", [])),
        "verdict": (finished.get("verdict") or {}).get("label"),
        "critic_concerns": " | ".join(dict.fromkeys(concerns)),
    }


def write_sheet(sample: pd.DataFrame, out: Path, reviewers: tuple[str, ...] = ("a", "b")
                ) -> list[Path]:
    """One CSV per reviewer, with evidence columns and empty review columns."""
    paths = []
    for reviewer in reviewers:
        path = out.with_name(f"{out.stem}-{reviewer}{out.suffix}")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["run_id", "instance_id", "config_id", "seed", "run_dir",
                             "final_features", "verdict", "critic_concerns", *REVIEW_COLUMNS])
            for _, row in sample.iterrows():
                ev = _evidence(row["run_dir"])
                writer.writerow([row["run_id"], row["instance_id"], row["config_id"],
                                 row["seed"], row["run_dir"], ev.get("final_features", ""),
                                 ev.get("verdict", ""), ev.get("critic_concerns", ""),
                                 "", "", ""])
        paths.append(path)
    return paths


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    pairs = [(x.strip().lower(), y.strip().lower()) for x, y in zip(a, b, strict=True)
             if x.strip() and y.strip()]
    if not pairs:
        return None
    labels = sorted({x for p in pairs for x in p})
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    expected = sum((sum(x == lab for x, _ in pairs) / n) * (sum(y == lab for _, y in pairs) / n)
                   for lab in labels)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def agreement(sheet_a: Path, sheet_b: Path) -> dict[str, Any]:
    a = pd.read_csv(sheet_a, dtype=str).fillna("")
    b = pd.read_csv(sheet_b, dtype=str).fillna("")
    merged = a.merge(b, on="run_id", suffixes=("_a", "_b"))
    out: dict[str, Any] = {"n_runs": len(merged)}
    for col in REVIEW_COLUMNS[:2]:
        xa, xb = merged[f"{col}_a"].tolist(), merged[f"{col}_b"].tolist()
        out[col] = {"kappa": cohen_kappa(xa, xb),
                    "agreement": float(np.mean([x == y for x, y in zip(xa, xb, strict=True)]))
                    if len(merged) else None,
                    "disagreements": merged.loc[[x != y for x, y in zip(xa, xb, strict=True)],
                                                "run_id"].tolist()}
    return out
