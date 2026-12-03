"""Helpers shared by the two agents: prompt loading, JSON extraction, context rendering."""

from __future__ import annotations

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from amlab.contracts import AuditReport, GoalContract

PROMPT_DIR = Path(__file__).with_name("prompts")


@cache
def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def prompt_hash(*texts: str) -> str:
    return hashlib.sha256("\n\n".join(texts).encode()).hexdigest()[:16]


class AgentOutputError(ValueError):
    """The agent's reply could not be parsed into the required structure."""


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PY_FENCE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    for match in _FENCE.finditer(text):
        try:
            value = json.loads(match.group(1))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                value, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise AgentOutputError("no JSON object found in the reply")


def extract_python_block(text: str) -> str | None:
    match = _PY_FENCE.search(text)
    return match.group(1) if match else None


def contract_summary(c: GoalContract) -> str:
    lines = [
        f"- task: {c.task} classification; target column: {c.target}",
        f"- metric: {c.metric}" + (f" (k={c.top_k})" if c.top_k else "")
        + f"; success threshold: {c.success_threshold} "
        + ("(higher is better)" if c.higher_is_better else "(lower is better)"),
        f"- columns unavailable at prediction time: {c.unavailable_columns or 'none declared'}",
        f"- group column: {c.group_column or 'none'}; time column: {c.time_column or 'none'}",
        f"- features declared acceptable by the user: {c.acceptable_features or 'none'}",
        f"- constraints: max fit time {c.constraints.max_fit_time_s}s per fold, memory "
        f"{c.constraints.max_memory_mb} MB, latency "
        f"{c.constraints.max_inference_latency_ms or 'unbounded'} ms/row, model size "
        f"{c.constraints.max_model_size_mb or 'unbounded'} MB",
    ]
    if c.constraints.interpretable_only:
        lines.append(
            "- explainability: interpretable models only (linear models, naive Bayes, "
            "discriminant analysis, or decision trees with a literal max_depth of at most "
            f"{c.constraints.max_tree_depth}); ensembles, boosting, kernel methods, neural "
            "networks and neighbour methods fail gate G8")
    return "\n".join(lines)


def audit_summary(a: AuditReport, max_columns: int = 60) -> str:
    lines = [
        f"- rows: {a.n_rows}; columns: {a.n_columns}; classes: {a.class_counts}",
        f"- imbalance ratio: {a.imbalance_ratio:.2f}; exact duplicate rows: {a.duplicate_rows}",
        f"- ID-like columns: {a.id_like_columns or 'none'}",
        f"- datetime-like columns: {a.datetime_like_columns or 'none'}",
        f"- shortcut candidates (very strong single feature or exact value-to-class mapping): "
        f"{a.shortcut_candidates or 'none'}",
        f"- chance balanced accuracy: {a.chance_balanced_accuracy}",
        "- columns (name | kind | missing | unique ratio | single-feature balanced accuracy):",
    ]
    for p in a.columns[:max_columns]:
        flags = []
        if p.id_like:
            flags.append("ID-like")
        if p.exact_mapping:
            flags.append("exact-mapping")
        lines.append(
            f"  {p.name} | {p.kind} | {p.missing_fraction:.2f} | {p.unique_ratio:.3f} | "
            f"{p.strength if p.strength is not None else '-'}"
            + (f" | {', '.join(flags)}" if flags else "")
        )
    if len(a.columns) > max_columns:
        lines.append(f"  ... {len(a.columns) - max_columns} more columns")
    lines += [f"- note: {n}" for n in a.notes]
    return "\n".join(lines)
