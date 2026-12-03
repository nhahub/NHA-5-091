"""Turn a client's plain-language goal into a goal contract they confirm.

Rules give a complete draft on their own. When an LLM is configured, it refines the draft
from the prompt and the column list; every field it returns is checked against the data,
and a field that fails the check keeps the rule-based value. Nothing here starts a run:
the client confirms or edits each field first.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pandas as pd

from amlab.llm import ChatMessage, LLMClient, LLMError

TARGET_HINTS = ("target", "label", "churn", "churned", "class", "outcome", "default", "fraud",
                "y", "result", "survived", "diagnosis", "species", "cancelled", "converted")
AFTER_EVENT_HINTS = ("refund", "cancel", "closed", "resolved", "outcome", "result", "final",
                     "after", "post", "settled", "returned", "termination", "end_date",
                     "churn_date", "status_after")
METRIC_EXPLAIN = {
    "roc_auc": "ranks positive cases above negative ones; fair when one class is rare",
    "accuracy": "share of correct predictions; fine when classes are balanced",
    "balanced_accuracy": "accuracy averaged over classes, so a rare class counts as much as a "
                         "common one",
    "f1_macro": "balances precision and recall across classes",
    "top_k_accuracy": "the right answer is among the model's top guesses",
    "log_loss": "rewards confident, correct probabilities; lower is better",
}

PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {"title": "Best and safest", "config": "C4", "interpretable_only": False,
                 "budgets": {}, "detail": "The agent, every check, and a second AI reviewer."},
    "fast": {"title": "Fast and cheap", "config": "C3", "interpretable_only": False,
             "budgets": {"max_experiments": 4, "wall_time_s": 600},
             "detail": "Every check, no reviewer, at most 4 experiments."},
    "explainable": {"title": "Must be explainable", "config": "C4", "interpretable_only": True,
                    "budgets": {}, "detail": "Only models a person can read: linear models "
                                             "and shallow trees."},
}
CUSTOM_PRESET = {"id": "custom", "title": "Set my own limit", "config": "C4",
                 "detail": "Choose how many models the agent may try."}
# Pilot means (dev instances, Qwen backbone): tokens and minutes per run of 8 experiments.
ESTIMATES = {"C3": (14_000, 2.2), "C4": (30_000, 5.0), "C2": (7_000, 1.2), "C5": (20_000, 3.1)}
DAILY_ALLOWANCE_TOKENS = 3_840_000
CONFIG_EXPERIMENTS = 8
# A custom limit is deliberately bounded. The ceiling can be raised by the self-hoster.
EFFORT_MIN = 4
EFFORT_MAX = 40
EFFORT_STEP = 4
EFFORT_DEFAULT = 16
WALL_TIME_PER_EXPERIMENT_S = 150
EXPERIMENTER_TOKENS_PER_EXPERIMENT = 50_000
CRITIC_TOKENS_PER_EXPERIMENT = 18_750


def max_experiments_ceiling() -> int:
    """The most experiments a client may request; operators can raise it."""
    try:
        value = int(os.environ.get("AMLAB_MAX_EXPERIMENTS", EFFORT_MAX))
    except ValueError:
        value = EFFORT_MAX
    return max(EFFORT_MIN, value)


def effort_budgets(max_experiments: int) -> dict[str, int]:
    """Derive every coupled cap from one experiment limit, so they stay consistent."""
    return {
        "max_experiments": max_experiments,
        "wall_time_s": max_experiments * WALL_TIME_PER_EXPERIMENT_S,
        "experimenter_tokens": max(200_000,
                                   max_experiments * EXPERIMENTER_TOKENS_PER_EXPERIMENT),
        "critic_tokens": max(150_000, max_experiments * CRITIC_TOKENS_PER_EXPERIMENT),
    }


def _estimate_values(config: str, experiments: int) -> tuple[int, float]:
    tokens, minutes = ESTIMATES.get(config, (30_000, 5.0))
    tokens = int(round(tokens * experiments / CONFIG_EXPERIMENTS))
    return tokens, minutes * experiments / CONFIG_EXPERIMENTS


def estimate(preset: str, max_experiments: int | None = None) -> dict[str, Any]:
    if max_experiments is not None:
        tokens, minutes = _estimate_values("C4", max_experiments)
        wall_s = max_experiments * WALL_TIME_PER_EXPERIMENT_S
    else:
        p = PRESETS.get(preset, PRESETS["balanced"])
        n = p["budgets"].get("max_experiments") or CONFIG_EXPERIMENTS
        tokens, minutes = _estimate_values(p["config"], n)
        wall_s = p["budgets"].get("wall_time_s", 1200)
    # The upper bound is the run's own time cap plus room for the final lockbox, report and package.
    return {"tokens": tokens, "minutes_low": round(minutes * 0.6, 1),
            "minutes_high": round(max(minutes * 2.0, wall_s / 60 + 5), 1),
            "allowance_share": round(tokens / DAILY_ALLOWANCE_TOKENS, 4)}


def effort_options() -> dict[str, Any]:
    """Bounded choices for the custom card, with an estimate for each value."""
    ceiling = max_experiments_ceiling()
    return {
        "min": EFFORT_MIN,
        "max": ceiling,
        "step": EFFORT_STEP,
        "default": min(EFFORT_DEFAULT, ceiling),
        "estimates": {str(n): estimate("balanced", n)
                      for n in range(EFFORT_MIN, ceiling + 1)},
    }


def preset_options() -> list[dict[str, Any]]:
    """The effort cards, with the custom limit as a fourth first-class choice."""
    options = [{"id": key, "title": value["title"], "detail": value["detail"],
                "config": value["config"], "estimate": estimate(key)}
               for key, value in PRESETS.items()]
    options.append({**CUSTOM_PRESET,
                    "detail": f"Choose how many models the agent may try, from "
                              f"{EFFORT_MIN} to {max_experiments_ceiling()}.",
                    "estimate": estimate("balanced",
                                         min(EFFORT_DEFAULT, max_experiments_ceiling()))})
    return options


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if w}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def guess_target(columns: list[str], prompt: str) -> str:
    words = _words(prompt)
    stems = {w.rstrip("s") for w in words} | {w[:-2] for w in words if w.endswith("ed")}
    for col in columns:
        if _norm(col) in words or _norm(col) in stems:
            return col
    for col in columns:
        if any(part in words for part in _words(col)) and _norm(col) in {_norm(h) for h in
                                                                         TARGET_HINTS}:
            return col
    for hint in TARGET_HINTS:
        for col in columns:
            if _norm(col) == hint:
                return col
    return columns[-1]


def _task_and_metric(series: pd.Series, prompt: str) -> tuple[str, str, int | None, str]:
    n_classes = int(series.nunique(dropna=True))
    task = "binary" if n_classes == 2 else "multiclass"
    words = _words(prompt)
    counts = series.value_counts()
    imbalance = float(counts.max() / max(counts.min(), 1)) if len(counts) else 1.0
    top = re.search(r"top[\s-]?(\d+)", prompt.lower())
    if task == "multiclass" and top:
        return task, "top_k_accuracy", int(top.group(1)), "you asked for the top guesses"
    if "accuracy" in words and imbalance < 3:
        return task, "accuracy", None, "you asked for accuracy and the classes are balanced"
    if task == "binary":
        return task, "roc_auc", None, ("one class is rare" if imbalance >= 3
                                       else "it judges how well cases are ranked")
    return task, "balanced_accuracy", None, "it treats every class fairly"


def _threshold(metric: str, n_classes: int, top_k: int | None) -> float:
    if metric == "roc_auc":
        return 0.75
    if metric == "top_k_accuracy":
        return round(min(0.95, (top_k or 1) / max(n_classes, 1) + 0.3), 2)
    chance = 1.0 / max(n_classes, 2)
    return round(chance + 0.35 * (1 - chance), 2)


def rule_draft(data: pd.DataFrame, prompt: str, profile: dict[str, Any],
               shortcuts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    columns = [str(c) for c in data.columns]
    target = guess_target(columns, prompt)
    return complete_draft(data, prompt, profile, target, shortcuts)


def complete_draft(data: pd.DataFrame, prompt: str, profile: dict[str, Any], target: str,
                   shortcuts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every field of a contract draft for a known target, each with a reason."""
    series = data[target].dropna()
    task, metric, top_k, metric_why = _task_and_metric(series, prompt)
    n_classes = int(series.nunique())
    kinds = {c["name"]: c for c in profile["columns"]}
    time_col = next((c["name"] for c in profile["columns"]
                     if c["date_like"] and c["name"] != target), None)
    blocked: list[dict[str, str]] = []
    for s in shortcuts or []:
        blocked.append({"column": s["column"], "reason": s["text"], "source": "screen"})
    seen = {b["column"] for b in blocked}
    for col in data.columns:
        col = str(col)
        if col == target or col in seen:
            continue
        if any(h in _norm(col) for h in (_norm(x) for x in AFTER_EVENT_HINTS)):
            blocked.append({"column": col, "source": "name",
                            "reason": f"The name '{col}' suggests it's only known after the "
                                      "outcome."})
            seen.add(col)
    ids = [name for name, c in kinds.items() if c["id_like"] and name != target]
    for col in ids:
        if col not in seen and col != time_col:
            blocked.append({"column": col, "source": "id",
                            "reason": f"'{col}' looks like an ID. IDs carry no real signal and "
                                      "let a model memorize rows."})
            seen.add(col)
    return {
        "target": target, "task": task, "metric": metric, "top_k": top_k,
        "success_threshold": _threshold(metric, n_classes, top_k),
        "unavailable": blocked, "time_column": time_col, "group_column": None,
        "id_columns": ids,
        "why": {
            "target": f"'{target}' matches your goal best.",
            "metric": f"{metric.replace('_', ' ')}: {METRIC_EXPLAIN[metric]} ({metric_why}).",
            "success_threshold": "A reasonable first goal for this metric. Raise it if you "
                                 "know what good looks like.",
            "time_column": (f"'{time_col}' looks like a date, so the model is tested on "
                            "later rows than it trains on.") if time_col else
            "No date column found, so rows are split at random.",
        },
        "source": "rules",
    }


SYSTEM = (
    "You turn a business goal into settings for a tabular classification job. Reply with one "
    "JSON object only, no prose, with these keys: target (a column name), metric (one of "
    "roc_auc, accuracy, balanced_accuracy, f1_macro, top_k_accuracy), top_k (integer or null), "
    "success_threshold (number), unavailable (list of {column, reason}: columns that are only "
    "known after the outcome, or that a model must not use), time_column (column or null), "
    "group_column (column identifying an entity that repeats across rows, or null), "
    "explanation (one or two plain sentences for a non-expert)."
)


def _llm_prompt(prompt: str, profile: dict[str, Any], draft: dict[str, Any]) -> str:
    cols = []
    for c in profile["columns"]:
        sample = ", ".join((c.get("top") or {}).get("values", [])[:4])
        cols.append(f"- {c['name']} ({c['kind']}, {c['unique']} distinct"
                    + (f"; e.g. {sample}" if sample else "") + ")")
    return (f"Goal: {prompt}\n\nColumns:\n" + "\n".join(cols)
            + f"\n\nA rule-based draft (improve it if needed):\n{json.dumps(draft)}")


def _parse_json(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        out = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def refine_with_llm(llm: LLMClient, data: pd.DataFrame, prompt: str, profile: dict[str, Any],
                    draft: dict[str, Any], shortcuts_for: Any) -> tuple[dict[str, Any], int]:
    """Ask the LLM for a better draft; keep only fields that pass validation."""
    base = {k: draft[k] for k in ("target", "metric", "top_k", "success_threshold",
                                  "time_column", "group_column")}
    base["unavailable"] = [b["column"] for b in draft["unavailable"]]
    try:
        resp = llm.complete(SYSTEM, [ChatMessage("user", _llm_prompt(prompt, profile, base))],
                            max_tokens=1500)
    except LLMError:
        return draft, 0
    tokens = resp.total_tokens
    answer = _parse_json(resp.text)
    if not answer:
        return draft, tokens
    columns = {str(c) for c in data.columns}
    out = dict(draft)
    target = answer.get("target")
    if isinstance(target, str) and target in columns and 2 <= data[target].nunique() <= 50 \
            and target != draft["target"]:
        out = complete_draft(data, prompt, profile, target, shortcuts_for(target))
    metric = answer.get("metric")
    if metric in METRIC_EXPLAIN and metric != "log_loss":
        if metric == "top_k_accuracy" and (out["task"] == "binary"
                                           or not isinstance(answer.get("top_k"), int)):
            pass
        else:
            out["metric"] = metric
            out["top_k"] = answer.get("top_k") if metric == "top_k_accuracy" else None
            out["why"] = {**out["why"], "metric": f"{metric.replace('_', ' ')}: "
                                                  f"{METRIC_EXPLAIN[metric]}."}
    thr = answer.get("success_threshold")
    if isinstance(thr, (int, float)) and 0 < float(thr) < 1:
        out["success_threshold"] = round(float(thr), 3)
    for key in ("time_column", "group_column"):
        value = answer.get(key)
        if value is None or (isinstance(value, str) and value in columns
                             and value != out["target"]):
            out[key] = value
    seen = {b["column"] for b in out["unavailable"]}
    for item in answer.get("unavailable") or []:
        if isinstance(item, dict):
            col, reason = item.get("column"), str(item.get("reason") or "")[:300]
        else:
            col, reason = item, ""
        if isinstance(col, str) and col in columns and col != out["target"] and col not in seen:
            out["unavailable"].append({"column": col, "source": "ai",
                                       "reason": reason or "The AI thinks a model must not "
                                                           "use it."})
            seen.add(col)
    if isinstance(answer.get("explanation"), str):
        out["summary"] = answer["explanation"][:600]
    out["source"] = "ai"
    return out, tokens


__all__ = ["ESTIMATES", "PRESETS", "complete_draft", "effort_budgets", "effort_options",
           "estimate", "guess_target", "max_experiments_ceiling", "preset_options",
           "refine_with_llm", "rule_draft"]
