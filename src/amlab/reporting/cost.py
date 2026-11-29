"""Per-run cost report from the ledger: tokens and calls per role and model, priced when the
LLM config carries a price list, plus the cheap/strong split when routing was on."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from amlab.ledger import read_ledger


def _prices(llm: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """model name -> price list, from every config recorded in run_started."""
    out: dict[str, dict[str, Any]] = {}
    for conf in llm.values():
        if isinstance(conf, dict) and conf.get("pricing") and conf.get("model"):
            out[conf["model"]] = conf["pricing"]
    return out


def cost_report(ledger_path: Path) -> dict[str, Any]:
    entries = read_ledger(ledger_path)
    started: dict[str, Any] = next(
        (e["payload"] for e in entries if e["kind"] == "run_started"), {})
    prices = _prices(started.get("llm", {}))
    usage: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "failed_calls": 0, "input_tokens": 0, "output_tokens": 0,
                 "latency_s": 0.0})
    for e in entries:
        if e["kind"] != "llm_call":
            continue
        p = e["payload"]
        row = usage[(p["role"], p["model"])]
        row["calls"] += 1
        row["failed_calls"] += 1 if p.get("error") else 0
        row["input_tokens"] += int(p.get("input_tokens") or 0)
        row["output_tokens"] += int(p.get("output_tokens") or 0)
        row["latency_s"] += float(p.get("latency_s") or 0.0)
    rows = []
    totals: Counter[str] = Counter()
    currency = None
    for (role, model), row in sorted(usage.items()):
        price = prices.get(model) or next(
            (v for k, v in prices.items() if model.startswith(k) or k.startswith(model)), None)
        cost = None
        if price:
            cost = (row["input_tokens"] * float(price.get("input_per_1m", 0))
                    + row["output_tokens"] * float(price.get("output_per_1m", 0))) / 1e6
            currency = price.get("currency", currency)
            totals["cost"] += cost
        totals["tokens"] += row["input_tokens"] + row["output_tokens"]
        totals["calls"] += row["calls"]
        rows.append({"role": role, "model": model, **row,
                     "latency_s": round(row["latency_s"], 1),
                     "cost": None if cost is None else round(cost, 6)})
    routing = Counter(e["payload"]["tier"] for e in entries if e["kind"] == "routing")
    priced = all(r["cost"] is not None for r in rows) and bool(rows)
    return {
        "config_id": started.get("config", {}).get("config_id"),
        "rows": rows,
        "total_tokens": totals["tokens"],
        "total_calls": totals["calls"],
        "total_cost": round(totals["cost"], 6) if priced else None,
        "currency": currency,
        "routing": dict(routing) or None,
    }


def render_cost_report(report: dict[str, Any]) -> str:
    lines = ["# Cost report", "",
             "| role | model | calls | input tokens | output tokens | cost |",
             "|---|---|---|---|---|---|"]
    for r in report["rows"]:
        cost = "not priced" if r["cost"] is None else f"{r['cost']:.4f} {report['currency']}"
        lines.append(f"| {r['role']} | {r['model']} | {r['calls']} | {r['input_tokens']} | "
                     f"{r['output_tokens']} | {cost} |")
    total = ("not priced (add `pricing` to the LLM config)" if report["total_cost"] is None
             else f"{report['total_cost']:.4f} {report['currency']}")
    lines += ["", f"Total: {report['total_tokens']} tokens in {report['total_calls']} calls; "
                  f"cost {total}."]
    if report["routing"]:
        lines.append("Routing: " + ", ".join(f"{k} model for {v} turns"
                                             for k, v in sorted(report["routing"].items())))
    return "\n".join(lines) + "\n"


def write_cost_report(run_dir: Path) -> dict[str, Any]:
    report = cost_report(run_dir / "ledger.jsonl")
    (run_dir / "cost_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "cost_report.md").write_text(render_cost_report(report), encoding="utf-8")
    return report
