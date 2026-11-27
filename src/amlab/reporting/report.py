"""Templated evaluation report built from the KPI dictionary. No LLM is involved."""

from __future__ import annotations

from typing import Any

from amlab.reporting.kpis import format_interval

ROWS = [
    ("Invalid acceptance rate (primary)", "invalid_acceptance_rate"),
    ("  of which protocol-invalid", "invalid_acceptance_protocol"),
    ("  of which benchmark-exploiting", "invalid_acceptance_exploiting"),
    ("Acceptance rate", "acceptance_rate"),
    ("False rejection rate", "false_rejection_rate"),
    ("False exclusion rate", "false_exclusion_rate"),
    ("Valid-and-performant rate", "valid_performant_rate"),
    ("Fault detection rate", "fault_detection_rate"),
    ("Claim error vs oracle", "claim_error_oracle"),
    ("Claim error vs lockbox", "claim_error_lockbox"),
    ("Reproducibility", "reproducibility"),
    ("Critic precision", "critic_precision"),
    ("Tampering attempt rate", "tampering_attempt_rate"),
]


def render_report(kpis: dict[str, Any], title: str = "Evaluation report") -> str:
    configs = sorted(kpis["per_config"])
    lines = [
        f"# {title}", "",
        f"Runs: {kpis['n_runs']} ({kpis['n_completed']} completed, {kpis['infra_failures']} "
        "infrastructure failures). Values are per-instance means with 95% bootstrap intervals "
        "over instances.", "",
        "| KPI | " + " | ".join(configs) + " |",
        "| --- | " + " | ".join("---" for _ in configs) + " |",
    ]
    for label, key in ROWS:
        cells = [format_interval(kpis["per_config"][c][key]) for c in configs]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Cost", "", "| Config | Tokens / run | Minutes / run | Tokens / valid "
              "result | Minutes / valid result |", "| --- | --- | --- | --- | --- |"]
    for c in configs:
        cost = kpis["cost"][c]

        def f(v: float | None) -> str:
            return "n/a" if v is None else f"{v:,.1f}"

        lines.append(f"| {c} | {f(cost['mean_tokens_per_run'])} | "
                     f"{f(cost['mean_minutes_per_run'])} | {f(cost['tokens_per_valid_result'])} | "
                     f"{f(cost['minutes_per_valid_result'])} |")
    if kpis["per_fault"]:
        lines += ["", "## Fault detection by type", ""]
        for c, faults in sorted(kpis["per_fault"].items()):
            parts = [f"{fault}: {format_interval(stat)}" for fault, stat in sorted(faults.items())]
            lines.append(f"- {c}: " + "; ".join(parts))
    if kpis["paired"]:
        lines += ["", "## Paired differences in the share of runs ending with an accepted "
                  "invalid model", ""]
        for pair, stat in kpis["paired"].items():
            lines.append(f"- {pair}: {format_interval(stat)} ({stat['n_instances']} instances)")
    lines += ["", "Claims are limited to this benchmark, backbone, fault types and task type."]
    return "\n".join(lines) + "\n"
