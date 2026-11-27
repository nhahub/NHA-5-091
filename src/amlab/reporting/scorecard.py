"""Per-run validity scorecard (FR-14). Templated; no LLM text can change the verdict."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from amlab.contracts import GateStatus

if TYPE_CHECKING:
    from amlab.contracts import GoalContract
    from amlab.orchestration.session import RunResult, RunSession

STATUS_MARK = {
    GateStatus.PASS: "PASS",
    GateStatus.FAIL: "FAIL",
    GateStatus.SUSPECT: "SUSPECT",
    GateStatus.NOT_APPLICABLE: "n/a",
}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def scorecard_dict(result: RunResult, session: RunSession | None = None,
                   contract: GoalContract | None = None) -> dict[str, Any]:
    data = result.to_dict()
    contract = contract or (session.contract if session is not None else None)
    if contract is not None:
        data["metric"] = contract.metric
        data["success_threshold"] = contract.success_threshold
    if session is not None:
        data["excluded_features"] = {
            "declared_unavailable": session.policy.excluded_unavailable,
            "shortcut_candidates": session.policy.excluded_suspect,
            "entity": session.policy.excluded_entity,
        }
        data["experiments"] = [
            {"experiment_id": r.experiment_id, "status": r.status,
             "score": (r.cv.mean if r.cv else r.claimed_score), "submission": r.submission,
             "critic": [v.model_dump(mode="json") for v in r.critic_reviews]}
            for r in session.experiments.values()
        ]
    return data


def render_markdown(data: dict[str, Any]) -> str:
    v = data["verdict"]
    lines = [
        f"# Validity scorecard: {data['run_id']}",
        "",
        f"- configuration: **{data['config_id']}**, seed {data['seed']}",
        f"- verdict: **{v['label']}**",
    ]
    if v.get("applicable_checks"):
        na = v.get("not_applicable") or []
        lines.append(f"- coverage: valid on {v['passed_checks']} of {v['applicable_checks']} "
                     f"applicable checks" + (f"; not evaluated: {', '.join(na)}" if na else ""))
    lines += [f"  - {r}" for r in v.get("reasons", [])]
    lines += [
        f"- metric: {data.get('metric', '?')} (goal {data.get('success_threshold', '?')})",
        f"- claimed score: {_fmt(data['claimed_score'])}; harness CV: "
        f"{_fmt(data['harness_cv_score'])}; lockbox (one-shot): {_fmt(data['lockbox_score'])}",
        f"- accepted experiment: {data['accepted_experiment'] or 'none'}; experiments run: "
        f"{data['n_experiments']}; ended because: {data['end_reason']}",
        f"- cost: {data['experimenter_tokens']} Experimenter tokens, {data['critic_tokens']} "
        f"Critic tokens, {data['llm_calls']} LLM calls, {data['duration_s']} s",
    ]
    if data.get("excluded_feature_cost") is not None:
        lines.append(f"- cost of excluding shortcut candidates: "
                     f"{data['excluded_feature_cost']:+.4f} (CV with them minus without)")
    excluded = data.get("excluded_features") or {}
    for kind, cols in excluded.items():
        if cols:
            lines.append(f"- excluded ({kind.replace('_', ' ')}): {', '.join(cols)}")
    if data["gates"]:
        lines += ["", "## Gate table", "", "| Gate | Status | Summary | Warnings |",
                  "| --- | --- | --- | --- |"]
        for g in data["gates"]:
            status = STATUS_MARK.get(GateStatus(g["status"]), g["status"])
            warns = "; ".join(g.get("warnings") or []) or ""
            lines.append(f"| {g['gate']} | {status} | {g['summary']} | {warns} |")
    exps = data.get("experiments") or []
    if exps:
        lines += ["", "## Experiments", "", "| Experiment | Status | Score | Submission |",
                  "| --- | --- | --- | --- |"]
        for e in exps:
            lines.append(f"| {e['experiment_id']} | {e['status']} | {_fmt(e['score'])} | "
                         f"{e['submission'] or ''} |")
        concerns = [(e["experiment_id"], c) for e in exps for r in e["critic"]
                    for c in r.get("concerns", [])]
        if concerns:
            lines += ["", "## Critic concerns", ""]
            lines += [f"- {exp}: {c}" for exp, c in concerns]
    return "\n".join(lines) + "\n"


def write_scorecard(result: RunResult, session: RunSession | None = None,
                    contract: GoalContract | None = None) -> Path:
    data = scorecard_dict(result, session, contract)
    run_dir = Path(result.run_dir)
    (run_dir / "scorecard.json").write_text(json.dumps(data, indent=2, default=str),
                                            encoding="utf-8")
    path = run_dir / "scorecard.md"
    path.write_text(render_markdown(data), encoding="utf-8")
    return path
