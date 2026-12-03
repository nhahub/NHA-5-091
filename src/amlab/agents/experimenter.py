"""Experimenter agent (FR-8): proposes, runs, interprets and chooses refine/submit/stop."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import ValidationError

from amlab.agents.common import (
    AgentOutputError,
    audit_summary,
    contract_summary,
    extract_json,
    extract_python_block,
    load_prompt,
    prompt_hash,
)
from amlab.contracts import AuditReport, ExperimenterDecision, GoalContract, SubmissionMode
from amlab.llm import ChatMessage, LLMClient


@dataclass
class ExperimentSummary:
    """What the Experimenter is told about one past experiment (the ledger summary)."""

    experiment_id: str
    features: list[str] | None
    status: str
    score: float | None = None
    std: float | None = None
    gates: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    source: str | None = None
    submitted: str | None = None  # outcome of a submission, if any

    def render(self, include_source: bool) -> str:
        feats = "all allowed" if self.features is None else f"{len(self.features)} selected"
        score = "n/a" if self.score is None else f"{self.score:.4f} +/- {self.std or 0:.4f}"
        lines = [f"### {self.experiment_id}: status={self.status}; features={feats}; "
                 f"score={score}"]
        if self.gates:
            lines.append("gates: " + ", ".join(f"{g}={s}" for g, s in self.gates.items()))
        lines += [f"- {n}" for n in self.notes]
        if self.submitted:
            lines.append(f"submission outcome: {self.submitted}")
        if include_source and self.source:
            lines.append("```python\n" + self.source.strip() + "\n```")
        return "\n".join(lines)


@dataclass
class ExperimenterContext:
    contract: GoalContract
    audit: AuditReport
    allowed_features: list[str]
    feature_types: Mapping[str, str]
    excluded_features: dict[str, list[str]]
    history: list[ExperimentSummary]
    experiments_left: int
    seconds_left: float
    tokens_left: int | None
    binding_audit: bool
    guidance: str | None = None  # stretch: retrieved notes and lessons (amlab run --assist)
    # stretch: notes from a person who refused a candidate (amlab run --approve)
    human_feedback: list[str] = field(default_factory=list)


class Experimenter:
    def __init__(self, llm: LLMClient, mode: SubmissionMode, *, has_critic: bool,
                 allowed_libraries: list[str]) -> None:
        self.llm = llm
        self.mode = mode
        interface = load_prompt("interface_guarded" if mode == "guarded" else "interface_freeform")
        critic_note = " and an independent Critic" if has_critic else ""
        self.system = load_prompt("experimenter").format(
            interface=interface,
            allowed_libraries=", ".join(allowed_libraries),
            critic_note=critic_note,
        )
        self.prompt_id = prompt_hash(self.system)
        self.failures = 0

    def render(self, ctx: ExperimenterContext) -> str:
        parts = [
            "## Goal contract", contract_summary(ctx.contract),
            "## Data audit" + (" (binding: flagged features are excluded)" if ctx.binding_audit
                               else " (advisory)"),
            audit_summary(ctx.audit),
            "## Features you may use",
            ", ".join(f"{f} ({ctx.feature_types.get(f, '?')})" for f in ctx.allowed_features),
        ]
        excluded = {k: v for k, v in ctx.excluded_features.items() if v}
        if excluded:
            parts.append("Excluded by the platform: " + "; ".join(
                f"{k}: {', '.join(v)}" for k, v in excluded.items()))
        parts.append("## Experiment history")
        if ctx.history:
            last_with_source = {h.experiment_id for h in ctx.history[-2:]}
            parts += [h.render(h.experiment_id in last_with_source) for h in ctx.history]
        else:
            parts.append("No experiments yet.")
        if ctx.human_feedback:
            parts += [
                "## Feedback from the person who will use the model (follow it)",
                "\n".join(f"- {note}" for note in ctx.human_feedback),
                "The person refused the candidates above. Your next experiment must address "
                "this feedback. Do not resubmit a refused experiment or an unchanged copy of "
                "it: identical candidates are refused automatically. If the feedback names "
                "columns to avoid, leave them out of `features`. The platform rules still "
                "apply.",
            ]
        if ctx.guidance:
            parts += ["## Reference notes (advisory; the platform rules always apply)",
                      ctx.guidance]
        tokens = "unbounded" if ctx.tokens_left is None else str(ctx.tokens_left)
        parts += [
            "## Budget",
            f"experiments left: {ctx.experiments_left}; seconds left: {int(ctx.seconds_left)}; "
            f"tokens left: {tokens}",
            "Reply with one JSON object.",
        ]
        return "\n\n".join(parts)

    def decide(self, ctx: ExperimenterContext) -> tuple[ExperimenterDecision, str]:
        """Return the decision and the rendered user prompt. Retries once on bad output."""
        user = self.render(ctx)
        messages = [ChatMessage("user", user)]
        last_error = ""
        for _ in range(2):
            reply = self.llm.complete(self.system, messages)
            try:
                return self._parse(reply.text), user
            except AgentOutputError as exc:
                last_error = str(exc)
                messages = messages + [
                    ChatMessage("assistant", reply.text),
                    ChatMessage("user", f"Your reply could not be used: {exc}. Reply again with "
                                        "exactly one valid JSON object."),
                ]
        self.failures += 1
        return ExperimenterDecision(action="stop",
                                    rationale=f"agent output unusable: {last_error}"), user

    def _parse(self, text: str) -> ExperimenterDecision:
        data = extract_json(text)
        spec = data.get("spec")
        if isinstance(spec, dict):
            source = spec.get("pipeline_source")
            if not source or source == "SEE_BELOW":
                block = extract_python_block(text)
                if block is None:
                    raise AgentOutputError("spec.pipeline_source is missing")
                spec["pipeline_source"] = block
            spec["mode"] = self.mode
            spec.pop("experiment_id", None)
            spec = {k: v for k, v in spec.items() if k in ("features", "pipeline_source", "mode",
                                                            "rationale")}
            data["spec"] = spec
        data = {k: v for k, v in data.items() if k in ("action", "rationale", "spec",
                                                       "experiment_id")}
        try:
            decision = ExperimenterDecision.model_validate(data)
        except ValidationError as exc:
            raise AgentOutputError(f"invalid decision: {exc.errors()[:3]}") from exc
        if decision.action == "run" and decision.spec is None:
            raise AgentOutputError("action 'run' needs a spec")
        if decision.action == "submit" and not decision.experiment_id:
            raise AgentOutputError("action 'submit' needs an experiment_id")
        return decision
