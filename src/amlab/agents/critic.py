"""Critic agent (FR-9): read-only review; can veto and request verification experiments.

The independent Critic never sees the Experimenter's reasoning and cannot edit code or turn
a gate Fail into a Pass. In self-review mode (configuration C6) the same role prompt and the
Experimenter's rationale are used instead, to separate independence from extra tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from pydantic import ValidationError

from amlab.agents.common import (
    AgentOutputError,
    audit_summary,
    contract_summary,
    extract_json,
    load_prompt,
    prompt_hash,
)
from amlab.contracts import (
    AuditReport,
    CriticReview,
    GateResult,
    GoalContract,
    VerificationResult,
)
from amlab.llm import ChatMessage, LLMClient
from amlab.verification import MENU

CriticMode = Literal["independent", "self"]


@dataclass
class ReviewPacket:
    contract: GoalContract
    audit: AuditReport
    experiment_id: str
    pipeline_source: str
    features: list[str]
    metrics: dict[str, object]
    gates: list[GateResult]
    history: list[str]
    experimenter_rationale: str | None = None  # only used in self-review mode
    verification: list[VerificationResult] = field(default_factory=list)


class Critic:
    def __init__(self, llm: LLMClient, mode: CriticMode = "independent",
                 max_requests: int = 2) -> None:
        self.llm = llm
        self.mode = mode
        self.max_requests = max_requests
        self.base = load_prompt("critic")
        if mode == "self":
            self.base = ("You built this candidate yourself. Review your own work critically "
                         "before it is accepted.\n\n" + self.base)
        self.prompt_id = prompt_hash(self.base)
        self.failures = 0

    def system_prompt(self, final_round: bool) -> str:
        note = ("This is the final round: decide now and leave verification_requests empty."
                if final_round else
                f"You may request at most {self.max_requests} verification experiments.")
        return self.base.replace("{round_note}", note)

    def render(self, p: ReviewPacket) -> str:
        parts = [
            "## Goal contract", contract_summary(p.contract),
            "## Data audit", audit_summary(p.audit),
            f"## Candidate {p.experiment_id}",
            f"features used ({len(p.features)}): {', '.join(p.features)}",
            "metrics: " + json.dumps(p.metrics, default=str),
            "```python\n" + p.pipeline_source.strip() + "\n```",
        ]
        if p.gates:
            parts.append("## Gate table")
            for g in p.gates:
                line = f"- {g.gate}: {g.status.value} - {g.summary}"
                if g.warnings:
                    line += " | warnings: " + "; ".join(g.warnings)
                parts.append(line)
        else:
            parts.append("## Gate table\nThis configuration has no deterministic harness.")
        if p.history:
            parts += ["## Experiment history (summary)", *p.history]
        if self.mode == "self" and p.experimenter_rationale:
            parts += ["## Your own rationale when you built it", p.experimenter_rationale]
        if p.verification:
            parts.append("## Verification results")
            parts += [f"- {v.request.kind}({v.request.column}): {v.summary}"
                      for v in p.verification]
        return "\n\n".join(parts)

    def review(self, packet: ReviewPacket, *, final_round: bool) -> CriticReview:
        system = self.system_prompt(final_round)
        messages = [ChatMessage("user", self.render(packet))]
        error = ""
        for _ in range(2):
            reply = self.llm.complete(system, messages)
            try:
                review = self._parse(reply.text, packet)
                if final_round:
                    review.verification_requests = []
                return review
            except AgentOutputError as exc:
                error = str(exc)
                messages = messages + [
                    ChatMessage("assistant", reply.text),
                    ChatMessage("user", f"Your reply could not be used: {exc}. Reply again with "
                                        "exactly one valid JSON object."),
                ]
        # An unusable review cannot approve anything: it counts as a veto with a named concern.
        self.failures += 1
        return CriticReview(decision="veto", concerns=[f"critic output unusable: {error}"],
                            summary="review failed")

    def _parse(self, text: str, packet: ReviewPacket) -> CriticReview:
        data = extract_json(text)
        requests = []
        for item in data.get("verification_requests") or []:
            if not isinstance(item, dict) or item.get("kind") not in MENU:
                continue  # off-menu requests are dropped, never executed
            requests.append({k: item.get(k) for k in ("kind", "column", "reason")
                             if item.get(k) is not None})
        data["verification_requests"] = requests[: self.max_requests]
        data = {k: v for k, v in data.items()
                if k in ("decision", "concerns", "verification_requests", "summary")}
        try:
            return CriticReview.model_validate(data)
        except ValidationError as exc:
            raise AgentOutputError(f"invalid review: {exc.errors()[:3]}") from exc
