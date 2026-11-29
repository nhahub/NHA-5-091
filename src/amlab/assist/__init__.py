"""Stretch features for interactive use (project.md 1.13).

Cost-aware model routing, human approval before acceptance, and retrieval over practice
notes and past runs. They are built outside the evaluated system: the matrix runner never
passes an `Assist`, so the C2 to C5 comparison cannot be affected. `amlab run` turns them
on with --route, --approve and --assist, and every use is recorded in the run's ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from amlab.assist.approval import (
    ApprovalDecision,
    Approver,
    ConsoleApprover,
    FileApprover,
    render_request,
)
from amlab.assist.knowledge import (
    ExperienceMemory,
    NoteRetriever,
    dataset_signature,
    estimators_in,
    render_guidance,
)
from amlab.assist.routing import RoutedClient, RoutingPolicy


@dataclass
class Assist:
    router: RoutedClient | None = None
    policy: RoutingPolicy = field(default_factory=RoutingPolicy)
    approver: Approver | None = None
    notes: NoteRetriever | None = None
    memory: ExperienceMemory | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "routing": None if self.router is None else {
                tier: {"provider": c.provider, "model": c.model}
                for tier, c in self.router.clients.items()},
            "approval": None if self.approver is None else type(self.approver).__name__,
            "notes": self.notes is not None,
            "memory": None if self.memory is None else str(self.memory.path),
        }


__all__ = ["ApprovalDecision", "Approver", "Assist", "ConsoleApprover", "ExperienceMemory",
           "FileApprover", "NoteRetriever", "RoutedClient", "RoutingPolicy",
           "dataset_signature", "estimators_in", "render_guidance", "render_request"]
