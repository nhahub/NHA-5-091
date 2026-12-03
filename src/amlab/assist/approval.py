"""Human approval before a model is accepted (stretch).

Accepting a model is the run's one irreversible step: it ends the search and hands the
model to the user. With an approver set, a person sees the evidence first and may refuse.
A person can only refuse: approval never turns a gate Fail or an open Suspect into an
acceptance, so the validity rules stay the same. Without an answer before the timeout the
request counts as refused.

Never used by the evaluated configurations: only `amlab run --approve` turns it on.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    note: str = ""
    reviewer: str = "human"


class Approver(Protocol):
    def request(self, request: dict[str, Any]) -> ApprovalDecision: ...


def render_request(request: dict[str, Any]) -> str:
    lines = [f"Approve accepting {request['experiment_id']}?",
             f"  metric {request.get('metric')}: {request.get('score')}",
             f"  features ({len(request.get('features', []))}): "
             + ", ".join(request.get("features", [])[:12])]
    for gate in request.get("gates", []):
        lines.append(f"  {gate['gate']}: {gate['status']} - {gate.get('summary', '')}")
    if request.get("critic"):
        lines.append(f"  Critic: {request['critic']}")
    return "\n".join(lines)


class ConsoleApprover:
    """Asks on the terminal running `amlab run`."""

    def __init__(self, ask: Any = input, show: Any = print) -> None:
        self.ask = ask
        self.show = show

    def request(self, request: dict[str, Any]) -> ApprovalDecision:
        self.show(render_request(request))
        answer = str(self.ask("approve? [y/N] ")).strip().lower()
        if answer in ("y", "yes"):
            return ApprovalDecision(True, reviewer="console")
        note = str(self.ask("reason (optional): ")).strip()
        return ApprovalDecision(False, note, reviewer="console")


class FileApprover:
    """Writes a request file and waits for a response file (used by the dashboard).

    Request:  <run_dir>/approval/<experiment_id>.request.json
    Response: <run_dir>/approval/<experiment_id>.response.json  {"approved": bool, "note": str}
    """

    def __init__(self, folder: Path, timeout_s: float = 900.0, poll_s: float = 2.0) -> None:
        self.folder = folder
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    def request(self, request: dict[str, Any]) -> ApprovalDecision:
        self.folder.mkdir(parents=True, exist_ok=True)
        exp = request["experiment_id"]
        response = self.folder / f"{exp}.response.json"
        response.unlink(missing_ok=True)
        (self.folder / f"{exp}.request.json").write_text(
            json.dumps({**request, "requested_at": time.time(),
                        "timeout_s": self.timeout_s}, default=str, indent=2),
            encoding="utf-8")
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if response.exists():
                try:
                    data = json.loads(response.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    time.sleep(self.poll_s)  # half-written; read again
                    continue
                return ApprovalDecision(bool(data.get("approved")), str(data.get("note", "")),
                                        reviewer=str(data.get("reviewer", "dashboard")))
            time.sleep(self.poll_s)
        return ApprovalDecision(False, f"no answer within {int(self.timeout_s)}s",
                                reviewer="timeout")
