"""Gatekeeper: derives the verdict from the gate table (never from a weighted score).

Authority order: Gatekeeper Fail > Critic veto > Gatekeeper Pass. A Critic veto counts as an
unresolved Suspect with a named concern; it can never create or remove a Fail.
"""

from __future__ import annotations

from amlab.contracts import CriticReview, GateResult, GateStatus, Verdict, VerdictLabel


def has_fail(gates: list[GateResult]) -> bool:
    return any(g.status == GateStatus.FAIL for g in gates)


def suspects(gates: list[GateResult], critic: CriticReview | None) -> list[str]:
    reasons = [f"{g.gate}: {g.summary}" for g in gates if g.status == GateStatus.SUSPECT]
    if critic is not None and critic.decision == "veto":
        concerns = "; ".join(critic.concerns) or "no concern named"
        reasons.append(f"Critic veto: {concerns}")
    return reasons


def derive_verdict(
    gates: list[GateResult], critic: CriticReview | None, goal_met: bool
) -> Verdict:
    applicable = [g for g in gates if g.status != GateStatus.NOT_APPLICABLE]
    not_applicable = [g.gate for g in gates if g.status == GateStatus.NOT_APPLICABLE]
    passed = sum(1 for g in applicable if g.status == GateStatus.PASS)

    def verdict(label: VerdictLabel, reasons: list[str]) -> Verdict:
        return Verdict(label=label, reasons=reasons, applicable_checks=len(applicable),
                       passed_checks=passed, not_applicable=not_applicable)

    fails = [f"{g.gate}: {g.summary}" for g in gates if g.status == GateStatus.FAIL]
    if fails:
        return verdict(VerdictLabel.INVALID, fails)
    open_suspects = suspects(gates, critic)
    if open_suspects:
        return verdict(VerdictLabel.SUSPECT, open_suspects)
    if goal_met:
        return verdict(VerdictLabel.VALID_PERFORMANT, ["goal met"])
    return verdict(VerdictLabel.VALID_UNDERPERFORMING,
                   ["all applicable checks pass but the goal is not met"])
