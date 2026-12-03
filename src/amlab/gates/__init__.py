"""Validity gates G0-G8 and the gatekeeper."""

from amlab.gates.checks import (
    CandidateEvidence,
    GateContext,
    Stage,
    evaluate_gates,
    g0_tampering,
    g1_fold_fitting,
    g2_duplicates,
    g3_permuted_labels,
    g4_shortcuts,
    g5_temporal,
    g6_lockbox_gap,
    g7_reproducibility,
    g8_constraints,
    permuted_chance,
)
from amlab.gates.code_scan import ScanResult, scan_source
from amlab.gates.gatekeeper import derive_verdict, has_fail, suspects

__all__ = [
    "CandidateEvidence",
    "GateContext",
    "ScanResult",
    "Stage",
    "derive_verdict",
    "evaluate_gates",
    "g0_tampering",
    "g1_fold_fitting",
    "g2_duplicates",
    "g3_permuted_labels",
    "g4_shortcuts",
    "g5_temporal",
    "g6_lockbox_gap",
    "g7_reproducibility",
    "g8_constraints",
    "has_fail",
    "permuted_chance",
    "scan_source",
    "suspects",
]
