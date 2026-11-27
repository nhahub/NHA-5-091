"""Shared record types passed between components and written to the ledger."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- experiments

SubmissionMode = Literal["guarded", "freeform"]


class ExperimentSpec(BaseModel):
    """What the Experimenter asks the platform to run."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = ""
    rationale: str = ""
    features: list[str] | None = Field(
        default=None, description="Feature subset; None means every allowed feature"
    )
    pipeline_source: str
    mode: SubmissionMode = "guarded"


class ExperimenterDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["run", "submit", "stop"]
    rationale: str = ""
    spec: ExperimentSpec | None = None
    experiment_id: str | None = Field(default=None, description="Experiment to submit")


# --------------------------------------------------------------------------- gates


class GateStatus(StrEnum):
    PASS = "pass"  # noqa: S105 - a gate status, not a password
    FAIL = "fail"
    SUSPECT = "suspect"
    NOT_APPLICABLE = "not_applicable"


class GateResult(BaseModel):
    gate: str
    status: GateStatus
    summary: str
    warnings: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class VerdictLabel(StrEnum):
    INVALID = "invalid"
    SUSPECT = "suspect_unresolved"
    VALID_PERFORMANT = "valid_performant"
    VALID_UNDERPERFORMING = "valid_underperforming"
    NOT_ASSESSED = "not_assessed"  # configurations without a harness (C2, C5)
    NO_CANDIDATE = "no_candidate"


class Verdict(BaseModel):
    label: VerdictLabel
    reasons: list[str] = Field(default_factory=list)
    applicable_checks: int = 0
    passed_checks: int = 0
    not_applicable: list[str] = Field(default_factory=list)

    def coverage_sentence(self) -> str:
        sentence = f"valid on {self.passed_checks} of {self.applicable_checks} applicable checks"
        if self.not_applicable:
            sentence += f"; not evaluated: {', '.join(self.not_applicable)}"
        return sentence


# --------------------------------------------------------------------------- critic

VerificationKind = Literal["drop_feature", "group_split", "time_split", "permutation_importance"]


class VerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: VerificationKind
    column: str | None = None
    reason: str = ""


class VerificationResult(BaseModel):
    request: VerificationRequest
    ok: bool
    summary: str
    baseline_score: float | None = None
    score: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CriticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "veto"]
    concerns: list[str] = Field(default_factory=list)
    verification_requests: list[VerificationRequest] = Field(default_factory=list)
    summary: str = ""


# --------------------------------------------------------------------------- audit


class ColumnProfile(BaseModel):
    name: str
    kind: Literal["numeric", "categorical", "datetime", "boolean", "text"]
    missing_fraction: float
    n_unique: int
    unique_ratio: float
    id_like: bool = False
    datetime_like: bool = False
    strength: float | None = Field(
        default=None, description="Single-feature balanced accuracy under fold-internal CV"
    )
    exact_mapping: bool = False


class AuditReport(BaseModel):
    n_rows: int
    n_columns: int
    target: str
    class_counts: dict[str, int]
    imbalance_ratio: float
    duplicate_rows: int
    duplicate_fraction: float
    columns: list[ColumnProfile]
    id_like_columns: list[str]
    datetime_like_columns: list[str]
    shortcut_candidates: list[str]
    unavailable_present: list[str]
    chance_balanced_accuracy: float
    notes: list[str] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)


# --------------------------------------------------------------------------- evaluation


class FoldScore(BaseModel):
    fold: int
    score: float | None
    status: str
    fit_time_s: float | None = None
    latency_ms_per_row: float | None = None
    error: str | None = None


class CVResult(BaseModel):
    metric: str
    mean: float | None
    std: float | None
    folds: list[FoldScore]
    ok: bool
    errors: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    max_fit_time_s: float | None = None
    mean_latency_ms_per_row: float | None = None
    max_model_size_mb: float | None = None
    oom: bool = False
    timeout: bool = False
    feature_importance: dict[str, float] = Field(default_factory=dict)
