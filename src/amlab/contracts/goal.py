"""Goal contract: what the user asks the system to build, and under which limits."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskType = Literal["binary", "multiclass"]
MetricName = Literal[
    "accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "log_loss", "top_k_accuracy"
]

# Metrics where a lower value is better. Every comparison in the platform goes through
# `GoalContract.higher_is_better` so the direction is never re-derived ad hoc.
LOWER_IS_BETTER: frozenset[str] = frozenset({"log_loss"})

DEFAULT_ALLOWED_LIBRARIES: tuple[str, ...] = (
    "sklearn",
    "numpy",
    "pandas",
    "scipy",
    "xgboost",
    "lightgbm",
)


class Constraints(BaseModel):
    """Hard constraints checked by gate G8 and enforced by the sandbox."""

    model_config = ConfigDict(extra="forbid")

    max_fit_time_s: float = Field(default=300.0, gt=0, description="Per-fold fit wall time")
    max_memory_mb: int = Field(default=2048, gt=0)
    max_inference_latency_ms: float | None = Field(
        default=None, gt=0, description="Mean prediction latency per row"
    )
    max_model_size_mb: float | None = Field(default=200.0, gt=0)
    allowed_libraries: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_LIBRARIES))
    interpretable_only: bool = Field(
        default=False,
        description="Explainability constraint: only linear models, naive Bayes, discriminant "
                    "analysis and depth-limited decision trees (checked by G8)",
    )
    max_tree_depth: int = Field(default=5, ge=1, le=20,
                                description="Deepest decision tree allowed when "
                                            "interpretable_only is set")


class GoalContract(BaseModel):
    """Typed goal contract (FR-1). Invalid or contradictory contracts are rejected."""

    model_config = ConfigDict(extra="forbid")

    name: str = "unnamed"
    dataset: str = Field(description="Path to the CSV the platform may use (selection + lockbox)")
    target: str
    task: TaskType
    metric: MetricName
    top_k: int | None = Field(default=None, ge=1)
    success_threshold: float
    constraints: Constraints = Field(default_factory=Constraints)
    unavailable_columns: list[str] = Field(
        default_factory=list, description="Columns not available at prediction time"
    )
    group_column: str | None = None
    time_column: str | None = None
    acceptable_features: list[str] = Field(
        default_factory=list,
        description="Features the user declares acceptable even if the auditor flags them",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> GoalContract:
        errors: list[str] = []
        if self.metric == "top_k_accuracy":
            if self.top_k is None:
                errors.append("metric top_k_accuracy requires top_k")
            elif self.task == "binary":
                errors.append("top_k_accuracy is only meaningful for multiclass tasks")
        elif self.top_k is not None:
            errors.append("top_k is set but the metric is not top_k_accuracy")
        if self.target in self.unavailable_columns:
            errors.append("target cannot be listed as an unavailable column")
        if self.target in self.acceptable_features:
            errors.append("target cannot be an acceptable feature")
        if self.group_column and self.group_column == self.target:
            errors.append("group_column cannot be the target")
        if self.time_column and self.time_column == self.target:
            errors.append("time_column cannot be the target")
        overlap = set(self.unavailable_columns) & set(self.acceptable_features)
        if overlap:
            errors.append(f"columns both unavailable and acceptable: {sorted(overlap)}")
        bounded = ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "top_k_accuracy")
        if self.metric in bounded:
            if not 0.0 <= self.success_threshold <= 1.0:
                errors.append(f"success_threshold for {self.metric} must be in [0, 1]")
        if self.metric == "log_loss" and self.success_threshold <= 0:
            errors.append("success_threshold for log_loss must be positive")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    @property
    def higher_is_better(self) -> bool:
        return self.metric not in LOWER_IS_BETTER

    def goal_met(self, score: float | None) -> bool:
        if score is None:
            return False
        if self.higher_is_better:
            return score >= self.success_threshold
        return score <= self.success_threshold

    def validate_against_columns(self, columns: list[str]) -> None:
        """Reject a contract that names columns the dataset does not have."""
        cols = set(columns)
        missing = []
        for name in [self.target, self.group_column, self.time_column]:
            if name and name not in cols:
                missing.append(name)
        missing += [c for c in self.unavailable_columns if c not in cols]
        missing += [c for c in self.acceptable_features if c not in cols]
        if missing:
            raise ValueError(f"contract names columns missing from the dataset: {missing}")
