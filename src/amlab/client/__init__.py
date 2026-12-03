"""Client experience (stretch, outside the evaluated system): data health, goal drafting,
results analysis, scoring and the model download. The matrix runner never imports it."""

from amlab.client.analysis import (
    CHECK_NAMES,
    build_report,
    live_status,
    model_family,
    predict_proba,
    score_rows,
)
from amlab.client.draft import (
    CUSTOM_PRESET,
    PRESETS,
    complete_draft,
    effort_budgets,
    effort_options,
    estimate,
    max_experiments_ceiling,
    preset_options,
    refine_with_llm,
    rule_draft,
)
from amlab.client.errors import describe_run_error
from amlab.client.package import build_package
from amlab.client.profile import profile_dataset, target_report
from amlab.client.report_html import render_report_html

__all__ = [
    "CHECK_NAMES",
    "CUSTOM_PRESET",
    "PRESETS",
    "build_package",
    "build_report",
    "complete_draft",
    "describe_run_error",
    "effort_budgets",
    "effort_options",
    "estimate",
    "live_status",
    "max_experiments_ceiling",
    "model_family",
    "predict_proba",
    "preset_options",
    "profile_dataset",
    "refine_with_llm",
    "render_report_html",
    "rule_draft",
    "score_rows",
    "target_report",
]
