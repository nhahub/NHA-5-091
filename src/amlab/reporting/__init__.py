"""Scorecards, KPIs and the templated report."""

from amlab.reporting.cost import cost_report, render_cost_report, write_cost_report
from amlab.reporting.kpis import bootstrap_over_instances, compute_kpis, paired_differences
from amlab.reporting.report import render_report
from amlab.reporting.scorecard import render_markdown, scorecard_dict, write_scorecard

__all__ = [
    "bootstrap_over_instances",
    "compute_kpis",
    "cost_report",
    "paired_differences",
    "render_cost_report",
    "render_markdown",
    "render_report",
    "scorecard_dict",
    "write_cost_report",
    "write_scorecard",
]
