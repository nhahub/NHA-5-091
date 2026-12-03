"""Run failures become short messages, never raw tracebacks."""

from __future__ import annotations

from amlab.client.errors import describe_run_error

QUOTA = (
    'amlab.llm.base.LLMUnavailable: openai-compatible quota exhausted: HTTP 402: '
    '{"error":{"type":"insufficient_quota","message":"only 0.005747 EGP of spendable '
    'credit remains"}}'
)


def test_quota_is_explained_as_provider_credit():
    info = describe_run_error(QUOTA)
    assert info["kind"] == "provider_credit"
    assert "out of credit" in info["title"].lower()
    assert "top up" in info["message"].lower()
    assert "insufficient_quota" in info["detail"]


def test_other_provider_failures_are_classified():
    assert describe_run_error("HTTP 429: too many requests")["kind"] == "provider_rate_limit"
    assert describe_run_error("HTTP 401: unauthorized")["kind"] == "provider_auth"
    assert describe_run_error("connection refused")["kind"] == "provider_unreachable"
    assert describe_run_error("something odd")["kind"] == "run_error"


def test_detail_is_bounded():
    info = describe_run_error("x" * 5000)
    assert len(info["detail"]) == 2000
