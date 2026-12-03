"""Short, user-facing explanations for failed runs. Never show a raw traceback."""

from __future__ import annotations

from typing import Any

MAX_DETAIL = 2000


def _detail(error: str | BaseException) -> str:
    text = str(error).strip()
    return text[-MAX_DETAIL:]


def describe_run_error(error: str | BaseException) -> dict[str, Any]:
    """Classify a provider or run failure into a title, a next step, and raw detail."""
    text = _detail(error)
    low = text.lower()
    if any(s in low for s in ("insufficient_quota", "quota exhausted", "spendable credit",
                              "http 402", "status 402")):
        return {
            "kind": "provider_credit",
            "title": "The AI provider account is out of credit",
            "message": "Top up the provider account or switch to another API key, then try "
                       "again. Your experiment budget was not used up.",
            "detail": text,
        }
    if any(s in low for s in ("api key", "unauthorized", "authentication", "http 401",
                              "http 403", "status 401", "status 403")):
        return {
            "kind": "provider_auth",
            "title": "The AI provider rejected the API key",
            "message": "Check the key in .env, then run `amlab llm-check` before starting again.",
            "detail": text,
        }
    if any(s in low for s in ("rate limit", "too many requests", "http 429", "status 429")):
        return {
            "kind": "provider_rate_limit",
            "title": "The AI provider is rate limiting requests",
            "message": "Wait a minute and try again, or switch to another model or provider.",
            "detail": text,
        }
    if any(s in low for s in ("connection error", "connection refused", "timed out",
                              "timeout", "network error", "name resolution")):
        return {
            "kind": "provider_unreachable",
            "title": "The AI provider could not be reached",
            "message": "Check the network or the provider's status page, then try again.",
            "detail": text,
        }
    return {
        "kind": "run_error",
        "title": "The run stopped unexpectedly",
        "message": "Open the technical details or try again. The ledger keeps the full record.",
        "detail": text,
    }


__all__ = ["describe_run_error"]
