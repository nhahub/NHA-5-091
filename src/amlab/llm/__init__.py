"""Provider-agnostic LLM access. Agents use `build_client` and the `LLMClient` interface."""

from __future__ import annotations

import os

from amlab.llm.base import (
    ChatMessage,
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMRefusal,
    LLMResponse,
    LLMUnavailable,
)
from amlab.llm.config import LLMConfig, assert_pinned, load_llm_config
from amlab.llm.registry import available_providers, create_client, register_provider
from amlab.llm.wrappers import (
    CachingClient,
    MeteredClient,
    TokenBudgetExceeded,
    TokenMeter,
    maybe_trace,
)


def build_client(config: LLMConfig, *, role: str, allow_cache: bool = False) -> LLMClient:
    """Create a provider client, adding tracing and (dev only) caching around it."""
    client = create_client(config)
    cache_dir = os.environ.get("AMLAB_LLM_CACHE_DIR")
    if allow_cache and cache_dir:
        client = CachingClient(client, cache_dir, config.fingerprint())
    return maybe_trace(client, run_name=f"amlab.{role}")


__all__ = [
    "CachingClient",
    "ChatMessage",
    "LLMClient",
    "LLMConfig",
    "LLMConfigError",
    "LLMError",
    "LLMRefusal",
    "LLMResponse",
    "LLMUnavailable",
    "MeteredClient",
    "TokenBudgetExceeded",
    "TokenMeter",
    "assert_pinned",
    "available_providers",
    "build_client",
    "create_client",
    "load_llm_config",
    "maybe_trace",
    "register_provider",
]
