"""Provider registry: maps a config's `provider` name to a client factory."""

from __future__ import annotations

from collections.abc import Callable

from amlab.llm.base import LLMClient, LLMConfigError
from amlab.llm.config import LLMConfig
from amlab.llm.providers import AnthropicClient, OpenAICompatibleClient, ScriptedClient

Factory = Callable[[LLMConfig], LLMClient]

_PROVIDERS: dict[str, Factory] = {
    "anthropic": AnthropicClient,
    "openai_compatible": OpenAICompatibleClient,
    "openai": OpenAICompatibleClient,
    "scripted": ScriptedClient.from_config,
}


def register_provider(name: str, factory: Factory, *, replace: bool = False) -> None:
    if name in _PROVIDERS and not replace:
        raise LLMConfigError(f"provider '{name}' is already registered")
    _PROVIDERS[name] = factory


def available_providers() -> list[str]:
    return sorted(_PROVIDERS)


def create_client(config: LLMConfig) -> LLMClient:
    factory = _PROVIDERS.get(config.provider)
    if factory is None:
        raise LLMConfigError(
            f"unknown LLM provider '{config.provider}'; available: {available_providers()}"
        )
    return factory(config)
