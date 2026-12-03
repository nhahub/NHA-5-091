"""Built-in providers. Each one adapts a vendor API to `LLMClient`.

Adding a provider: write a class implementing `LLMClient.complete`, then register a factory
with `amlab.llm.registry.register_provider("name")`. Agents need no change.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from amlab.llm.base import (
    ChatMessage,
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMRefusal,
    LLMResponse,
    LLMUnavailable,
)
from amlab.llm.config import LLMConfig

# Statuses that describe the provider, not the request: the run is an infrastructure failure.
UNAVAILABLE_STATUS = {402, 408, 409, 429, 500, 502, 503, 504, 529}
QUOTA_MARKERS = ("insufficient_quota", "no spendable credit", "credit balance", "quota")


def _is_quota(status: int, body: str) -> bool:
    return status == 402 or any(m in body.lower() for m in QUOTA_MARKERS)


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    try:
        wait = float(resp.headers.get("retry-after", ""))
    except ValueError:
        wait = 2.0 ** (attempt + 1)
    return min(max(wait, 1.0), 60.0)


def _read_key(config: LLMConfig, default_env: str | None, *, required: bool) -> str | None:
    env_name = config.api_key_env or default_env
    key = os.environ.get(env_name) if env_name else None
    if required and not key:
        raise LLMConfigError(
            f"provider '{config.provider}' needs an API key in the environment variable "
            f"{env_name!r} (put it in .env; see .env.example)"
        )
    return key


# --------------------------------------------------------------------------- Anthropic


class AnthropicClient(LLMClient):
    """Claude through the official `anthropic` SDK (install the `anthropic` extra)."""

    provider = "anthropic"

    def __init__(self, config: LLMConfig, sdk_client: Any | None = None) -> None:
        self.config = config
        self.model = config.model
        if sdk_client is not None:
            self._client = sdk_client
            self._sdk = None
            return
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise LLMConfigError(
                "the anthropic provider needs the SDK: pip install -e '.[anthropic]'"
            ) from exc
        self._sdk = anthropic
        # An auth token (ANTHROPIC_AUTH_TOKEN) is the SDK's other credential; without either,
        # fail here with the variable to set instead of a TypeError at the first request.
        key = _read_key(config, "ANTHROPIC_API_KEY",
                        required=not os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        kwargs: dict[str, Any] = {"timeout": config.timeout_s, "max_retries": config.max_retries}
        if key:
            kwargs["api_key"] = key
        if config.base_url:
            kwargs["base_url"] = config.base_url
        self._client = anthropic.Anthropic(**kwargs)

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.config.max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.effort:
            request["output_config"] = {"effort": self.config.effort}
        request.update(self.config.extra.get("request", {}))
        try:
            response = self._client.messages.create(**request)
        except Exception as exc:
            if self._sdk is not None and isinstance(exc, self._sdk.APIStatusError):
                message = f"anthropic API error {exc.status_code}: {exc.message}"
                if exc.status_code in UNAVAILABLE_STATUS:
                    raise LLMUnavailable(message, quota=_is_quota(exc.status_code,
                                                                  str(exc.message))) from exc
                raise LLMError(message) from exc
            if self._sdk is not None and isinstance(exc, self._sdk.APIConnectionError):
                raise LLMUnavailable(f"anthropic connection error: {exc}") from exc
            raise
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusal(f"model declined the request (category={category})")
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        usage = response.usage
        return LLMResponse(
            text=text,
            model=getattr(response, "model", self.model),
            provider=self.provider,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            stop_reason=response.stop_reason,
        )


# --------------------------------------------------------------------------- OpenAI-compatible


class OpenAICompatibleClient(LLMClient):
    """Any server exposing `/chat/completions` (OpenAI, Ollama, vLLM, LM Studio, ...)."""

    provider = "openai_compatible"
    RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        self.model = config.model
        self.base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        requires_key = bool(config.extra.get("requires_api_key", True))
        self._key = _read_key(config, "OPENAI_API_KEY", required=requires_key)
        self._http = httpx.Client(timeout=config.timeout_s, transport=transport)

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        token_field = self.config.extra.get("max_tokens_field", "max_tokens")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            token_field: max_tokens or self.config.max_tokens,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.effort:
            body["reasoning_effort"] = self.config.effort
        body.update(self.config.extra.get("body", {}))
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        url = f"{self.base_url}/chat/completions"
        last_error = "no attempt made"
        last_status: int | None = None
        for attempt in range(self.config.max_retries + 1):
            wait = min(2.0**attempt, 20.0)
            try:
                resp = self._http.post(url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                last_error, last_status = f"connection error: {exc.__class__.__name__}", None
            else:
                if resp.status_code == 200:
                    return self._parse(resp.json())
                last_status = resp.status_code
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if _is_quota(resp.status_code, resp.text):
                    raise LLMUnavailable(f"openai-compatible quota exhausted: {last_error}",
                                         quota=True)
                if resp.status_code not in self.RETRY_STATUS:
                    break
                if resp.status_code == 429:
                    wait = _retry_after(resp, attempt)
            if attempt < self.config.max_retries:
                time.sleep(wait)
        message = f"openai-compatible request failed: {last_error}"
        if last_status is None or last_status in UNAVAILABLE_STATUS:
            raise LLMUnavailable(message)
        raise LLMError(message)

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected response shape from openai-compatible server") from exc
        finish = choice.get("finish_reason")
        if finish == "content_filter":
            raise LLMRefusal("model output was filtered by the provider")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            provider=self.provider,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            stop_reason=finish,
        )


# --------------------------------------------------------------------------- scripted


Responder = Callable[[str, list[ChatMessage]], str]


class ScriptedClient(LLMClient):
    """Replays canned replies. Used by tests, offline demos and recorded replays.

    Each item is either a string or a callable ``(system, messages) -> str``.
    """

    provider = "scripted"

    def __init__(self, replies: Sequence[str | Responder], model: str = "scripted") -> None:
        self.model = model
        self._replies = list(replies)
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    @classmethod
    def from_config(cls, config: LLMConfig) -> ScriptedClient:
        path = config.extra.get("replies_file")
        if not path:
            raise LLMConfigError("scripted provider needs extra.replies_file")
        replies = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(replies, list) or not all(isinstance(r, str) for r in replies):
            raise LLMConfigError("replies_file must hold a JSON list of strings")
        return cls(replies, model=config.model)

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        self.calls.append((system, list(messages)))
        if not self._replies:
            raise LLMError("scripted client ran out of replies")
        item = self._replies.pop(0)
        text = item(system, messages) if callable(item) else item
        prompt_chars = len(system) + sum(len(m.content) for m in messages)
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.provider,
            input_tokens=prompt_chars // 4,
            output_tokens=len(text) // 4,
            stop_reason="end_turn",
        )
