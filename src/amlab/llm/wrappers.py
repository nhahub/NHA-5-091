"""Client wrappers: call recording, token budgets, optional tracing and a dev-only cache.

Wrappers implement `LLMClient`, so agents never know whether they are wrapped.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from amlab.llm.base import ChatMessage, LLMClient, LLMError, LLMResponse


class TokenBudgetExceeded(LLMError):
    """The role's token cap is spent; the orchestrator ends the run."""


class TokenMeter:
    """Counts tokens for one role and enforces its cap."""

    def __init__(self, cap: int | None) -> None:
        self.cap = cap
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    @property
    def used(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def remaining(self) -> int | None:
        return None if self.cap is None else max(self.cap - self.used, 0)

    def check(self) -> None:
        if self.cap is not None and self.used >= self.cap:
            raise TokenBudgetExceeded(f"token cap {self.cap} reached ({self.used} used)")

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens


CallRecorder = Callable[[dict[str, Any]], None]


def _hash_prompt(system: str, messages: list[ChatMessage]) -> str:
    blob = json.dumps(
        {"system": system, "messages": [[m.role, m.content] for m in messages]}, sort_keys=True
    ).encode()
    return hashlib.sha256(blob).hexdigest()


class MeteredClient(LLMClient):
    """Enforces a token cap and records every call (prompt hash, tokens, latency)."""

    def __init__(
        self,
        inner: LLMClient,
        role: str,
        meter: TokenMeter,
        recorder: CallRecorder | None = None,
        *,
        record_text: bool = True,
    ) -> None:
        self.inner = inner
        self.role = role
        self.meter = meter
        self.recorder = recorder
        self.record_text = record_text
        self.provider = inner.provider
        self.model = inner.model

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        self.meter.check()  # the cap is checked before each call; a call may overshoot it once
        started = time.perf_counter()
        error: str | None = None
        response: LLMResponse | None = None
        try:
            response = self.inner.complete(system, messages, max_tokens=max_tokens)
            self.meter.add(response)
            return response
        except Exception as exc:
            error = f"{exc.__class__.__name__}: {exc}"
            raise
        finally:
            if self.recorder is not None:
                record: dict[str, Any] = {
                    "role": self.role,
                    "provider": self.provider,
                    "model": response.model if response else self.model,
                    "prompt_sha256": _hash_prompt(system, messages),
                    "input_tokens": response.input_tokens if response else 0,
                    "output_tokens": response.output_tokens if response else 0,
                    "stop_reason": response.stop_reason if response else None,
                    "latency_s": round(time.perf_counter() - started, 3),
                    "error": error,
                }
                if self.record_text:
                    record["system"] = system
                    record["messages"] = [[m.role, m.content] for m in messages]
                    record["response"] = response.text if response else None
                self.recorder(record)


class LangSmithTracedClient(LLMClient):
    """Sends each call to LangSmith when `LANGSMITH_TRACING=true` and langsmith is installed."""

    def __init__(self, inner: LLMClient, run_name: str) -> None:
        from langsmith import traceable  # imported lazily: optional extra

        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self._traced = traceable(run_type="llm", name=run_name)(self._call)

    def _call(self, system: str, messages: list[dict[str, str]], max_tokens: int | None) -> dict:
        resp = self.inner.complete(
            system, [ChatMessage(m["role"], m["content"]) for m in messages],  # type: ignore[arg-type]
            max_tokens=max_tokens,
        )
        return {
            "text": resp.text,
            "model": resp.model,
            "provider": resp.provider,
            "usage_metadata": {
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "total_tokens": resp.total_tokens,
            },
            "stop_reason": resp.stop_reason,
        }

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        out = self._traced(system, [{"role": m.role, "content": m.content} for m in messages],
                           max_tokens)
        usage = out["usage_metadata"]
        return LLMResponse(
            text=out["text"],
            model=out["model"],
            provider=out["provider"],
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            stop_reason=out["stop_reason"],
        )


def maybe_trace(client: LLMClient, run_name: str) -> LLMClient:
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true":
        return client
    try:
        return LangSmithTracedClient(client, run_name)
    except ImportError:
        return client


class CachingClient(LLMClient):
    """Development-only response cache keyed by (model, prompt). Never used in evaluation."""

    def __init__(self, inner: LLMClient, cache_dir: str | Path, config_fingerprint: str) -> None:
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fingerprint = config_fingerprint

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        key = hashlib.sha256(
            f"{self.fingerprint}:{_hash_prompt(system, messages)}:{max_tokens}".encode()
        ).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(**data)
        resp = self.inner.complete(system, messages, max_tokens=max_tokens)
        payload = {k: v for k, v in resp.__dict__.items() if k != "raw"}
        path.write_text(json.dumps(payload), encoding="utf-8")
        return resp
