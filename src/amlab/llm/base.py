"""Provider-neutral LLM interface. Agents depend only on this module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    raw: dict[str, object] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMError(RuntimeError):
    """Any provider failure the caller cannot fix by retrying the same request."""


class LLMRefusal(LLMError):
    """The provider declined the request (for example a safety stop)."""


class LLMConfigError(LLMError):
    """Missing key, unknown provider, or an invalid setting."""


class LLMUnavailable(LLMError):
    """The provider could not serve the request: quota, rate limit, outage or network.

    This says nothing about the agent, so a run that hits it is an infrastructure failure
    (retried on resume), never a result. `quota` marks a spent balance: waiting for the
    allowance to reset is the only fix, so a matrix stops starting new runs.
    """

    def __init__(self, message: str, *, quota: bool = False) -> None:
        super().__init__(message)
        self.quota = quota


class LLMClient(ABC):
    """One chat completion per call. Implementations must be stateless between calls."""

    provider: str
    model: str

    @abstractmethod
    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        """Return the assistant's text reply to `messages` under `system`."""
