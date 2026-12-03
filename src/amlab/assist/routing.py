"""Cost-aware routing for the Experimenter between a cheap and a strong model (stretch).

The cheap model handles routine turns. The strong model takes the turns where a mistake
is expensive: the first plan, the turn after a setback (an error, a gate Fail or Suspect,
or a Critic veto), and the last turns before the budget runs out, when the agent picks
what to submit. The Critic always uses its own (strong) configuration.

Never used by the evaluated configurations: only `amlab run --route` turns it on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from amlab.llm.base import ChatMessage, LLMClient, LLMResponse

Tier = Literal["cheap", "strong"]


class RoutedClient(LLMClient):
    """Delegates each call to the tier chosen last with `use()`."""

    def __init__(self, cheap: LLMClient, strong: LLMClient) -> None:
        self.clients: dict[Tier, LLMClient] = {"cheap": cheap, "strong": strong}
        self.calls: dict[Tier, int] = {"cheap": 0, "strong": 0}
        self.use("strong")

    def use(self, tier: Tier) -> None:
        self.tier: Tier = tier
        self.provider = self.clients[tier].provider
        self.model = self.clients[tier].model

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None
    ) -> LLMResponse:
        self.calls[self.tier] += 1
        return self.clients[self.tier].complete(system, messages, max_tokens=max_tokens)


@dataclass
class RoutingPolicy:
    """Picks the tier for the next Experimenter turn from the run's state."""

    final_turns: int = 2

    def choose(self, *, n_experiments: int, experiments_left: int,
               last_status: str | None, last_flagged: bool) -> tuple[Tier, str]:
        if n_experiments == 0:
            return "strong", "first plan"
        if last_status in ("error", "rejected") or last_flagged:
            return "strong", "setback on the last experiment"
        if experiments_left <= self.final_turns:
            return "strong", "choosing what to submit"
        return "cheap", "routine iteration"
