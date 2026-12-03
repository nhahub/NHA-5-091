"""Guard configurations (project.md 1.9). The Critic is a switch: C3 is C4 with it off."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CriticSetting = Literal["none", "independent", "self"]


@dataclass(frozen=True)
class GuardConfig:
    config_id: str
    harness: bool  # enforced harness and binding auditor report
    critic: CriticSetting

    @property
    def mode(self) -> Literal["guarded", "freeform"]:
        return "guarded" if self.harness else "freeform"

    @property
    def has_critic(self) -> bool:
        return self.critic != "none"


GUARD_CONFIGS: dict[str, GuardConfig] = {
    "C2": GuardConfig("C2", harness=False, critic="none"),
    "C5": GuardConfig("C5", harness=False, critic="independent"),
    "C3": GuardConfig("C3", harness=True, critic="none"),
    "C4": GuardConfig("C4", harness=True, critic="independent"),
    "C6": GuardConfig("C6", harness=True, critic="self"),
}


def guard_config(config_id: str) -> GuardConfig:
    try:
        return GUARD_CONFIGS[config_id.upper()]
    except KeyError as exc:
        raise ValueError(
            f"unknown configuration {config_id!r}; LLM configurations are "
            f"{sorted(GUARD_CONFIGS)} (C0, C0g and C1 are baselines)"
        ) from exc
