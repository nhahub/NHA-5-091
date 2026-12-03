"""LLM configuration: YAML profile, optional environment overrides, and pinning.

Resolution order for a role (``experimenter`` or ``critic``):

1. ``default`` block of ``configs/llm.yaml``
2. the role block of the same file (if present)
3. environment variables ``AMLAB_LLM_<FIELD>`` then ``AMLAB_<ROLE>_LLM_<FIELD>``
   (only when ``use_env`` is true; evaluation runs pass a pinned config and disable this)

API keys are never stored in configuration: a config names the environment variable that
holds the key (``api_key_env``) and the provider reads it at call time.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from amlab.llm.base import LLMConfigError

ENV_FIELDS = {
    "PROVIDER": "provider",
    "MODEL": "model",
    "TEMPERATURE": "temperature",
    "MAX_TOKENS": "max_tokens",
    "EFFORT": "effort",
    "BASE_URL": "base_url",
    "TIMEOUT_S": "timeout_s",
    "MAX_RETRIES": "max_retries",
    "API_KEY_ENV": "api_key_env",
}


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    temperature: float | None = Field(
        default=None,
        description="Sent only when set. Some current models reject sampling parameters.",
    )
    max_tokens: int = Field(default=8000, gt=0)
    effort: str | None = Field(default=None, description="Reasoning effort, if the provider has it")
    base_url: str | None = None
    api_key_env: str | None = Field(
        default=None, description="Name of the environment variable that holds the API key"
    )
    timeout_s: float = Field(default=300.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict)
    pricing: dict[str, Any] | None = Field(
        default=None,
        description="Optional price list for the cost report: input_per_1m, output_per_1m "
                    "and currency. Reporting only; it never changes a request.",
    )

    def fingerprint(self) -> str:
        """Stable hash of everything that can change model behaviour (not the key)."""
        payload = self.model_dump(exclude={"timeout_s", "max_retries", "api_key_env",
                                           "pricing"})
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def public_dict(self) -> dict[str, Any]:
        """What may be written to the ledger: never a key value."""
        return self.model_dump()


def _coerce(field: str, value: str) -> Any:
    if field in ("temperature", "timeout_s"):
        return float(value)
    if field in ("max_tokens", "max_retries"):
        return int(value)
    return value


def _env_overrides(prefix: str, env: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for suffix, field in ENV_FIELDS.items():
        raw = env.get(f"{prefix}{suffix}")
        if raw is not None and raw != "":
            try:
                out[field] = _coerce(field, raw)
            except ValueError as exc:
                raise LLMConfigError(f"{prefix}{suffix} has an invalid value") from exc
    return out


def load_llm_config(
    role: str,
    path: str | Path = "configs/llm.yaml",
    *,
    overrides: Mapping[str, Any] | None = None,
    use_env: bool = True,
    env: Mapping[str, str] | None = None,
) -> LLMConfig:
    env = os.environ if env is None else env
    data: dict[str, Any] = {}
    p = Path(path)
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        data.update(raw.get("default", {}) or {})
        data.update(raw.get(role, {}) or {})
    if use_env:
        data.update(_env_overrides("AMLAB_LLM_", env))
        data.update(_env_overrides(f"AMLAB_{role.upper()}_LLM_", env))
    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})
    if "provider" not in data or "model" not in data:
        raise LLMConfigError(
            f"LLM config for role '{role}' needs a provider and a model "
            f"(set them in {path} or AMLAB_LLM_PROVIDER / AMLAB_LLM_MODEL)"
        )
    try:
        return LLMConfig(**data)
    except ValueError as exc:
        raise LLMConfigError(f"invalid LLM config for role '{role}': {exc}") from exc


def assert_pinned(config: LLMConfig, pinned: Mapping[str, Any]) -> None:
    """Fail when a resolved config differs from the pinned values of an evaluation run."""
    diffs = {
        k: (getattr(config, k, None), v)
        for k, v in pinned.items()
        if k in LLMConfig.model_fields and getattr(config, k, None) != v
    }
    if diffs:
        raise LLMConfigError(f"LLM config differs from the pinned evaluation config: {diffs}")
