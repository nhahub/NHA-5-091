"""Process-wide settings: .env loading, config files, and provenance (code and commit hash)."""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent


def load_env(path: str | Path | None = None) -> None:
    """Load `.env` into the process environment without overriding variables already set."""
    load_dotenv(dotenv_path=path or REPO_ROOT / ".env", override=False)


def read_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Thresholds:
    values: dict[str, Any]
    sha256: str
    path: str

    def get(self, section: str, key: str) -> Any:
        try:
            return self.values[section][key]
        except KeyError as exc:
            raise KeyError(f"gate threshold {section}.{key} is missing from {self.path}") from exc


def load_thresholds(path: str | Path | None = None) -> Thresholds:
    p = Path(path) if path else REPO_ROOT / "configs" / "gate-thresholds.yaml"
    return Thresholds(values=read_yaml(p), sha256=file_sha256(p), path=str(p))


@dataclass(frozen=True)
class Budgets:
    max_experiments: int = 8
    wall_time_s: float = 1200.0
    experimenter_tokens: int | None = 400_000
    critic_tokens: int | None = 150_000
    critic_max_verification_requests: int = 2
    n_folds: int = 5
    lockbox_fraction: float = 0.2
    max_parallel_folds: int = 2
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> Budgets:
        p = Path(path) if path else REPO_ROOT / "configs" / "budgets.yaml"
        data = read_yaml(p) if p.exists() else {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {k: data.pop(k) for k in list(data) if k in cls.__dataclass_fields__}
        return cls(**known, extra=data)


def sandbox_backend_name() -> str:
    return os.environ.get("AMLAB_SANDBOX_BACKEND", "docker").strip().lower() or "docker"


def runs_dir() -> Path:
    return Path(os.environ.get("AMLAB_RUNS_DIR", "runs"))


@lru_cache(maxsize=1)
def code_hash() -> str:
    """Hash of every Python file and prompt in the package: identifies the evaluated code."""
    h = hashlib.sha256()
    for path in sorted(PACKAGE_ROOT.rglob("*")):
        if path.suffix in {".py", ".md", ".yaml"} and "__pycache__" not in path.parts:
            h.update(path.relative_to(PACKAGE_ROOT).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def git_commit() -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}
