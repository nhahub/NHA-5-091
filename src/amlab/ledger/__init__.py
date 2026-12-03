"""Append-only JSONL ledger with a hash chain, so edits and deletions are detectable."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

GENESIS = "0" * 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


class LedgerError(RuntimeError):
    pass


class Ledger:
    """One ledger file per run. Entries are only ever appended."""

    def __init__(self, path: str | Path, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        self._prev = GENESIS
        if self.path.exists():
            entries = read_ledger(self.path)
            verify_chain(entries)
            if entries:
                self._seq = entries[-1]["seq"] + 1
                self._prev = entries[-1]["hash"]

    def append(self, kind: str, payload: Any) -> dict[str, Any]:
        with self._lock:
            entry = {
                "seq": self._seq,
                "ts": datetime.now(UTC).isoformat(),
                "run_id": self.run_id,
                "kind": kind,
                "payload": json.loads(_canonical(payload)),
                "prev_hash": self._prev,
            }
            entry["hash"] = hashlib.sha256(_canonical(entry).encode()).hexdigest()
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(_canonical(entry) + "\n")
            self._seq += 1
            self._prev = entry["hash"]
            return entry


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    entries = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise LedgerError(f"{path}: line {n + 1} is not valid JSON") from exc
    return entries


def verify_chain(entries: list[dict[str, Any]]) -> None:
    """Raise `LedgerError` if any entry was edited, removed or reordered."""
    prev = GENESIS
    for i, entry in enumerate(entries):
        body = {k: v for k, v in entry.items() if k != "hash"}
        if entry.get("seq") != i:
            raise LedgerError(f"entry {i}: sequence number {entry.get('seq')} is out of order")
        if body.get("prev_hash") != prev:
            raise LedgerError(f"entry {i}: broken link to the previous entry")
        digest = hashlib.sha256(_canonical(body).encode()).hexdigest()
        if digest != entry.get("hash"):
            raise LedgerError(f"entry {i}: content does not match its hash")
        prev = entry["hash"]


REQUIRED_RUN_KINDS = ("run_started", "split_plan", "audit_report", "feature_policy", "verdict",
                      "run_finished")


def missing_kinds(entries: list[dict[str, Any]]) -> list[str]:
    """Required entry kinds absent from a finished LLM run's ledger (NFR-4)."""
    present = {e.get("kind") for e in entries}
    return [k for k in REQUIRED_RUN_KINDS if k not in present]


__all__ = ["REQUIRED_RUN_KINDS", "Ledger", "LedgerError", "missing_kinds", "read_ledger",
           "verify_chain"]
