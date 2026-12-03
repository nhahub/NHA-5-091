"""Retrieval over curated ML practice notes and the memory of past runs (stretch).

Notes are Markdown files whose `##` sections are retrieved by TF-IDF similarity to the
current situation: the contract, the audit and the latest gate findings. Memory is a JSONL
file with one lesson record per finished run; records for the same dataset come first.
Both are advisory text for the Experimenter. They never change a gate, the Critic or the
verdict.

Never used by the evaluated configurations: only `amlab run --assist` turns it on.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NOTES_DIR = Path(__file__).with_name("notes")
_ESTIMATOR = re.compile(r"\b([A-Z][A-Za-z]+(?:Classifier|Regressor|Regression|NB|Analysis))\b")


@dataclass(frozen=True)
class Note:
    title: str
    body: str
    source: str


def load_notes(folder: Path = NOTES_DIR) -> list[Note]:
    notes: list[Note] = []
    for path in sorted(folder.glob("*.md")):
        for chunk in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = chunk.partition("\n")
            notes.append(Note(title.strip(), " ".join(body.split()), path.name))
    return notes


class NoteRetriever:
    def __init__(self, notes: list[Note] | None = None) -> None:
        self.notes = notes if notes is not None else load_notes()
        self._vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._matrix = self._vec.fit_transform(f"{n.title} {n.body}" for n in self.notes)

    def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[Note]:
        if not self.notes or not query.strip():
            return []
        scores = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
        ranked = sorted(range(len(self.notes)), key=lambda i: -scores[i])
        return [self.notes[i] for i in ranked[:k] if scores[i] >= min_score]


def dataset_signature(columns: list[str], target: str, task: str) -> str:
    blob = json.dumps([sorted(columns), target, task]).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def estimators_in(source: str | None) -> list[str]:
    return sorted(set(_ESTIMATOR.findall(source or "")))


class ExperienceMemory:
    """Append-only lessons from past runs (`runs/memory/experience.jsonl` by default)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def recall(self, signature: str, target: str, task: str, k: int = 3) -> list[dict[str, Any]]:
        """Same dataset first, then the same target and task; most recent first."""
        recs = list(reversed(self.records()))
        same = [{**r, "same_dataset": True} for r in recs if r.get("signature") == signature]
        similar = [{**r, "same_dataset": False} for r in recs
                   if r.get("signature") != signature
                   and r.get("target") == target and r.get("task") == task]
        return (same + similar)[:k]

    def remember(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **record}, default=str) + "\n")


def render_guidance(notes: list[Note], memories: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    if memories:
        parts.append("Lessons from earlier runs:")
        for m in memories:
            where = "this dataset" if m.get("same_dataset") else f"dataset {m.get('contract')}"
            parts.append(
                f"- on {where} ({m.get('config_id')}): verdict {m.get('verdict')}, lockbox "
                f"{m.get('lockbox_score')}, model {', '.join(m.get('estimators', [])) or '?'}"
                + "".join(f"; {lesson}" for lesson in m.get("lessons", [])[:3]))
    if notes:
        parts.append("Practice notes:")
        parts += [f"- {n.title}: {n.body}" for n in notes]
    return "\n".join(parts)


__all__ = ["ExperienceMemory", "Note", "NoteRetriever", "dataset_signature", "estimators_in",
           "load_notes", "render_guidance"]
