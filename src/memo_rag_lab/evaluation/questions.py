"""Loading the signed-off question files."""

from __future__ import annotations

import json
from pathlib import Path

from memo_rag_lab.corpus import sha256_file
from memo_rag_lab.schemas import Question


def load_questions(paths: list[Path], categories: list[str] | None = None) -> list[Question]:
    """Questions from the given files in file order, optionally only some categories."""
    out: list[Question] = []
    seen: set[str] = set()
    for p in paths:
        for raw in json.loads(Path(p).read_text(encoding="utf-8")):
            q = Question.model_validate(raw)
            if q.id in seen:
                raise ValueError(f"duplicate question id {q.id} in {p}")
            seen.add(q.id)
            if categories is None or q.category in categories:
                out.append(q)
    return out


def file_digests(paths: list[Path]) -> dict[str, str]:
    return {Path(p).as_posix(): sha256_file(Path(p)) for p in paths}
