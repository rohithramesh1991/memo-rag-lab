"""MeMo update experiment: training data for one newly added filing.

The new filing goes through the same five steps as the base corpus (steps 1-4 on its chunks;
step 5 with its pairs as anchors and every base document's pairs as candidates, the same company's
10-K included). Its pairs pass the same exact-duplicate and eval/dev near-duplicate filters, a
held-out probe is paraphrased from them, and the update trains the existing adapter further on the
new pairs mixed with a replayed sample of the original training pairs (CLAUDE.md, System B,
update.py). Everything is written under ``data/memo/update/<doc_id>/``, never into the base
``train.jsonl`` or ``probe.jsonl``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

from memo_rag_lab.config import Config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.memo.datagen import entity_pairs, gen_dir, load_records, verified_pairs


@dataclass(frozen=True)
class UpdatePaths:
    root: Path  # data/memo/update/<doc_id>/
    crossdoc: Path  # step 5 records for the new filing's anchors
    train: Path  # new pairs + replay, chat format
    new_pairs: Path  # the new pairs alone (chat format), for inspection and probes
    probe: Path
    probe_paraphrases: Path
    stats: Path


def update_paths(cfg: Config, doc_id: str) -> UpdatePaths:
    root = cfg.paths.resolve("memo_data") / "update" / doc_id
    return UpdatePaths(
        root=root,
        crossdoc=gen_dir(cfg, f"crossdoc-update-{doc_id}") / "step5.jsonl",
        train=root / "train.jsonl",
        new_pairs=root / "new_pairs.jsonl",
        probe=root / "probe.jsonl",
        probe_paraphrases=root / "probe_paraphrases.jsonl",
        stats=root / "stats.json",
    )


def new_pairs(cfg: Config, doc: Doc, crossdoc_path: Path) -> list[dict]:
    """The new filing's verified (step 3) and entity (step 4) pairs, plus its step 5 pairs."""
    pairs: list[dict] = []
    verified, _ = verified_pairs(cfg, doc)
    for ps in verified.values():
        pairs += [{**p, "doc_id": doc.doc_id} for p in ps]
    pairs += [{**p, "doc_id": doc.doc_id} for p in entity_pairs(cfg, doc)]
    for rec in load_records(crossdoc_path).values():
        if rec.get("ok"):
            pairs += [{**p, "doc_id": rec["doc_id"], "origin": "step5"} for p in rec["pairs"]]
    return pairs


def replay_count(n_new: int, ratio: float, n_old: int) -> int:
    return min(n_old, math.ceil(n_new * ratio))


def replay_sample(rows: list[dict], k: int, seed: int) -> list[dict]:
    """A uniform sample of the original training rows, marked as replay in their meta."""
    picked = random.Random(seed).sample(rows, min(k, len(rows)))
    return [{**r, "meta": {**r.get("meta", {}), "replay": True}} for r in picked]


def training_steps(n_rows: int, effective_batch: int, epochs: int) -> int:
    return math.ceil(n_rows / effective_batch) * epochs
