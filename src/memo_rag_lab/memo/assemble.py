"""MeMo training-set assembly: data/memo/train.jsonl, probe.jsonl and stats.json.

The training set holds every surviving pair, as the official pipeline does: steps 1-2 pairs that
passed or were fixed in step 3, step-4 entity pairs and step-5 cross-document pairs. Then:
- exact duplicate questions are dropped (normalised text);
- questions too close to an eval or dev question (bge-m3 cosine at or above
  ``near_duplicate_cosine``) are dropped and reported, so the memory model is never trained on
  an eval question's wording (the facts themselves stay: MeMo must learn the corpus);
- a probe set of ``probe_size`` training pairs is sampled and their questions paraphrased by
  Haiku. The original pairs stay in training; the paraphrased questions are never trained on.
Format: {"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "meta": {...}}, with no
system prompt, as in the official SFT script.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter

import numpy as np

from memo_rag_lab.config import Config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.memo.datagen import (
    ParaphraseBatch,
    Unit,
    entity_pairs,
    gen_dir,
    load_records,
    verified_pairs,
)


def collect(cfg: Config, docs: list[Doc]) -> list[dict]:
    pairs = []
    for d in docs:
        verified, _ = verified_pairs(cfg, d)
        for ps in verified.values():
            pairs += [{**p, "doc_id": d.doc_id} for p in ps]
        pairs += [{**p, "doc_id": d.doc_id} for p in entity_pairs(cfg, d)]
    for rec in load_records(gen_dir(cfg, "crossdoc") / "step5.jsonl").values():
        if rec.get("ok"):
            pairs += [{**p, "doc_id": rec["doc_id"], "origin": "step5"} for p in rec["pairs"]]
    return pairs


def _norm(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def dedup_exact(pairs: list[dict]) -> tuple[list[dict], int]:
    seen, kept = set(), []
    for p in pairs:
        key = (p["doc_id"], _norm(p["question"]))
        if key not in seen:
            seen.add(key)
            kept.append(p)
    return kept, len(pairs) - len(kept)


def near_duplicates(
    train_vecs: np.ndarray, eval_vecs: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask of training rows too close to any eval/dev question, plus best match and score."""
    sims = train_vecs @ eval_vecs.T
    best = sims.argmax(axis=1)
    score = sims[np.arange(len(sims)), best]
    return score >= threshold, best, score


def probe_units(pairs: list[dict], batch: int = 20) -> list[Unit]:
    units = []
    for i in range(0, len(pairs), batch):
        part = pairs[i : i + batch]
        user = "\n".join(f"{n}. {p['question']}" for n, p in enumerate(part, start=1))
        units.append(
            Unit(
                "probe",
                f"probe-{i // batch:03d}",
                "probe",
                "qa_probe",
                P.PROBE_PARAPHRASE,
                user,
                ParaphraseBatch,
                {"qids": [p["qid"] for p in part]},
            )
        )
    return units


def parse_probe(u: Unit, out: ParaphraseBatch) -> dict:
    qids = u.payload["qids"]
    return {
        "paraphrases": {
            qids[p.number - 1]: p.question for p in out.paraphrases if 1 <= p.number <= len(qids)
        }
    }


def sample_probe(pairs: list[dict], k: int, seed: int) -> list[dict]:
    """Stratified by (document, origin) so every source and step is represented."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = {}
    for p in pairs:
        strata.setdefault((p["doc_id"], p.get("origin", "?")), []).append(p)
    for v in strata.values():
        rng.shuffle(v)
    out: list[dict] = []
    while len(out) < k and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(out) < k:
                out.append(strata[key].pop())
    return out


def chat_record(p: dict) -> dict:
    meta = {k: p[k] for k in ("qid", "doc_id", "origin") if k in p}
    if "source_doc_ids" in p:
        meta["source_doc_ids"] = p["source_doc_ids"]
    return {
        "messages": [
            {"role": "user", "content": p["question"]},
            {"role": "assistant", "content": p["answer"]},
        ],
        "meta": meta,
    }


def stats(pairs: list[dict]) -> dict:
    return {
        "by_origin": dict(Counter(p.get("origin", "?") for p in pairs)),
        "by_doc": dict(Counter(p["doc_id"] for p in pairs)),
    }


def write_jsonl(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
