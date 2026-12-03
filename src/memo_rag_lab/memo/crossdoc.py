"""MeMo step 5: cross-document synthesis (Sonnet), capped and without benchmark grouping.

The official pipeline compares every anchor pair with every pair of the other documents in the
same benchmark-question evidence group. Here, to avoid leaking the eval set and the quadratic
cost: each base document contributes ``crossdoc_anchors_per_doc`` sampled anchors (half entity
pairs, half verified fact pairs), and each anchor is shown the ``crossdoc_candidates`` most
similar pairs (bge-m3 cosine) from other companies' filings.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from memo_rag_lab.config import Config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.memo.datagen import CrossBatch, Unit, entity_pairs, sample, verified_pairs


def pair_pool(cfg: Config, docs: list[Doc]) -> list[dict]:
    """Every verified (step 3) and entity (step 4) pair of the given documents."""
    pool = []
    for d in docs:
        verified, _ = verified_pairs(cfg, d)
        for ps in verified.values():
            pool += [{**p, "doc_id": d.doc_id, "ticker": d.ticker} for p in ps]
        pool += [{**p, "doc_id": d.doc_id, "ticker": d.ticker} for p in entity_pairs(cfg, d)]
    return pool


def _format(doc_id: str, pairs: list[dict]) -> str:
    lines = [f"[Doc {doc_id}]"]
    lines += [f"  {i}. Q: {p['question']}\n     A: {p['answer']}" for i, p in enumerate(pairs, 1)]
    return "\n".join(lines)


def step5_units(
    cfg: Config,
    docs: list[Doc],
    vectors: np.ndarray,
    pool: list[dict],
    exclude: Literal["ticker", "doc_id"] = "ticker",
    anchors_per_doc: int | None = None,
    system: str = P.CROSSDOC,
) -> list[Unit]:
    """Anchors per document and their nearest pairs from other companies.

    ``docs`` are the anchor documents; candidates come from the whole ``pool``. With
    ``exclude="doc_id"`` candidates may come from the anchor's own company but not its own
    document: the update experiment pairs a 10-Q with the same company's 10-K.
    """
    m = cfg.memo_datagen
    n_anchors = anchors_per_doc or m.crossdoc_anchors_per_doc
    keys = np.array([p[exclude] for p in pool])
    units = []
    for di, d in enumerate(docs):
        idx = [i for i, p in enumerate(pool) if p["doc_id"] == d.doc_id]
        ents = [i for i in idx if pool[i].get("origin") == "step4"]
        facts = [i for i in idx if pool[i].get("origin") != "step4"]
        k_ent = min(len(ents), n_anchors // 2)
        anchors = sample(ents, k_ent, m.seed + di)
        anchors += sample(facts, n_anchors - k_ent, m.seed + 100 + di)
        for ai in anchors:
            anchor = pool[ai]
            sims = vectors @ vectors[ai]
            sims[keys == anchor[exclude]] = -np.inf  # other companies (or documents) only
            top = [int(j) for j in np.argsort(-sims)[: m.crossdoc_candidates] if sims[j] > -np.inf]
            if not top:
                continue
            by_doc: dict[str, list[dict]] = {}
            for j in top:
                by_doc.setdefault(pool[j]["doc_id"], []).append(pool[j])
            others = ", ".join(f"Doc {k}" for k in sorted(by_doc))
            user = (
                f"ONE ANCHOR QA PAIR:\n<anchor>\n[Doc {anchor['doc_id']}]\n"
                f"Q: {anchor['question']}\nA: {anchor['answer']}\n</anchor>\n\n"
                f"QA PAIRS FROM OTHER DOCUMENTS ({others}):\n<candidates>\n"
                + "\n\n".join(_format(k, v) for k, v in by_doc.items())
                + "\n</candidates>"
            )
            units.append(
                Unit(
                    "step5",
                    f"x-{anchor['qid']}",
                    d.doc_id,
                    "qa_synthesis",
                    system,
                    user,
                    CrossBatch,
                    {"anchor_doc": anchor["doc_id"], "candidate_docs": sorted(by_doc)},
                )
            )
    return units


def parse_step5(u: Unit, out: CrossBatch) -> dict:
    """Keep pairs that really span the anchor's document and a candidate document."""
    allowed = {u.payload["anchor_doc"], *u.payload["candidate_docs"]}
    pairs, rejected = [], 0
    for i, c in enumerate(out.crossdoc_qa_pairs, start=1):
        docs = set(c.source_doc_ids) & allowed
        if len(docs) < 2:
            rejected += 1
            continue
        pairs.append(
            {
                "qid": f"{u.unit_id}-x{i:02d}",
                "question": c.question,
                "answer": c.answer,
                "type": c.type,
                "source_doc_ids": sorted(docs),
            }
        )
    return {"pairs": pairs, "rejected_single_doc": rejected}
