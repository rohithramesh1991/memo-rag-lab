"""System A retrieval: hybrid search (bge-m3 + BM25, RRF) to the top 25, then rerank to 5.

The reranker is ``bge-reranker-large`` run in our own code, so its latency is attributable. It
reads at most 512 tokens per (query, passage) pair, shorter than a full chunk plus its context.
Rather than truncate (which hides the tail of every long chunk, often the table rows a question
asks about), each chunk is scored as overlapping windows of its text, each window carrying the
chunk's context, and the chunk takes its best window's score.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from memo_rag_lab.config import Config, load_config
from memo_rag_lab.rag.index import SEARCH_FIELD, embed, load_embedder

_PAIR_SPECIAL_TOKENS = 4  # <s> query </s></s> passage </s> for XLM-R models


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    company: str
    fiscal_period: str
    section_path: str
    pages: list[int]
    is_table: bool
    text: str
    context: str
    fused_rank: int
    fused_score: float
    rerank_score: float | None = None
    page_spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Retrieval:
    query: str
    fused: list[Hit]
    top: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)
    n_rerank_pairs: int = 0


class Retriever:
    def __init__(self, cfg: Config | None = None, table: str | None = None):
        import lancedb
        import torch
        from sentence_transformers import CrossEncoder

        self.cfg = cfg or load_config()
        r = self.cfg.retrieval
        self.table_name = table or r.table
        self.embedder = load_embedder(self.cfg)
        self.reranker = CrossEncoder(
            self.cfg.models.reranker,
            device=f"cuda:{self.cfg.gpu.device}",
            max_length=r.rerank_max_length,
            model_kwargs={"torch_dtype": torch.float16},
        )
        self.tokenizer = self.reranker.tokenizer
        # _windows tokenizes whole chunks only to find window offsets; the model never sees
        # more than rerank_max_length, so the tokenizer's length warning is noise here.
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
        db = lancedb.connect(str(self.cfg.paths.resolve("index")))
        self.table = db.open_table(self.table_name)

    def fuse(self, query: str, k: int) -> list[Hit]:
        from lancedb.query import MatchQuery
        from lancedb.rerankers import RRFReranker

        vec = embed(self.embedder, [query], 1)[0]
        rows = (
            self.table.search(
                query_type="hybrid", vector_column_name="vector", fts_columns=SEARCH_FIELD
            )
            .vector(vec)
            .text(MatchQuery(query, column=SEARCH_FIELD))
            .rerank(RRFReranker(K=self.cfg.retrieval.rrf_k))
            .limit(k)
            .to_list()
        )
        return [
            Hit(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                company=row["company"],
                fiscal_period=row["fiscal_period"],
                section_path=row["section_path"],
                pages=list(row["pages"]),
                is_table=row["is_table"],
                text=row["text"],
                context=row["context"],
                fused_rank=i + 1,
                fused_score=float(row["_relevance_score"]),
                page_spans=list(zip(row["page_offsets"], row["page_numbers"], strict=True)),
            )
            for i, row in enumerate(rows)
        ]

    def _windows(self, query: str, hit: Hit) -> list[str]:
        r = self.cfg.retrieval
        q_len = len(self.tokenizer.encode(query, add_special_tokens=False))
        prefix = f"{hit.context}\n\n" if hit.context else ""
        p_len = len(self.tokenizer.encode(prefix, add_special_tokens=False)) if prefix else 0
        budget = r.rerank_max_length - q_len - _PAIR_SPECIAL_TOKENS - p_len
        if budget < 64:  # context too long to repeat: score the bare text
            prefix, budget = "", r.rerank_max_length - q_len - _PAIR_SPECIAL_TOKENS
        enc = self.tokenizer(hit.text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        n = len(offsets)
        if n <= budget:
            return [prefix + hit.text]
        stride = max(1, int(budget * (1 - r.rerank_window_overlap)))
        starts = list(range(0, n - budget, stride)) + [n - budget]
        return [prefix + hit.text[offsets[s][0] : offsets[s + budget - 1][1]] for s in starts]

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> tuple[list[Hit], int]:
        if not hits:
            return [], 0
        pairs, owner = [], []
        for i, h in enumerate(hits):
            for w in self._windows(query, h):
                pairs.append((query, w))
                owner.append(i)
        scores = self.reranker.predict(
            pairs,
            batch_size=self.cfg.retrieval.rerank_batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        best = np.full(len(hits), -np.inf)
        for i, s in zip(owner, scores, strict=True):
            best[i] = max(best[i], float(s))
        for h, s in zip(hits, best, strict=True):
            h.rerank_score = float(s)
        ranked = sorted(hits, key=lambda h: h.rerank_score, reverse=True)
        return ranked[:top_k], len(pairs)

    def retrieve(self, query: str, fusion_k: int | None = None, top_k: int | None = None):
        r = self.cfg.retrieval
        t0 = time.perf_counter()
        fused = self.fuse(query, fusion_k or r.fusion_top_k)
        t1 = time.perf_counter()
        top, n_pairs = self.rerank(query, list(fused), top_k or r.rerank_top_k)
        t2 = time.perf_counter()
        return Retrieval(
            query=query,
            fused=fused,
            top=top,
            timings_ms={
                "embed_and_search": round((t1 - t0) * 1000, 1),
                "rerank": round((t2 - t1) * 1000, 1),
            },
            n_rerank_pairs=n_pairs,
        )
