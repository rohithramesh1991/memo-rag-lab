"""LanceDB index for System A: bge-m3 dense vectors plus a BM25 full-text index.

Both are built over ``contextualized_text`` (Haiku context + chunk text). The ablation table holds
the same chunks with no context, so contextual retrieval's effect can be measured. Vector search
is exact (a few hundred rows need no ANN index). ``append_docs`` adds documents to an existing
table (the update path) and refreshes the full-text index.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pyarrow as pa

from memo_rag_lab import gpu
from memo_rag_lab.chunking import CHUNK_VERSION, load_chunks
from memo_rag_lab.config import Config, load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.rag.contextualize import (
    CONTEXT_VERSION,
    contextualized_text,
    is_done,
    load_contexts,
)

INDEX_VERSION = 2  # 2: page_offsets / page_numbers columns
SEARCH_FIELD = "contextualized_text"


def index_rows(docs: list[Doc], cfg: Config, contextualized: bool) -> tuple[list[dict], list[str]]:
    """One row per chunk; also returns the chunk ids that lack a usable context."""
    rows, missing = [], []
    for doc in docs:
        contexts = load_contexts(doc, cfg) if contextualized else {}
        for c in load_chunks(doc, cfg):
            rec = contexts.get(c.chunk_id)
            ok = is_done(rec, c)
            context = rec["context"] if ok else ""
            if contextualized and not ok:
                missing.append(c.chunk_id)
            rows.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "filing_id": c.filing_id,
                    "company": c.company,
                    "ticker": c.ticker,
                    "fiscal_year": c.fiscal_year,
                    "fiscal_period": c.fiscal_period,
                    "section_path": c.section_path,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "pages": c.pages,
                    "page_offsets": [s[0] for s in c.page_spans],
                    "page_numbers": [s[1] for s in c.page_spans],
                    "is_table": c.is_table,
                    "n_tokens": c.n_tokens,
                    "text": c.text,
                    "context": context,
                    "context_ok": ok,
                    SEARCH_FIELD: contextualized_text(context, c.text),
                }
            )
    return rows, missing


def load_embedder(cfg: Config):
    import torch
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        cfg.models.embedding,
        device=f"cuda:{cfg.gpu.device}",
        model_kwargs={"torch_dtype": torch.float16},
    )


def embed(model, texts: list[str], batch_size: int) -> np.ndarray:
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32)


def _embed_rows(rows: list[dict], cfg: Config) -> tuple[pa.Table, dict]:
    """Embed the rows' search text on the GPU and return an Arrow table plus timings."""
    gpu.reset_peak()
    t0 = time.perf_counter()
    model = load_embedder(cfg)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    vectors = embed(model, [r[SEARCH_FIELD] for r in rows], cfg.retrieval.embed_batch_size)
    embed_s = time.perf_counter() - t1
    peak_mb = gpu.peak_vram_mb()
    del model
    gpu.free_gpu()
    dim = vectors.shape[1]
    columns = {k: [r[k] for r in rows] for k in rows[0]}
    arrow = pa.table(
        {
            **{k: pa.array(v) for k, v in columns.items()},
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), dim),
        }
    )
    stats = {
        "dim": dim,
        "model_load_s": round(load_s, 2),
        "embed_s": round(embed_s, 2),
        "peak_vram_mb": round(peak_mb, 1),
    }
    return arrow, stats


def _refresh_fts(tbl) -> None:
    tbl.create_fts_index(
        SEARCH_FIELD, replace=True, stem=True, remove_stop_words=True, ascii_folding=True
    )


def _connect(cfg: Config):
    import lancedb

    index_dir = cfg.paths.resolve("index")
    index_dir.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(index_dir)), index_dir


def build_index(
    docs: list[Doc],
    cfg: Config | None = None,
    *,
    table: str,
    contextualized: bool,
    allow_missing_contexts: bool = False,
) -> dict:
    """Embed every chunk, (re)write the LanceDB table and its BM25 index. Returns a meta record."""
    cfg = cfg or load_config()
    rows, missing = index_rows(docs, cfg, contextualized)
    if missing and not allow_missing_contexts:
        raise RuntimeError(
            f"{len(missing)} chunks have no context (e.g. {missing[:3]}); contextualize first "
            "or pass allow_missing_contexts=True"
        )
    arrow, stats = _embed_rows(rows, cfg)
    t0 = time.perf_counter()
    db, index_dir = _connect(cfg)
    tbl = db.create_table(table, data=arrow, mode="overwrite")
    _refresh_fts(tbl)
    meta = {
        "table": table,
        "index_version": INDEX_VERSION,
        "chunk_version": CHUNK_VERSION,
        "context_version": CONTEXT_VERSION if contextualized else None,
        "contextualized": contextualized,
        "embedding_model": cfg.models.embedding,
        "n_rows": len(rows),
        "n_missing_contexts": len(missing),
        "docs": [d.doc_id for d in docs],
        "write_s": round(time.perf_counter() - t0, 2),
        **stats,
    }
    (index_dir / f"{table}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def append_docs(docs: list[Doc], cfg: Config | None = None, *, table: str) -> dict:
    """Add (or replace) documents in an existing contextualized table and refresh BM25."""
    cfg = cfg or load_config()
    rows, missing = index_rows(docs, cfg, contextualized=True)
    arrow, stats = _embed_rows(rows, cfg)
    t0 = time.perf_counter()
    db, index_dir = _connect(cfg)
    tbl = db.open_table(table)
    ids = ", ".join(f"'{d.doc_id}'" for d in docs)
    before = tbl.count_rows()
    tbl.delete(f"doc_id IN ({ids})")  # idempotent: re-running an update replaces the rows
    replaced = before - tbl.count_rows()
    tbl.add(arrow)
    _refresh_fts(tbl)
    write_s = time.perf_counter() - t0
    meta_path = index_dir / f"{table}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("updates", []).append(
        {"docs": [d.doc_id for d in docs], "rows": len(rows), "replaced": replaced}
    )
    meta["n_rows"] = tbl.count_rows()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "table": table,
        "rows_added": len(rows),
        "rows_replaced": replaced,
        "n_rows": meta["n_rows"],
        "n_missing_contexts": len(missing),
        "write_s": round(write_s, 2),
        **stats,
    }


def embed_texts(cfg: Config, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Load bge-m3 under the VRAM cap, embed (normalised), and free the GPU again."""
    from memo_rag_lab import gpu

    gpu.apply_vram_cap()
    model = load_embedder(cfg)
    vecs = embed(model, texts, batch_size)
    del model
    gpu.free_gpu()
    return vecs
