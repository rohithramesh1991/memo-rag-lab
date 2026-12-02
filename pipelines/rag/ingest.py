"""System A ingest: chunk the base corpus, contextualize every chunk with Haiku, build the index.

Steps (each cached, so a rerun only redoes what changed):
  1. chunk         structure-aware chunks from the Docling parse (local)
  2. contextualize Haiku context per chunk, whole document as the cached prefix (API)
  3. index         bge-m3 vectors + BM25 full-text index in LanceDB (local GPU)

    uv run python pipelines/rag/ingest.py --dry-run   # chunk, then print the API cost estimate
    uv run python pipelines/rag/ingest.py             # the full ingest
    uv run python pipelines/rag/ingest.py --raw-only  # ablation index without contexts, no API

Only the base corpus is ingested; the held-out filing goes in through pipelines/rag/update.py.
"""

from __future__ import annotations

import sys
import time

import typer

from memo_rag_lab import gpu
from memo_rag_lab.chunking import chunk_doc, chunks_current, default_token_counter, load_chunks
from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.llm import LLM
from memo_rag_lab.rag.contextualize import (
    CHARS_PER_TOKEN_HIGH,
    OUTPUT_TOKENS_EST,
    ROUTE,
    CacheNotHitError,
    contextualize_doc,
    estimate_doc,
)
from memo_rag_lab.rag.index import build_index
from memo_rag_lab.telemetry import Telemetry, new_run_id


def main(
    dry_run: bool = typer.Option(False, "--dry-run", help="Chunk and estimate; no API calls"),
    raw_only: bool = typer.Option(False, help="Build only the no-context ablation index"),
    workers: int = typer.Option(8, help="Parallel contextualization calls per document"),
) -> None:
    cfg = load_config()
    docs = load_manifest().docs("base", cfg)
    tel = Telemetry(new_run_id("ingest-dry" if dry_run else "ingest"))
    t_start = time.perf_counter()

    # 1. chunk ---------------------------------------------------------------
    count = None
    with tel.timed(system="rag", stage="ingest", step="chunk") as ev:
        rechunked = 0
        for doc in docs:
            if not chunks_current(doc, cfg):
                count = count or default_token_counter(cfg)
                chunk_doc(doc, cfg, count)
                rechunked += 1
        ev["rechunked_docs"] = rechunked
    chunks = {d.doc_id: load_chunks(d, cfg) for d in docs}
    n_chunks = sum(len(c) for c in chunks.values())
    n_tables = sum(c.is_table for cs in chunks.values() for c in cs)
    print(
        f"1. chunk: {n_chunks} chunks ({n_tables} with tables) from {len(docs)} documents "
        f"({rechunked} re-chunked, {ev['wall_s']:.1f}s)"
    )

    # 2. contextualize -------------------------------------------------------
    route = cfg.route(ROUTE)
    if dry_run:
        print(
            f"\n2. contextualize (dry run): {route.model}, effort {route.effort}, max_tokens "
            f"{route.max_tokens}, whole document as a cached prefix (5-minute TTL)\n"
        )
        print(
            f"{'doc_id':<30} {'chunks':>6} {'doc tok':>8} {'cached':>8} {'no cache':>9} "
            f"{'ceiling':>8}"
        )
        tot = {"n": 0, "cached": 0.0, "uncached": 0.0, "ceiling": 0.0, "hi": 0.0}
        toks = {"input": 0, "read": 0, "write": 0, "output": 0}
        for doc in docs:
            e = estimate_doc(doc, chunks[doc.doc_id], cfg)
            hi = estimate_doc(doc, chunks[doc.doc_id], cfg, CHARS_PER_TOKEN_HIGH)
            print(
                f"{doc.doc_id:<30} {e.n_chunks:>6} {e.doc_tokens:>8,} ${e.cost_cached:>7.3f} "
                f"${e.cost_uncached:>8.3f} ${e.cost_ceiling:>7.3f}"
            )
            tot["n"] += e.n_chunks
            tot["cached"] += e.cost_cached
            tot["uncached"] += e.cost_uncached
            tot["ceiling"] += hi.cost_ceiling
            tot["hi"] += hi.cost_cached
            toks["input"] += e.tokens_input
            toks["read"] += e.tokens_cache_read
            toks["write"] += e.tokens_cache_write
            toks["output"] += e.tokens_output
        print(
            f"{'total':<30} {tot['n']:>6} {'':>8} ${tot['cached']:>7.3f} ${tot['uncached']:>8.3f}\n"
        )
        print(
            f"Calls: {tot['n']} (one per chunk), each document's first call alone, then 8 at a time"
        )
        print(
            f"Tokens (estimate): {toks['write']:,} cache writes, {toks['read']:,} cache reads, "
            f"{toks['input']:,} uncached input, {toks['output']:,} output"
        )
        print(
            f"Expected cost ${tot['cached']:.2f} (${tot['hi']:.2f} if text tokenizes as densely "
            f"as tables); ${tot['uncached']:.2f} if caching failed; hard ceiling "
            f"${tot['ceiling']:.2f} (every call at max_tokens, dense tokenization)"
        )
        print(
            "Assumptions: 3.1 chars/token (measured on this corpus), "
            f"~{OUTPUT_TOKENS_EST} output tokens per chunk; every prompt stays under Haiku's "
            "100K-token price tier. The run stops a document if its second call reads nothing "
            "from the cache. No API calls were made."
        )
        print(f"telemetry: {tel.path}")
        return

    if not raw_only:
        llm = LLM(cfg, telemetry=tel)
        print(f"\n2. contextualize: {route.model}, effort {route.effort}")
        failed: list[str] = []
        with tel.timed(system="rag", stage="ingest", step="contextualize_all") as ev:
            for doc in docs:
                t0 = time.perf_counter()
                try:
                    res = contextualize_doc(llm, doc, chunks[doc.doc_id], cfg, workers)
                except CacheNotHitError as exc:
                    print(f"  STOPPED: {exc}")
                    print(f"  spend so far ${llm.total_cost_usd:.3f}; telemetry {tel.path}")
                    sys.exit(1)
                failed += res.failed
                print(
                    f"  {doc.doc_id:<30} {res.done:>3} new, {res.skipped:>3} cached, "
                    f"{len(res.failed)} failed, cache read {res.cache_read_tokens:>9,} "
                    f"write {res.cache_write_tokens:>7,} tok, ${res.cost_usd:.3f}, "
                    f"{time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
            ev["cost_usd"] = round(llm.total_cost_usd, 4)
            ev["failed_chunks"] = len(failed)
        print(f"  API cost ${llm.total_cost_usd:.3f}; {len(failed)} chunks without a context")
        if failed:
            print(f"  rerun to retry: {failed[:10]}{' ...' if len(failed) > 10 else ''}")

    # 3. index ---------------------------------------------------------------
    cap = gpu.apply_vram_cap()
    table = cfg.retrieval.raw_table if raw_only else cfg.retrieval.table
    with tel.timed(system="rag", stage="ingest", step="index", gpu=True, table=table) as ev:
        meta = build_index(
            docs, cfg, table=table, contextualized=not raw_only, allow_missing_contexts=True
        )
        ev.update({k: meta[k] for k in ("n_rows", "n_missing_contexts", "embed_s")})
    print(
        f"\n3. index '{table}': {meta['n_rows']} rows, {meta['dim']}-d bge-m3 vectors + BM25, "
        f"embed {meta['embed_s']}s (model load {meta['model_load_s']}s), peak VRAM "
        f"{meta['peak_vram_mb']:,.0f} MiB of {cap['cap_gib']} GiB cap"
    )
    if meta["n_missing_contexts"] and not raw_only:
        print(f"   {meta['n_missing_contexts']} chunks indexed without a context")
    print(f"\ningest wall time {time.perf_counter() - t_start:.0f}s; telemetry {tel.path}")


if __name__ == "__main__":
    typer.run(main)
