"""System A update: add one new PDF to the index end to end, timed and costed.

Steps, each logged to telemetry (system "rag", stage "update"):
  1. parse          Docling on the GPU, always from the PDF (no cached parse), so timing is honest
  2. chunk          structure-aware chunks
  3. contextualize  Haiku context per chunk, the new document as the cached prefix (API)
  4. index          embed with bge-m3 and append to the LanceDB table, then refresh BM25

A manifest document (the update experiment's held-out filing) is named by --doc-id. Any other PDF
needs --pdf plus its metadata. --table/--copy-from update a scratch copy of the index instead of
the real one, for testing.

    uv run python pipelines/rag/update.py --doc-id nvda-10q-fy2027q2
    uv run python pipelines/rag/update.py --pdf some.pdf --doc-id scratch-x --company "NVIDIA \\
        Corporation" --ticker NVDA --form 10-K --fiscal-year 2026 --fiscal-period FY2026 \\
        --period-end 2026-01-25 --table chunks_update_test --copy-from chunks
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from pypdf import PdfReader

from memo_rag_lab import gpu
from memo_rag_lab.chunking import chunk_doc, load_chunks
from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import Doc, load_manifest, sha256_file
from memo_rag_lab.llm import LLM
from memo_rag_lab.parsing import build_converter, parse_doc
from memo_rag_lab.rag.contextualize import CacheNotHitError, contextualize_doc
from memo_rag_lab.rag.index import _connect, _refresh_fts, append_docs
from memo_rag_lab.telemetry import Telemetry, new_run_id

Opt = typer.Option


def _resolve_doc(doc_id: str, pdf: Path | None, meta: dict) -> Doc:
    manifest = load_manifest()
    known = {d.doc_id: d for d in manifest.docs()}
    if pdf is None:
        if doc_id not in known:
            raise typer.BadParameter(f"{doc_id} is not in the manifest; pass --pdf and metadata")
        doc = known[doc_id]
        if doc.split == "base":
            raise typer.BadParameter(f"{doc_id} is a base document; it is already indexed")
        return doc
    if doc_id in known:
        raise typer.BadParameter(f"{doc_id} is a manifest doc_id; pick another for an ad-hoc PDF")
    missing = [k for k, v in meta.items() if v is None]
    if missing:
        raise typer.BadParameter(f"--pdf needs metadata: {', '.join('--' + m for m in missing)}")
    n = len(PdfReader(pdf).pages)
    return Doc(
        doc_id=doc_id,
        filing_id=doc_id,
        company=meta["company"],
        ticker=meta["ticker"],
        form=meta["form"],
        fiscal_year=meta["fiscal_year"],
        fiscal_period=meta["fiscal_period"],
        period_end=date.fromisoformat(meta["period_end"]),
        split="fresh",
        title=f"{meta['company']} {meta['form']} {meta['fiscal_period']} ({pdf.name})",
        sections=[],
        path=pdf.resolve(),
        page_map=list(range(1, n + 1)),
        sha256=sha256_file(pdf),
    )


def main(
    doc_id: Annotated[str, Opt(help="Manifest doc_id, or a new id for an ad-hoc --pdf")],
    pdf: Annotated[Path | None, Opt(help="An ad-hoc PDF (not in the manifest)")] = None,
    company: Annotated[str | None, Opt()] = None,
    ticker: Annotated[str | None, Opt()] = None,
    form: Annotated[str | None, Opt()] = None,
    fiscal_year: Annotated[int | None, Opt()] = None,
    fiscal_period: Annotated[str | None, Opt()] = None,
    period_end: Annotated[str | None, Opt(help="YYYY-MM-DD")] = None,
    table: Annotated[str | None, Opt(help="Table to update (default: retrieval.table)")] = None,
    copy_from: Annotated[str | None, Opt(help="First copy this table into --table")] = None,
    workers: int = Opt(8, help="Parallel contextualization calls"),
) -> None:
    cfg = load_config()
    meta = {
        "company": company,
        "ticker": ticker,
        "form": form,
        "fiscal_year": fiscal_year,
        "fiscal_period": fiscal_period,
        "period_end": period_end,
    }
    doc = _resolve_doc(doc_id, pdf, meta)
    table = table or cfg.retrieval.table
    if copy_from:
        if table == copy_from or table == cfg.retrieval.table:
            raise typer.BadParameter("--copy-from needs a separate scratch --table")
        db, _ = _connect(cfg)
        db.create_table(table, data=db.open_table(copy_from).to_arrow(), mode="overwrite")
        _refresh_fts(db.open_table(table))
        print(f"scratch table '{table}' copied from '{copy_from}'")

    tel = Telemetry(new_run_id("rag-update"))
    llm = LLM(cfg, telemetry=tel)
    steps: dict[str, float] = {}
    t_all = time.perf_counter()
    print(f"updating table '{table}' with {doc.doc_id} ({len(doc.page_map)} pages, {doc.path})")

    # 1. parse (always from the PDF) -----------------------------------------
    cap = gpu.apply_vram_cap()
    with tel.timed(system="rag", stage="update", step="parse", gpu=True, doc_id=doc.doc_id) as ev:
        from docling.datamodel.base_models import InputFormat

        converter = build_converter()
        converter.initialize_pipeline(InputFormat.PDF)
        pmeta = parse_doc(converter, doc, cfg)
        del converter
        gpu.free_gpu()
    steps["parse"] = ev["wall_s"]
    print(f"1. parse: {pmeta['n_pages']} pages, {pmeta['n_tables']} tables, {ev['wall_s']:.1f}s "
          f"(incl. model load), peak VRAM {ev['peak_vram_mb']:,.0f} MiB")  # fmt: skip

    # 2. chunk -----------------------------------------------------------------
    with tel.timed(system="rag", stage="update", step="chunk", doc_id=doc.doc_id) as ev:
        cmeta = chunk_doc(doc, cfg)
    steps["chunk"] = ev["wall_s"]
    chunks = load_chunks(doc, cfg)
    print(f"2. chunk: {cmeta['n_chunks']} chunks ({cmeta['n_table_chunks']} with tables), "
          f"{ev['wall_s']:.1f}s")  # fmt: skip

    # 3. contextualize ---------------------------------------------------------
    with tel.timed(system="rag", stage="update", step="contextualize", doc_id=doc.doc_id) as ev:
        try:
            res = contextualize_doc(llm, doc, chunks, cfg, workers)
        except CacheNotHitError as exc:
            print(f"STOPPED: {exc}")
            sys.exit(1)
        ev.update(cost_usd=round(res.cost_usd, 5), failed=len(res.failed))
    steps["contextualize"] = ev["wall_s"]
    reused = f", {res.skipped} reused from an earlier run" if res.skipped else ""
    print(f"3. contextualize: {res.done} new{reused}, {len(res.failed)} failed, cache read "
          f"{res.cache_read_tokens:,} tok, ${res.cost_usd:.4f}, {ev['wall_s']:.1f}s")  # fmt: skip

    # 4. index -----------------------------------------------------------------
    with tel.timed(
        system="rag", stage="update", step="index", gpu=True, doc_id=doc.doc_id, table=table
    ) as ev:
        imeta = append_docs([doc], cfg, table=table)
        ev.update(rows_added=imeta["rows_added"], n_rows=imeta["n_rows"])
    steps["index"] = ev["wall_s"]
    print(f"4. index: +{imeta['rows_added']} rows (replaced {imeta['rows_replaced']}), table now "
          f"{imeta['n_rows']} rows, BM25 refreshed, {ev['wall_s']:.1f}s")  # fmt: skip

    total = time.perf_counter() - t_all
    tel.log(
        system="rag",
        stage="update",
        step="total",
        doc_id=doc.doc_id,
        wall_s=round(total, 2),
        cost_usd=round(llm.total_cost_usd, 5),
        table=table,
        **{f"{k}_s": v for k, v in steps.items()},
    )
    print(f"\nupdate total {total:.1f}s ({', '.join(f'{k} {v:.1f}s' for k, v in steps.items())}); "
          f"API ${llm.total_cost_usd:.4f}; VRAM cap {cap['cap_gib']} GiB")  # fmt: skip
    print(f"telemetry: {tel.path}")


if __name__ == "__main__":
    typer.run(main)
