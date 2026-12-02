"""Parse the corpus excerpts with Docling on the GPU, caching markdown and a page map per doc.

Reads the excerpts listed in data/corpus_manifest.yaml (run scripts/prepare_corpus.py first) and
writes data/parsed/<split>/<doc_id>/ (see memo_rag_lab.parsing). Documents with a current cache
are skipped; documents whose conversion is current but whose markdown format changed are only
re-exported from their saved docling.json. The first run downloads Docling's layout and table
models from Hugging Face; once cached, set HF_HUB_OFFLINE=1 to skip the Hub check.

    uv run python scripts/parse_corpus.py                  # base and fresh
    uv run python scripts/parse_corpus.py --split base
    uv run python scripts/parse_corpus.py --reexport       # re-render markdown, no Docling run
    uv run python scripts/parse_corpus.py --force --only nvda-10k-fy2026-business
"""

from __future__ import annotations

import sys
from typing import Annotated, Literal

import typer

from memo_rag_lab import gpu
from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.parsing import (
    build_converter,
    cache_state,
    parse_doc,
    parsed_dir,
    read_meta,
    reexport_doc,
)
from memo_rag_lab.telemetry import Telemetry, new_run_id


def main(
    split: str = typer.Option("all", help="base, fresh or all"),
    only: Annotated[
        list[str] | None, typer.Option(help="Parse only these doc_ids (repeatable)")
    ] = None,
    force: bool = typer.Option(False, help="Re-run Docling even if the cache is current"),
    reexport: bool = typer.Option(
        False, help="Re-render markdown from saved docling.json for every selected doc"
    ),
) -> None:
    if split not in ("base", "fresh", "all"):
        raise typer.BadParameter("split must be base, fresh or all")
    if force and reexport:
        raise typer.BadParameter("--force and --reexport are mutually exclusive")
    cfg = load_config()
    which: Literal["base", "fresh"] | None = None if split == "all" else split  # type: ignore[assignment]
    docs = load_manifest().docs(which, cfg)
    if only:
        unknown = set(only) - {d.doc_id for d in docs}
        if unknown:
            raise typer.BadParameter(f"unknown doc_id(s) for split {split}: {sorted(unknown)}")
        docs = [d for d in docs if d.doc_id in only]

    unpinned = [d.doc_id for d in docs if not d.sha256 or not d.path.exists()]
    if unpinned:
        print(f"Excerpts missing or unpinned: {unpinned}. Run scripts/prepare_corpus.py first.")
        sys.exit(1)

    plan = {}
    for d in docs:
        state = "convert" if force else cache_state(d, cfg)
        if reexport and (parsed_dir(d, cfg) / "docling.json").exists():
            state = "reexport"
        plan[d.doc_id] = state
    to_convert = [d for d in docs if plan[d.doc_id] == "convert"]
    to_export = [d for d in docs if plan[d.doc_id] == "reexport"]
    print(
        f"{len(docs)} documents: {len(docs) - len(to_convert) - len(to_export)} current, "
        f"{len(to_export)} to re-export, {len(to_convert)} to convert"
    )

    tel = Telemetry(new_run_id("parse"))
    for doc in to_export:
        with tel.timed(system="shared", stage="ingest", step="reexport", doc_id=doc.doc_id):
            reexport_doc(doc, cfg)
        print(f"  re-exported {doc.doc_id}")

    if to_convert:
        cap = gpu.apply_vram_cap()
        print(f"VRAM cap {cap['cap_gib']} GiB on {cap['name']}")
        with tel.timed(system="shared", stage="ingest", step="parse_load_models", gpu=True):
            from docling.datamodel.base_models import InputFormat

            converter = build_converter()
            # Docling loads models lazily; load them now so downloads and model loading are
            # not charged to the first document's parse time.
            converter.initialize_pipeline(InputFormat.PDF)

        for doc in to_convert:
            print(f"  parsing {doc.doc_id} ({len(doc.page_map)} pages)...", flush=True)
            with tel.timed(
                system="shared", stage="ingest", step="parse", gpu=True, doc_id=doc.doc_id
            ) as ev:
                meta = parse_doc(converter, doc, cfg)
                ev.update(
                    split=doc.split,
                    n_pages=meta["n_pages"],
                    n_tables=meta["n_tables"],
                    n_chars=meta["n_chars"],
                )
            print(
                f"    {meta['n_pages']} pages, {meta['n_tables']} tables, "
                f"{meta['n_chars']:,} chars in {ev['wall_s']:.1f}s, "
                f"peak VRAM {ev['peak_vram_mb']:,.0f} MiB"
            )
        gpu.free_gpu()

    print(f"\n{'doc_id':<30} {'split':<6} {'pages':>5} {'tables':>6} {'chars':>9}  short pages")
    for doc in docs:
        m = read_meta(doc, cfg) or {}
        short = ", ".join(f"p{p}" for p in m.get("short_pages", [])) or "-"
        print(
            f"{doc.doc_id:<30} {doc.split:<6} {m.get('n_pages', 0):>5} "
            f"{m.get('n_tables', 0):>6} {m.get('n_chars', 0):>9,}  {short}"
        )
    print(f"\ntelemetry: {tel.path}")


if __name__ == "__main__":
    typer.run(main)
