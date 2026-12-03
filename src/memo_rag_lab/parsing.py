"""Docling parse of the corpus excerpts, cached per document with a page map.

Output per document, under ``data/parsed/<split>/<doc_id>/``:

- ``docling.json``  the full DoclingDocument (headings, tables, provenance), for chunking.
- ``pages.jsonl``   one record per excerpt page: its source-PDF page number and markdown.
                    This is the page map; every span of text resolves to a source page.
- ``document.md``   all pages concatenated, each preceded by ``<!-- page N -->``, for reading.
- ``meta.json``     excerpt hash, versions, options, counts and timings. Written last, so its
                    presence marks a complete parse.

Parsing has two stages with separate cache versions. *Convert* runs Docling on the GPU and saves
``docling.json``; *export* renders markdown from that JSON in seconds. A change to the markdown
format bumps only ``EXPORT_VERSION`` and needs no re-conversion.

Base and fresh documents live in separate trees, so nothing reading ``parsed/base`` can pick up
the held-out filing.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import time
from pathlib import Path

from pydantic import BaseModel

from memo_rag_lab.config import Config, load_config
from memo_rag_lab.corpus import Doc

# Bump CONVERT_VERSION when Docling pipeline options change (forces a GPU re-parse), and
# EXPORT_VERSION when the markdown rendering changes (re-export from docling.json only).
CONVERT_VERSION = 1
EXPORT_VERSION = 2

CONVERT_OPTIONS = {
    "do_ocr": False,  # every excerpt page has a text layer (EDGAR / IR-site PDFs)
    "do_table_structure": True,
    "table_mode": "accurate",
    "do_cell_matching": True,
    "device": "cuda",
}

# Text stays verbatim: no HTML-entity or underscore escaping, so "MD&A" stays "MD&A" and evidence
# quotes can be matched against the parsed text. Compact tables drop the cell padding Docling
# adds for alignment, which is about a third of the characters on table-heavy pages.
MARKDOWN_OPTIONS = {"escape_html": False, "escape_underscores": False, "compact_tables": True}


class ParsedPage(BaseModel):
    doc_id: str
    excerpt_page: int
    source_page: int
    n_chars: int
    n_tables: int
    markdown: str


def parsed_dir(doc: Doc, cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    return cfg.paths.resolve("parsed") / doc.split / doc.doc_id


def read_meta(doc: Doc, cfg: Config | None = None) -> dict | None:
    path = parsed_dir(doc, cfg) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cache_state(doc: Doc, cfg: Config | None = None) -> str:
    """``"current"``, ``"reexport"`` (conversion still valid, markdown stale) or ``"convert"``."""
    meta = read_meta(doc, cfg)
    if not meta or meta.get("excerpt_sha256") != doc.sha256:
        return "convert"
    if meta.get("convert_version") != CONVERT_VERSION:
        return "convert"
    if not (parsed_dir(doc, cfg) / "docling.json").exists():
        return "convert"
    return "current" if meta.get("export_version") == EXPORT_VERSION else "reexport"


def load_pages(doc: Doc, cfg: Config | None = None) -> list[ParsedPage]:
    if cache_state(doc, cfg) != "current":
        raise FileNotFoundError(
            f"{doc.doc_id} has no current parse; run `uv run python scripts/parse_corpus.py`"
        )
    path = parsed_dir(doc, cfg) / "pages.jsonl"
    with path.open(encoding="utf-8") as f:
        return [ParsedPage.model_validate_json(line) for line in f if line.strip()]


def render_document(pages: list[ParsedPage]) -> str:
    return "\n\n".join(f"<!-- page {p.source_page} -->\n\n{p.markdown}" for p in pages) + "\n"


def render_tagged(doc: Doc, cfg: Config | None = None) -> str:
    """The whole document as it goes into a prompt: metadata attributes and page-tagged markdown.

    Deterministic, so it can serve as a cached prompt prefix.
    """
    head = (
        f'<document doc_id="{doc.doc_id}" company="{doc.company}" form="{doc.form}" '
        f'fiscal_period="{doc.fiscal_period}" period_end="{doc.period_end}" title="{doc.title}">'
    )
    body = "\n".join(
        f'<page number="{p.source_page}">\n{p.markdown}\n</page>' for p in load_pages(doc, cfg)
    )
    return f"{head}\n{body}\n</document>"


def build_converter(num_threads: int = 8):
    """A Docling PDF converter on CUDA: text layer (no OCR) plus TableFormer in accurate mode."""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(
        do_ocr=CONVERT_OPTIONS["do_ocr"],
        do_table_structure=CONVERT_OPTIONS["do_table_structure"],
        table_structure_options=TableStructureOptions(
            mode=TableFormerMode.ACCURATE, do_cell_matching=CONVERT_OPTIONS["do_cell_matching"]
        ),
        generate_page_images=False,
        generate_picture_images=False,
        accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CUDA, num_threads=num_threads
        ),
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def page_records(dl_doc, doc: Doc) -> list[ParsedPage]:
    """Per-page markdown with the source page each excerpt page came from."""
    from docling_core.types.doc import TableItem

    n = dl_doc.num_pages()
    if n != len(doc.page_map):
        raise ValueError(
            f"{doc.doc_id}: Docling saw {n} pages, the manifest maps {len(doc.page_map)}"
        )
    pages = []
    for i in range(1, n + 1):
        text = dl_doc.export_to_markdown(page_no=i, **MARKDOWN_OPTIONS).strip()
        n_tables = sum(
            1 for item, _ in dl_doc.iterate_items(page_no=i) if isinstance(item, TableItem)
        )
        pages.append(
            ParsedPage(
                doc_id=doc.doc_id,
                excerpt_page=i,
                source_page=doc.source_page(i),
                n_chars=len(text),
                n_tables=n_tables,
                markdown=text,
            )
        )
    return pages


def _write_export(dl_doc, doc: Doc, out: Path, convert_s: float | None) -> dict:
    pages = page_records(dl_doc, doc)
    with (out / "pages.jsonl").open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(p.model_dump_json() + "\n")
    (out / "document.md").write_text(render_document(pages), encoding="utf-8")
    meta = {
        "doc_id": doc.doc_id,
        "split": doc.split,
        "excerpt_sha256": doc.sha256,
        "convert_version": CONVERT_VERSION,
        "export_version": EXPORT_VERSION,
        "convert_options": CONVERT_OPTIONS,
        "markdown_options": MARKDOWN_OPTIONS,
        "versions": {p: md.version(p) for p in ("docling", "docling-core", "docling-parse")},
        "n_pages": len(pages),
        "n_tables": sum(p.n_tables for p in pages),
        "n_chars": sum(p.n_chars for p in pages),
        "short_pages": [p.source_page for p in pages if p.n_chars < 200],
        "convert_s": convert_s,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_doc(converter, doc: Doc, cfg: Config | None = None) -> dict:
    """Convert one excerpt with Docling and write its cache directory. Returns the meta record."""
    from docling.datamodel.base_models import ConversionStatus

    if not doc.path.exists():
        raise FileNotFoundError(f"{doc.path} is missing; run scripts/prepare_corpus.py")
    out = parsed_dir(doc, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)  # invalidate first: a crash leaves no stale cache

    t0 = time.perf_counter()
    result = converter.convert(doc.path, raises_on_error=True)
    convert_s = round(time.perf_counter() - t0, 2)
    if result.status != ConversionStatus.SUCCESS:
        errors = "; ".join(str(e) for e in result.errors)
        raise RuntimeError(f"{doc.doc_id}: Docling status {result.status}: {errors}")
    result.document.save_as_json(out / "docling.json")
    return _write_export(result.document, doc, out, convert_s)


def parse_from_pdf(doc: Doc, cfg: Config | None = None) -> dict:
    """Parse one PDF from scratch on the GPU (no cache), as an update does, then free the GPU.

    The time includes loading Docling's models, which an update pays too.
    """
    from docling.datamodel.base_models import InputFormat

    from memo_rag_lab import gpu

    converter = build_converter()
    converter.initialize_pipeline(InputFormat.PDF)
    meta = parse_doc(converter, doc, cfg)
    del converter
    gpu.free_gpu()
    return meta


def reexport_doc(doc: Doc, cfg: Config | None = None) -> dict:
    """Rebuild pages.jsonl, document.md and meta.json from a saved docling.json (no GPU)."""
    from docling_core.types.doc import DoclingDocument

    out = parsed_dir(doc, cfg)
    old = read_meta(doc, cfg) or {}
    (out / "meta.json").unlink(missing_ok=True)
    dl_doc = DoclingDocument.load_from_json(out / "docling.json")
    return _write_export(dl_doc, doc, out, old.get("convert_s"))
