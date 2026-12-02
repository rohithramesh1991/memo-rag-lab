import io

import pytest
from pypdf import PdfReader, PdfWriter

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import (
    Excerpt,
    Filing,
    format_pages,
    load_manifest,
    parse_pages,
    save_manifest,
    sha256_bytes,
    slice_pdf,
)


def test_parse_and_format_pages():
    assert parse_pages("4-31, 51-55,61") == [(4, 31), (51, 55), (61, 61)]
    assert format_pages([(4, 31), (61, 61)]) == "4-31, 61"
    for bad in ("0-3", "5-3", "1-5, 4-6", "6, 2", "a-b", ""):
        with pytest.raises(ValueError):
            parse_pages(bad)


def test_page_map_turns_excerpt_pages_into_source_pages():
    ex = Excerpt(doc_id="x-a", title="t", sections=[], pages="3, 5, 21-23")
    assert ex.page_map == [3, 5, 21, 22, 23]


def _filing(**over):
    base = dict(
        filing_id="x",
        company="X",
        ticker="X",
        form="10-K",
        fiscal_year=2025,
        fiscal_period="FY2025",
        period_end="2025-12-31",
        filed="2026-02-01",
        split="base",
        source_file="data/raw_pdfs/x.pdf",
        excerpts=[
            {"doc_id": "x-a", "title": "a", "sections": [], "pages": "1-10"},
            {"doc_id": "x-b", "title": "b", "sections": [], "pages": "11-20"},
        ],
    )
    base.update(over)
    return base


def test_overlapping_excerpts_in_one_filing_are_rejected():
    Filing.model_validate(_filing())
    bad = _filing(
        excerpts=[
            {"doc_id": "x-a", "title": "a", "sections": [], "pages": "1-10"},
            {"doc_id": "x-b", "title": "b", "sections": [], "pages": "10-20"},
        ]
    )
    with pytest.raises(ValueError, match="page 10"):
        Filing.model_validate(bad)


def test_real_manifest_keeps_fresh_filing_apart():
    cfg = load_config()
    m = load_manifest()
    base, fresh = m.docs("base"), m.docs("fresh")
    assert len(base) == 8 and len(fresh) == 1
    assert {d.company for d in base} == {
        "NVIDIA Corporation",
        "Advanced Micro Devices, Inc.",
        "Intel Corporation",
        "Broadcom Inc.",
    }
    assert 200 <= sum(len(d.page_map) for d in base) <= 250
    assert 8 <= len(fresh[0].page_map) <= 12
    raw, fresh_dir = cfg.paths.resolve("raw_pdfs"), cfg.paths.resolve("fresh_pdfs")
    assert all(d.path.is_relative_to(raw) for d in base)
    assert fresh[0].path.is_relative_to(fresh_dir)
    # Fresh filing must come after every base filing's period.
    fresh_filing = next(f for f in m.filings if f.split == "fresh")
    assert all(f.period_end < fresh_filing.period_end for f in m.filings if f.split == "base")


def test_manifest_round_trips(tmp_path):
    m = load_manifest()
    out = save_manifest(m, tmp_path / "manifest.yaml")
    assert load_manifest(out) == m
    assert out.read_text(encoding="utf-8").startswith("# Corpus manifest")


def _pdf_with_page_widths(widths):
    w = PdfWriter()
    for width in widths:
        w.add_blank_page(width=width, height=500)
    buf = io.BytesIO()
    w.write(buf)
    return PdfReader(io.BytesIO(buf.getvalue()))


def test_slice_pdf_picks_pages_and_is_deterministic():
    reader = _pdf_with_page_widths([100 + i for i in range(10)])  # page p has width 99 + p
    one = slice_pdf(reader, [(2, 3), (7, 7)], title="t", subject="s")
    two = slice_pdf(reader, [(2, 3), (7, 7)], title="t", subject="s")
    assert sha256_bytes(one) == sha256_bytes(two)
    out = PdfReader(io.BytesIO(one))
    assert [int(p.mediabox.width) for p in out.pages] == [101, 102, 106]
    assert out.metadata.title == "t"
    with pytest.raises(ValueError, match="10 pages"):
        slice_pdf(reader, [(9, 11)], title="t", subject="s")
