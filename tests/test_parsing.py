from datetime import date
from pathlib import Path

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.parsing import (
    cache_state,
    load_pages,
    page_records,
    parsed_dir,
    reexport_doc,
    render_document,
)


def _prov(page: int) -> ProvenanceItem:
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 1))


def _docling_doc() -> DoclingDocument:
    d = DoclingDocument(name="t")
    for p in (1, 2, 3):
        d.add_page(page_no=p, size=Size(width=100, height=100))
        d.add_text(label=DocItemLabel.TEXT, text=f"Body text on page {p} & MD&A.", prov=_prov(p))
    cell = TableCell(
        text="$ 96,221",
        start_row_offset_idx=0,
        end_row_offset_idx=1,
        start_col_offset_idx=0,
        end_col_offset_idx=1,
    )
    d.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[cell]), prov=_prov(2))
    return d


def _doc(page_map, sha="abc") -> Doc:
    return Doc(
        doc_id="t-doc",
        filing_id="t",
        company="T",
        ticker="T",
        form="10-K",
        fiscal_year=2025,
        fiscal_period="FY2025",
        period_end=date(2025, 12, 31),
        split="base",
        title="t",
        sections=[],
        path=Path("unused.pdf"),
        page_map=page_map,
        sha256=sha,
    )


def test_page_records_map_excerpt_pages_to_source_pages():
    pages = page_records(_docling_doc(), _doc([5, 9, 10]))
    assert [p.source_page for p in pages] == [5, 9, 10]
    assert [p.n_tables for p in pages] == [0, 1, 0]
    assert "MD&A" in pages[0].markdown  # no HTML escaping
    assert "96,221" in pages[1].markdown
    assert render_document(pages).startswith("<!-- page 5 -->")


def test_page_count_mismatch_is_an_error():
    with pytest.raises(ValueError, match="3 pages"):
        page_records(_docling_doc(), _doc([5, 9]))


def test_cache_state_and_reexport(tmp_path):
    base = load_config()
    cfg = base.model_copy(update={"paths": base.paths.model_copy(update={"parsed": tmp_path})})
    doc = _doc([5, 9, 10])
    assert cache_state(doc, cfg) == "convert"
    out = parsed_dir(doc, cfg)
    out.mkdir(parents=True)
    _docling_doc().save_as_json(out / "docling.json")
    reexport_doc(doc, cfg)
    assert cache_state(doc, cfg) == "current"
    assert [p.source_page for p in load_pages(doc, cfg)] == [5, 9, 10]
    assert cache_state(_doc([5, 9, 10], sha="changed"), cfg) == "convert"
