"""Chunking rules on small synthetic Docling documents (whitespace token counts)."""

from datetime import date
from pathlib import Path

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from memo_rag_lab.chunking import build_chunks
from memo_rag_lab.config import ChunkingCfg
from memo_rag_lab.corpus import Doc

PARAMS = ChunkingCfg(target_tokens=60, min_tokens=40, max_tokens=80, overlap_tokens=10)


def count(text: str) -> int:
    return len(text.split())


def _prov(page: int) -> ProvenanceItem:
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))


class Builder:
    def __init__(self, n_pages: int):
        self.d = DoclingDocument(name="t")
        for p in range(1, n_pages + 1):
            self.d.add_page(page_no=p, size=Size(width=100, height=100))

    def heading(self, text, page):
        self.d.add_heading(text=text, prov=_prov(page))

    def text(self, text, page):
        self.d.add_text(label=DocItemLabel.TEXT, text=text, prov=_prov(page))

    def table(self, rows, page):
        cells = [
            TableCell(
                text=v,
                start_row_offset_idx=r,
                end_row_offset_idx=r + 1,
                start_col_offset_idx=c,
                end_col_offset_idx=c + 1,
                column_header=r == 0,
            )
            for r, row in enumerate(rows)
            for c, v in enumerate(row)
        ]
        data = TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells)
        self.d.add_table(data=data, prov=_prov(page))


def _doc(page_map) -> Doc:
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
        sha256="x",
    )


def words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}." if i % 10 == 9 else f"{tag}{i}" for i in range(n))


def test_table_keeps_lead_in_and_footnote_and_repeats_header_when_split():
    b = Builder(1)
    b.heading("Item 7. Management's Discussion and Analysis", 1)
    b.text(words(70, "p"), 1)
    b.text("Revenue by segment was as follows:", 1)
    b.table([["Segment", "2025"]] + [[f"Seg{i}", f"{i},000"] for i in range(40)], 1)
    b.text("(1) Includes intersegment eliminations.", 1)
    chunks = build_chunks(b.d, _doc([10]), PARAMS, count)
    tables = [c for c in chunks if c.is_table]
    assert len(tables) >= 2  # too big for one chunk: split by row groups
    for c in tables:
        assert c.text.startswith("Revenue by segment was as follows:")
        assert "| Segment | 2025 |" in c.text  # header repeated
        assert c.n_tokens <= PARAMS.max_tokens
    assert "(1) Includes intersegment eliminations." in tables[-1].text
    assert all(c.page_start == 10 for c in chunks)  # source page, not excerpt page


def test_no_chunk_spans_a_page_range_gap_and_path_resets():
    b = Builder(2)
    b.heading("Item 7. Management's Discussion and Analysis", 1)
    b.text(words(30, "a"), 1)
    b.text(words(30, "b"), 2)
    chunks = build_chunks(b.d, _doc([44, 51]), PARAMS, count)
    assert [c.pages for c in chunks] == [[44], [51]]
    assert chunks[1].section_path == ""  # the section from before the gap was cut


def test_small_sections_merge_and_running_headers_are_dropped():
    b = Builder(2)
    b.heading("Item 3. Legal Proceedings", 1)
    b.text("See Note 12.", 1)
    b.heading("Item 4. Mine Safety Disclosures", 1)
    b.text("Not applicable.", 1)
    b.heading(
        "NVIDIA Corporation and Subsidiaries Notes to the Consolidated Financial Statements", 1
    )
    b.text(words(30, "n"), 1)
    b.heading(
        "NVIDIA Corporation and Subsidiaries Notes to the Consolidated Financial Statements "
        "(Continued)",
        2,
    )
    b.text(words(30, "m"), 2)
    chunks = build_chunks(b.d, _doc([33, 34]), PARAMS, count)
    first = chunks[0].text
    assert "Item 3" in first and "Item 4" in first  # tiny sections share a chunk
    assert sum(c.text.count("(Continued)") for c in chunks) == 0
    assert any(c.section_path == "Notes to the Consolidated Financial Statements" for c in chunks)


def test_page_spans_mark_where_each_source_page_starts():
    from memo_rag_lab.chunking import text_with_page_markers

    b = Builder(2)
    b.heading("Item 7. Management's Discussion and Analysis", 1)
    b.text("First page fact.", 1)
    b.text("Second page fact.", 2)
    (chunk,) = build_chunks(b.d, _doc([44, 45]), PARAMS, count)
    assert [p for _, p in chunk.page_spans] == [44, 45]
    marked = text_with_page_markers(chunk.text, chunk.page_spans)
    assert marked.index("[page 44]") < marked.index("First page fact.")
    assert marked.index("[page 45]") < marked.index("Second page fact.")
    assert marked.replace("[page 44]\n", "").replace("[page 45]\n", "") == chunk.text


def test_prose_packs_to_target_with_overlap():
    b = Builder(1)
    b.heading("Item 1A. Risk Factors", 1)
    for i in range(6):
        b.text(words(25, f"S{i}_"), 1)  # capitalised: sentences split before a capital
    chunks = build_chunks(b.d, _doc([12]), PARAMS, count)
    assert len(chunks) >= 2
    assert all(c.n_tokens <= PARAMS.max_tokens for c in chunks)
    # the second chunk opens with the tail sentence of the first
    tail = chunks[0].text.split(". ")[-1].strip()
    assert chunks[1].text.startswith(tail[:10])
