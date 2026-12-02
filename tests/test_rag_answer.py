from memo_rag_lab.rag.answer import build_messages, parse_citations
from memo_rag_lab.rag.retrieve import Hit


def _hit(doc_id="nvda-10k-fy2026-financials", pages=(67, 68)):
    return Hit(
        chunk_id=f"{doc_id}-c0001",
        doc_id=doc_id,
        company="NVIDIA Corporation",
        fiscal_period="FY2026",
        section_path="Note 9",
        pages=list(pages),
        is_table=False,
        text="Warranty liability was $2,807 million.\n\nInventories rose.",
        context="SECRET HAIKU CONTEXT",
        fused_rank=1,
        fused_score=0.5,
        page_spans=[(0, 67), (40, 68)],
    )


def test_prompt_shows_page_markers_but_not_the_search_context():
    (msg,) = build_messages("What was the warranty liability?", [_hit()])
    content = msg["content"]
    assert "[page 67]\nWarranty liability" in content and "[page 68]\nInventories" in content
    assert "SECRET HAIKU CONTEXT" not in content
    assert content.rstrip().endswith("Question: What was the warranty liability?")


def test_citations_are_parsed():
    text = "$2,807 million [nvda-10k-fy2026-financials p.67]; see [amd-10k-fy2025-business p 12]."
    assert parse_citations(text) == [
        ("nvda-10k-fy2026-financials", 67),
        ("amd-10k-fy2025-business", 12),
    ]
