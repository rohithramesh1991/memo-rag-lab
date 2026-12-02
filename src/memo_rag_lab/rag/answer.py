"""System A answering: Sonnet answers from the top reranked chunks, citing pages, or abstains.

The answerer sees only the retrieved chunk texts and their metadata (doc_id, company, fiscal
period, section), with a ``[page N]`` line wherever a source page begins. It does not see the
Haiku contexts used for search, so answers rest on filing text rather than generated summaries.
It returns a structured ``FinalAnswer``; citations are then checked against the pages it was
shown, and any citation outside them is recorded as invalid.
"""

from __future__ import annotations

import re
from typing import Any

from memo_rag_lab.chunking import text_with_page_markers
from memo_rag_lab.config import Config, load_pricing
from memo_rag_lab.llm import LLM, Usage, cost_usd
from memo_rag_lab.rag.retrieve import Hit, Retrieval
from memo_rag_lab.schemas import FinalAnswer

ROUTE = "rag_answer"
ABSTAIN_TEXT = "Not found in the provided documents."
_CITATION = re.compile(r"\[([a-z0-9][a-z0-9-]*?)\s+p\.?\s*(\d+)\]")

SYSTEM = """\
You answer questions about SEC filings (10-K and 10-Q reports) using only the excerpts provided \
with each question.

Rules:
1. Use only the excerpts. Do not use outside knowledge, even when you know the answer.
2. Cite every fact you use as [doc_id p.N], where doc_id is the excerpt's doc_id and N is the \
number in the nearest [page N] line above that fact in the excerpt. Put the citation right after \
the sentence or figure it supports.
3. If the excerpts do not contain what is needed to answer, set abstained to true and answer \
exactly: Not found in the provided documents.
4. If the excerpts support only part of the answer, give that part with citations, say what is \
missing, and set abstained to false.
5. For a calculation, show each input with its citation, then the result with its unit.
6. Be concise: lead with the direct answer (a figure with its unit and scale, a date, a name or a \
short phrase), then at most two sentences of support."""


def render_excerpts(hits: list[Hit]) -> str:
    blocks = []
    for rank, h in enumerate(hits, start=1):
        attrs = (
            f'rank="{rank}" doc_id="{h.doc_id}" company="{h.company}" '
            f'fiscal_period="{h.fiscal_period}" section="{h.section_path}"'
        )
        body = text_with_page_markers(h.text, h.page_spans)
        blocks.append(f"<excerpt {attrs}>\n{body}\n</excerpt>")
    return "<excerpts>\n" + "\n".join(blocks) + "\n</excerpts>"


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    content = f"{render_excerpts(hits)}\n\nQuestion: {question}"
    return [{"role": "user", "content": content}]


def parse_citations(text: str) -> list[tuple[str, int]]:
    return [(d, int(p)) for d, p in _CITATION.findall(text or "")]


def answer_question(
    llm: LLM, question: str, retrieval: Retrieval, question_id: str | None = None
) -> dict[str, Any]:
    hits = retrieval.top
    r = llm.call(
        ROUTE,
        build_messages(question, hits),
        system=SYSTEM,
        output_format=FinalAnswer,
        run_system="rag",
        stage="query",
        step="answer",
        question_id=question_id,
    )
    parsed: FinalAnswer | None = r.parsed
    citations = parse_citations(parsed.answer) if parsed else []
    shown = {(h.doc_id, p) for h in hits for p in h.pages}
    return {
        "question_id": question_id,
        "question": question,
        "answer": parsed.answer if parsed else None,
        "abstained": parsed.abstained if parsed else None,
        "ok": r.ok and parsed is not None,
        "stop_reason": r.stop_reason,
        "refusal_category": r.refusal_category,
        "parse_error": r.parse_error,
        "model": r.model,
        "served_model": r.served_model,
        "fallback_used": r.fallback_used,
        "citations": [f"{d} p.{p}" for d, p in citations],
        "invalid_citations": [f"{d} p.{p}" for d, p in citations if (d, p) not in shown],
        "retrieved": [
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "pages": h.pages,
                "fused_rank": h.fused_rank,
                "rerank_score": round(h.rerank_score or 0.0, 4),
            }
            for h in hits
        ],
        "fused_chunk_ids": [h.chunk_id for h in retrieval.fused],
        "retrieval_ms": retrieval.timings_ms,
        "generation_s": round(r.wall_s, 3),
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "cost_usd": r.cost_usd,
    }


def estimate_cost(
    prompts_chars: list[int], cfg: Config, chars_per_token: float, output_tokens: int
) -> tuple[int, float, float]:
    """(input tokens, expected cost, ceiling cost) for answering prompts of the given sizes."""
    import json

    import anthropic

    route = cfg.route(ROUTE)
    pricing = load_pricing()
    max_tokens = route.max_tokens or cfg.llm.default_max_tokens
    schema_tokens = 400 + len(json.dumps(anthropic.transform_schema(FinalAnswer))) / 2.35
    sys_tokens = len(SYSTEM) / chars_per_token
    inputs = [round(c / chars_per_token + sys_tokens + schema_tokens) for c in prompts_chars]

    def usd(inp: int, out: int) -> float:
        return cost_usd(route.model, Usage(input_tokens=inp, output_tokens=out), pricing) or 0.0

    expected = sum(usd(i, output_tokens) for i in inputs)
    ceiling = sum(usd(i, max_tokens) for i in inputs)
    return sum(inputs), expected, ceiling
