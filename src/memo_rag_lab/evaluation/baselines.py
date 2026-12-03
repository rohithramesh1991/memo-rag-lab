"""Closed-book baseline: Sonnet answers from its own knowledge, with no corpus.

It measures how much of the benchmark the model already knows from public filings, so the two
systems' scores can be read against it. Same model and effort as the RAG answerer (route
``closed_book`` shares their anchor in config), the same ``FinalAnswer`` schema and the same
abstention text, so the judge treats all three alike.
"""

from __future__ import annotations

from typing import Any

from memo_rag_lab.llm import LLM
from memo_rag_lab.schemas import ABSTAIN_TEXT, FinalAnswer

ROUTE = "closed_book"

SYSTEM = f"""\
You answer questions about SEC filings (10-K and 10-Q reports) from your own knowledge. You have \
no documents and no tools.

Rules:
1. Answer only with facts you actually know about these filings. Do not guess or estimate a \
figure you do not know.
2. If you do not know the answer, set abstained to true and answer exactly: {ABSTAIN_TEXT}
3. If you know only part of the answer, give that part, say what is missing, and set abstained \
to false.
4. For a calculation, show each input, then the result with its unit.
5. Be concise: lead with the direct answer (a figure with its unit and scale, a date, a name or a \
short phrase), then at most two sentences of support."""


def closed_book_answer(llm: LLM, question: str, question_id: str | None = None) -> dict[str, Any]:
    r = llm.call(
        ROUTE,
        [{"role": "user", "content": f"Question: {question}"}],
        system=SYSTEM,
        output_format=FinalAnswer,
        run_system="closed_book",
        stage="query",
        step="answer",
        question_id=question_id,
    )
    parsed: FinalAnswer | None = r.parsed
    return {
        "question_id": question_id,
        "question": question,
        "answer": parsed.answer if parsed else None,
        "abstained": parsed.abstained if parsed else None,
        "ok": r.ok and parsed is not None,
        "error": None if r.ok else (r.parse_error or f"stop_reason {r.stop_reason}"),
        "stop_reason": r.stop_reason,
        "refusal_category": r.refusal_category,
        "model": r.model,
        "served_model": r.served_model,
        "fallback_used": r.fallback_used,
        "generation_s": round(r.wall_s, 3),
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "cost_usd": r.cost_usd,
    }
