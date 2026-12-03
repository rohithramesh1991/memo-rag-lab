"""Shared data models: evaluation questions and their evidence.

The question schema follows CLAUDE.md. ``QuestionDraft`` is what the drafting model returns (no
id yet); ``Question`` is a reviewed, numbered entry in eval_questions.json or dev_questions.json.
Evidence pages are source-PDF page numbers (see memo_rag_lab.corpus).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["single_hop", "multi_hop", "fresh"]
# Both systems abstain with exactly this text, so the judge treats their abstentions alike.
ABSTAIN_TEXT = "Not found in the provided documents."
AnswerType = Literal["number", "date", "text", "list"]


class Evidence(BaseModel):
    doc_id: str = Field(description="doc_id of the document the quote comes from")
    page: int = Field(description="Source page number from the enclosing <page number=...> tag")
    quote: str = Field(
        description="Text copied exactly from that page, character for character: a sentence "
        "or clause of 5-40 words, or one complete table row"
    )


class RequiredFact(BaseModel):
    fact: str = Field(description="One atomic fact needed for the answer, stated plainly")
    evidence: Evidence


class QuestionDraft(BaseModel):
    category: Category
    question: str = Field(description="Self-contained: names the company and the fiscal period")
    gold_answer: str = Field(description="Concise answer with units and scale as reported")
    answer_type: AnswerType
    required_facts: list[RequiredFact]
    requires_base_corpus: bool = Field(
        description="Only for fresh questions: true if a base-corpus fact is also needed"
    )


class DraftBatch(BaseModel):
    questions: list[QuestionDraft]


class FinalAnswer(BaseModel):
    """A system's answer to an eval question (RAG answerer; MeMo Executive's final answer)."""

    answer: str = Field(
        description="Direct answer first, then brief support. For RAG, every fact carries an "
        "inline [doc_id p.N] citation. When abstaining, exactly: Not found in the provided "
        "documents."
    )
    abstained: bool = Field(description="True only when the answer cannot be given at all")


class Question(QuestionDraft):
    id: str
    draft_id: str | None = None  # provenance: the candidate it was selected from
