"""results/dashboard.html: a self-contained interactive dashboard (charts and a question explorer).

Built from results/report_data.json, the eval questions, the pre- and post-update runs' answers
and judgments, and the update runs' stage timings. Everything is embedded as JSON in one HTML
file that loads nothing from the network, so it opens from a file:// URL or any static host.

Chunk text is not embedded (it is never written to answers.jsonl): RAG answers show which
documents and pages were retrieved, not the retrieved text. MeMo answers carry a compact
Executive-memory trace: each turn's assessment, sub-questions, memory replies and known facts.
"""

from __future__ import annotations

import json
from pathlib import Path

from memo_rag_lab.config import Config
from memo_rag_lab.evaluation.questions import load_questions
from memo_rag_lab.report import data as D

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
PLACEHOLDER = "__DASHBOARD_DATA__"


def _none(v):
    return None if v in (None, "None", "") else v


def compact_trace(trace: dict | None) -> list[dict]:
    """The Executive-memory conversation as steps: stage, turn, Executive note, decision,
    memory question-and-answer pairs, contradictions the Executive noticed, known facts."""
    if not trace:
        return []

    def qa(step: dict) -> list[list[str]]:
        return [[x.get("question", ""), x.get("answer", "")] for x in step.get("qa", [])]

    steps = []
    g = trace.get("grounding") or {}
    if g:
        steps.append(
            {
                "stage": "grounding",
                "turn": 0,
                "note": "Split the question into small sub-questions for the memory model.",
                "qa": qa(g),
            }
        )
    for e in trace.get("entity") or []:
        steps.append(
            {
                "stage": "entity",
                "turn": int(e.get("turn") or 0),
                "note": _none(e.get("reasoning")) or _none(e.get("assessment")),
                "decision": _none(e.get("decision")),
                "entity": _none(e.get("confirmed_entity")) or _none(e.get("primary_candidate")),
                "qa": qa(e),
                "facts": [f.get("fact", "") for f in e.get("known_facts", [])],
            }
        )
    for a in trace.get("answer") or []:
        steps.append(
            {
                "stage": "answer",
                "turn": int(a.get("turn") or 0),
                "note": _none(a.get("assessment")),
                "reasoning": _none(a.get("reasoning")),
                "decision": _none(a.get("decision")),
                "qa": qa(a),
                "facts": [f.get("fact", "") for f in a.get("known_facts", [])],
                "contradictions": [
                    x["contradiction_detail"]
                    for x in a.get("new_memory_response_evaluation", [])
                    if _none(x.get("contradiction_detail"))
                ],
            }
        )
    return steps


def _round(v, n):
    return None if v is None else round(v, n)


def answer_view(a: dict, j: dict | None, q, update_doc: str) -> dict:
    j = j or {}
    v = {
        "answer": a.get("answer") or a.get("error") or "",
        "ok": bool(a.get("ok")),
        "outcome": D.outcome(j) if j else ("failed" if not a.get("ok") else "partial"),
        "abstained": bool(a.get("abstained")),
        "latency_s": _round(a.get("latency_s"), 2),
        "cost_usd": _round(a.get("cost_usd"), 5),
        "served_model": a.get("served_model"),
        "fallback_used": bool(a.get("fallback_used")),
        "correctness": _round(j.get("correctness"), 3),
        "correct": j.get("correct"),
        "hallucinated": j.get("hallucinated"),
        "hallucinated_v1": j.get("hallucinated_v1"),
        "fact_recall": _round(j.get("fact_recall"), 3),
        "numeric_match": j.get("numeric_match"),
        "faithfulness": _round(j.get("faithfulness"), 3),
        "correctness_reason": j.get("correctness_reason"),
        "facts": [
            {"verdict": f.get("verdict"), "reason": f.get("reason")}
            for f in sorted(j.get("facts") or [], key=lambda f: f.get("fact", 0))
        ],
        "contradictions": [
            x.get("reason")
            for x in j.get("hallucination_verdicts") or []
            if x.get("verdict") == "no"
        ],
    }
    if a["system"] == "rag":
        gold = [(f.evidence.doc_id, f.evidence.page) for f in q.required_facts]
        v["retrieved"] = [
            {
                "doc_id": h["doc_id"],
                "pages": h.get("pages", []),
                "rerank": _round(h.get("rerank_score"), 4),
                "fused_rank": h.get("fused_rank"),
                "gold": any(
                    d == h["doc_id"] and any(abs(p - page) <= 1 for p in h.get("pages", []))
                    for d, page in gold
                ),
                "new": h["doc_id"] == update_doc,
            }
            for h in a.get("retrieved", [])
        ]
        v["citations"] = a.get("citations", [])
        v["invalid_citations"] = a.get("invalid_citations", [])
        v["retrieval_s"] = _round(sum((a.get("retrieval_ms") or {}).values()) / 1000, 3)
        v["generation_s"] = _round(a.get("generation_s"), 2)
    if a["system"] == "memo":
        v["trace"] = compact_trace(a.get("trace"))
        v["turns"] = a.get("turns")
        v["memory_questions"] = a.get("memory_questions")
        v["executive_s"] = _round(a.get("executive_s"), 2)
        v["memory_s"] = _round(a.get("memory_s"), 2)
        v["confirmed_entity"] = a.get("confirmed_entity")
    return v


def build(cfg: Config, results: Path) -> dict:
    runs = cfg.paths.resolve("runs")
    report = json.loads((results / "report_data.json").read_text(encoding="utf-8"))
    questions = load_questions([cfg.paths.resolve("eval_questions")])
    by_id = {q.id: q for q in questions}
    update_doc = cfg.memo_update.doc_id

    answers: dict[str, dict] = {}
    for phase, run_id in (
        ("pre", report["runs"]["eval_pre"]),
        ("post", report["runs"]["eval_post"]),
    ):
        run = D.load_eval_run(runs, run_id)
        judged = {(j["system"], j["question_id"]): j for j in run.judgments}
        answers[phase] = {}
        for s in run.systems:
            answers[phase][s] = {
                a["question_id"]: answer_view(
                    a, judged.get((s, a["question_id"])), by_id[a["question_id"]], update_doc
                )
                for a in run.answers_of(s)
                if a["question_id"] in by_id
            }

    rag_up = D.one(D.events(runs, cfg.report.rag_update), "total")
    memo_up = D.one(D.events(runs, cfg.report.memo_update), "total")
    stages = {
        "rag": [
            ["Parse the PDF (Docling)", rag_up["parse_s"]],
            ["Chunk", rag_up["chunk_s"]],
            ["Write chunk contexts (Haiku)", rag_up["contextualize_s"]],
            ["Embed and index", rag_up["index_s"]],
        ],
        "memo": [
            ["Parse the PDF (Docling)", memo_up["parse_s"]],
            ["Chunk", memo_up["chunk_s"]],
            ["Synthesize QA pairs, steps 1-4 (Haiku)", memo_up["steps1-4_s"]],
            ["Cross-document pairs, step 5 (Sonnet)", memo_up["step5_s"]],
            ["Assemble training data", memo_up["assemble_s"]],
            ["Continue training (QLoRA)", memo_up["train_s"]],
        ],
    }
    return {
        "report": report,
        "update_stages": stages,
        "update_doc": update_doc,
        "questions": [
            {
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "gold_answer": q.gold_answer,
                "answer_type": q.answer_type,
                "requires_base_corpus": q.requires_base_corpus,
                "facts": [
                    {
                        "fact": f.fact,
                        "doc_id": f.evidence.doc_id,
                        "page": f.evidence.page,
                        "quote": f.evidence.quote,
                    }
                    for f in q.required_facts
                ],
            }
            for q in questions
        ],
        "answers": answers,
    }


def render(payload: dict) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"{TEMPLATE.name} must contain {PLACEHOLDER} exactly once")
    # Inside <script type="application/json">, only "</" can end the element early.
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return template.replace(PLACEHOLDER, blob)


def write(cfg: Config, results: Path) -> Path:
    out = results / "dashboard.html"
    out.write_text(render(build(cfg, results)), encoding="utf-8")
    return out
