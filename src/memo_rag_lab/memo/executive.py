"""The MeMo Executive-Memory protocol: grounding, entity identification, answer seeking.

Follows the official structured multi-turn evaluation (``evaluation_pipeline/
structured_multi_turn/eval_*_trng_structured_multi_step.py`` in github.com/arunv3rma/MeMo, MIT,
commit a679d32): one grounding round whose sub-questions the memory model answers as a batch; up
to ``entity_turns`` Executive turns to pin the entity (confirmed, or out of budget / "exhaust":
take the rank-1 candidate; no candidate at all: skip answer seeking); up to ``answer_turns`` turns
to gather the answer, with an optional pivot to another candidate; then a final synthesis over
every memory answer that was not "I don't know". A sub-question that gets "I don't know"
``dead_end_threshold`` times is a dead end; a turn whose Executive output cannot be used is noted
in the history and consumes its turn, as in the official code.

The Executive is Sonnet through ``llm.py`` (route ``executive`` for the three phases; the final
answer uses ``executive_final``, which shares model and effort with the RAG answerer). It only
ever sees the memory model's text answers, never documents. Prompts: ``executive_prompts.py``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from memo_rag_lab.config import Config, load_pricing
from memo_rag_lab.llm import LLM, LLMResult, Usage, cost_usd
from memo_rag_lab.memo.executive_prompts import system_prompts
from memo_rag_lab.memo.memory import MemoryReply
from memo_rag_lab.schemas import FinalAnswer

PHASE_ROUTE = "executive"
FINAL_ROUTE = "executive_final"
Complexity = Literal["single-fact", "two-fact", "multi-fact"]


# --- structured outputs -----------------------------------------------------------------------


class Clue(BaseModel):
    text: str
    kind: Literal["entity_narrowing", "answer_carrying"]
    narrowing: Literal["high", "low"]


class GroundingQuestion(BaseModel):
    question: str
    clue_indices: list[int]
    purpose: str


class GroundingOut(BaseModel):
    clues: list[Clue]
    sub_questions: list[GroundingQuestion]


class KnownFact(BaseModel):
    fact: str
    entity: str


class Candidate(BaseModel):
    name: str
    rank: int
    supporting_clues: list[str]
    disqualifying_clues: list[str]
    confidence_note: str


class EntityEval(BaseModel):
    question: str
    answer_summary: str
    signal: Literal["confirms candidate", "new candidate", "eliminates candidate", "no signal"]
    affects_candidate: str | None


class EntityQuestion(BaseModel):
    question: str
    purpose: str
    targets_candidate: str | None
    complexity: Complexity
    is_simplification_of: str | None


class EntityOut(BaseModel):
    assessment: str
    new_memory_response_evaluation: list[EntityEval]
    known_facts: list[KnownFact]
    candidate_entities: list[Candidate]
    primary_candidate: str | None
    eliminated_candidates: list[str]
    ambiguous: bool
    entity_confirmed: bool
    confirmed_entity: str | None
    reasoning: str
    decision: Literal["continue", "exhaust"]
    sub_questions: list[EntityQuestion]


class AnswerEval(BaseModel):
    question: str
    answer_summary: str
    relevance: Literal[
        "high relevance", "medium relevance", "low relevance", "contradiction", "non-responsive"
    ]
    contradiction_detail: str | None


class Unknown(BaseModel):
    unknown: str
    previously_asked: bool
    is_dead_end: bool
    alternative_angle: str | None


class AnswerQuestion(BaseModel):
    question: str
    purpose: str
    uses_known_fact: str | None
    complexity: Complexity
    is_simplification_of: str | None


class AnswerOut(BaseModel):
    assessment: str
    entity_role: Literal["subject", "object", "intermediate"]
    answer_subject: str
    new_memory_response_evaluation: list[AnswerEval]
    known_facts: list[KnownFact]
    remaining_unknowns: list[Unknown]
    entity_pivot: str | None
    decision: Literal["continue", "answer"]
    reasoning: str
    sub_questions: list[AnswerQuestion]


# --- conversation state -----------------------------------------------------------------------


@dataclass
class Round:
    round: int
    phase: str  # grounding | entity | answer
    replies: list[MemoryReply] = field(default_factory=list)
    targets: dict[str, str | None] = field(default_factory=dict)  # entity phase: question -> name
    executive_note: str | None = None  # an Executive output that could not be used


def dead_ends(history: list[Round], threshold: int) -> list[str]:
    """Sub-questions that received "I don't know" at least ``threshold`` times."""
    fails: dict[str, int] = {}
    for rnd in history:
        for r in rnd.replies:
            if r.idk:
                fails[r.question] = fails.get(r.question, 0) + 1
    return [q for q, n in fails.items() if n >= threshold]


def candidate_idk_streaks(history: list[Round]) -> dict[str, int]:
    """Per candidate: entity-phase questions targeting it that got "I don't know"."""
    counts: dict[str, int] = {}
    for rnd in history:
        if rnd.phase != "entity":
            continue
        for r in rnd.replies:
            target = rnd.targets.get(r.question)
            if target and r.idk:
                counts[target] = counts.get(target, 0) + 1
    return counts


def pick_best(candidates: list[Candidate]) -> tuple[str | None, bool]:
    """The rank-1 candidate's name, and whether several share rank 1."""
    if not candidates:
        return None, False
    ranked = sorted(candidates, key=lambda c: c.rank)
    return ranked[0].name, sum(c.rank == ranked[0].rank for c in candidates) > 1


def render_history(history: list[Round]) -> str:
    lines = []
    for i, rnd in enumerate(history):
        latest = " (most recent)" if i == len(history) - 1 else ""
        lines.append(f"--- Round {rnd.round} ({rnd.phase}){latest} ---")
        if rnd.executive_note:
            lines.append(
                f"  [NOTE: the Executive output for this round was unusable: {rnd.executive_note}]"
            )
        for r in rnd.replies:
            shown = "I DON'T KNOW" if r.idk else r.answer
            lines.append(f"  Q: {r.question}")
            lines.append(f"  A: {shown}")
        lines.append("")
    return "\n".join(lines).strip()


def render_facts(facts: list[KnownFact]) -> str:
    grouped: dict[str, list[str]] = {}
    for f in facts:
        grouped.setdefault(f.entity or "unknown", []).append(f.fact)
    return "\n".join(
        f"  [{entity}]:\n" + "\n".join(f"    - {x}" for x in items)
        for entity, items in grouped.items()
    )


def render_candidates(candidates: list[Candidate]) -> str:
    return "\n".join(
        f"  - [{c.rank}] {c.name} - {c.confidence_note}"
        for c in sorted(candidates, key=lambda c: c.rank)
    )


def _turns_line(remaining: int, forced: str) -> str:
    if remaining <= 1:
        return (
            f"IMPORTANT: You have {remaining} turn(s) remaining in this phase. If 0 remain, "
            f'you MUST set decision to "{forced}".'
        )
    return f"You have {remaining} turn(s) remaining in this phase."


def grounding_message(question: str) -> str:
    return f"Question: {question}"


def entity_message(
    question: str,
    history: list[Round],
    facts: list[KnownFact],
    candidates: list[Candidate],
    remaining: int,
    first_turn: bool,
    threshold: int,
) -> str:
    parts = [_turns_line(remaining, "exhaust")]
    if facts:
        parts.append(
            "KNOWN FACTS (grouped by entity; facts under one entity must be consistent):\n"
            + render_facts(facts)
        )
    if candidates:
        parts.append(
            "CURRENT CANDIDATE ENTITIES (ranked by your prior assessment; update them "
            "with the new evidence):\n" + render_candidates(candidates)
        )
    elif first_turn:
        parts.append(
            "CURRENT CANDIDATE ENTITIES: none yet. This is the first entity turn: before building "
            "the list, scan every answer in the history (especially round 0) for named companies, "
            "segments, products, customers, instruments, events and documents, and entities "
            "implied by such names. List them as provisional candidates, ranked by how many "
            "clues of the original question each appears to satisfy."
        )
    ends = dead_ends(history, threshold)
    if ends:
        parts.append(
            f'DEAD ENDS (got "I DON\'T KNOW" {threshold}+ times; do not ask these again '
            "or close rewordings of them):\n" + "\n".join(f"  - {q}" for q in ends)
        )
    streaks = candidate_idk_streaks(history)
    if streaks:
        parts.append(
            "CANDIDATE IDK STREAKS (questions targeting each candidate that got I DON'T "
            "KNOW; apply the decay rule of Step 2):\n"
            + "\n".join(f"  - {k}: {v}" for k, v in sorted(streaks.items(), key=lambda x: -x[1]))
        )
    parts.append(f"Original question:\n{question}")
    parts.append(f"Conversation history (all rounds so far):\n{render_history(history)}")
    return "\n\n---\n\n".join(parts)


def answer_message(
    question: str,
    history: list[Round],
    facts: list[KnownFact],
    candidates: list[Candidate],
    entity: str,
    confirmed: bool,
    remaining: int,
    threshold: int,
) -> str:
    if confirmed:
        pre = (
            f"The entity this question is about is confirmed as: {entity}\nEvery sub-question "
            "must name it (with its fiscal period) directly."
        )
    else:
        pre = (
            f"Entity identification did not reach full confidence. The best candidate is: "
            f"{entity}\nTreat it as a working hypothesis and name it in every sub-question. If "
            "questions about it keep returning I DON'T KNOW, consider entity_pivot to an "
            "alternative candidate."
        )
    parts = [_turns_line(remaining, "answer"), pre]
    if facts:
        parts.append(
            "KNOWN FACTS (grouped by entity; check they are consistent before asking "
            "more):\n" + render_facts(facts)
        )
    if candidates:
        parts.append(
            "ALTERNATIVE CANDIDATES (for a pivot if the current entity fails):\n"
            + render_candidates(candidates)
        )
    ends = dead_ends(history, threshold)
    if ends:
        parts.append(
            f'DEAD ENDS (got "I DON\'T KNOW" {threshold}+ times; do not ask these '
            "again):\n" + "\n".join(f"  - {q}" for q in ends)
        )
    parts.append(f"Original question:\n{question}")
    parts.append(
        f"Conversation history (all rounds, most recent marked):\n{render_history(history)}"
    )
    return "\n\n---\n\n".join(parts)


def final_message(
    question: str, answered: list[MemoryReply], facts: list[KnownFact], entities: list[str]
) -> str:
    parts = [f"Question: {question}"]
    if facts:
        parts.append(
            "Established facts (grouped by entity; anchor your reasoning to these):\n"
            + render_facts(facts)
        )
    if entities:
        parts.append(
            "Identified entities (weight answers about these more highly):\n"
            + "\n".join(f"  - {e}" for e in entities)
        )
    pairs = "\n\n".join(f"Q: {r.question}\nA: {r.answer}" for r in answered) or "(none)"
    parts.append(
        "Question-answer pairs retrieved from the memory model across all rounds:\n" + pairs
    )
    return "\n\n".join(parts)


# --- the Executive ------------------------------------------------------------------------------


def call_info(r: LLMResult, step: str, turn: int) -> dict[str, Any]:
    return {
        "step": step,
        "turn": turn,
        "route": r.route,
        "ok": r.ok,
        "stop_reason": r.stop_reason,
        "parse_error": r.parse_error,
        "refusal_category": r.refusal_category,
        "model": r.model,
        "served_model": r.served_model,
        "fallback_used": r.fallback_used,
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "cache_read_tokens": r.usage.cache_read_tokens,
        "cache_write_tokens": r.usage.cache_write_tokens,
        "cost_usd": r.cost_usd,
        "wall_s": round(r.wall_s, 3),
    }


class Executive:
    """Sonnet calls for each protocol step; returns (parsed output or None, call record)."""

    def __init__(self, llm: LLM, cfg: Config):
        self.llm, self.pcfg = llm, cfg.memo_protocol
        self.systems = system_prompts(self.pcfg.max_sub_questions)

    def _call(self, phase: str, route: str, user: str, schema: type[BaseModel], qid, turn: int):
        system = [
            {"type": "text", "text": self.systems[phase], "cache_control": {"type": "ephemeral"}}
        ]
        r = self.llm.call(
            route,
            [{"role": "user", "content": user}],
            system=system,
            output_format=schema,
            run_system="memo",
            stage="query",
            step=f"executive_{phase}",
            question_id=qid,
            log_fields={"turn": turn},
        )
        info = call_info(r, phase, turn)
        if not r.ok:
            info["unusable_output"] = (r.text or "")[:2000]
        return (r.parsed if r.ok else None), info

    def ground(self, question: str, qid=None):
        return self._call(
            "grounding", PHASE_ROUTE, grounding_message(question), GroundingOut, qid, 0
        )

    def pin(self, question, history, facts, candidates, remaining, first_turn, qid, turn):
        msg = entity_message(
            question,
            history,
            facts,
            candidates,
            remaining,
            first_turn,
            self.pcfg.dead_end_threshold,
        )
        return self._call("entity", PHASE_ROUTE, msg, EntityOut, qid, turn)

    def seek(self, question, history, facts, candidates, entity, confirmed, remaining, qid, turn):
        msg = answer_message(
            question,
            history,
            facts,
            candidates,
            entity,
            confirmed,
            remaining,
            self.pcfg.dead_end_threshold,
        )
        return self._call("answer", PHASE_ROUTE, msg, AnswerOut, qid, turn)

    def final(self, question, answered, facts, entities, qid=None):
        return self._call(
            "final",
            FINAL_ROUTE,
            final_message(question, answered, facts, entities),
            FinalAnswer,
            qid,
            -1,
        )


class Memory(Protocol):
    def ask(self, questions: list[str], temperature: float) -> tuple[list[MemoryReply], dict]: ...


# --- the protocol -------------------------------------------------------------------------------


def _dedupe(questions: list[str], cap: int) -> list[str]:
    seen, out = set(), []
    for q in questions:
        key = " ".join(q.split()).lower()
        if q.strip() and key not in seen:
            seen.add(key)
            out.append(q.strip())
    return out[:cap]


def _unusable(info: dict) -> str:
    reason = info.get("parse_error") or info.get("stop_reason") or "unknown"
    text = (info.get("unusable_output") or "").strip()
    return f"{reason}" + (f"; raw output: {text[:1500]}" if text else "")


def run_protocol(
    question: str,
    executive: Executive,
    memory: Memory,
    cfg: Config,
    question_id: str | None = None,
    telemetry=None,
) -> dict[str, Any]:
    """Answer one question with the three-stage protocol. Returns a JSON-ready record."""
    pc = cfg.memo_protocol
    t0 = time.perf_counter()
    history: list[Round] = []
    calls: list[dict] = []
    facts: list[KnownFact] = []
    cands: list[Candidate] = []
    trace: dict[str, Any] = {"grounding": None, "entity": [], "answer": []}
    memory_s = 0.0

    def ask(
        questions: list[str],
        temperature: float,
        phase: str,
        turn: int,
        targets: dict[str, str | None] | None = None,
    ) -> dict:
        nonlocal memory_s
        qs = _dedupe(questions, pc.max_sub_questions)
        replies, stats = memory.ask(qs, temperature) if qs else ([], {"wall_s": 0.0})
        memory_s += stats.get("wall_s", 0.0)
        history.append(Round(len(history), phase, replies, targets or {}))
        if telemetry is not None:
            telemetry.log(
                system="memo",
                stage="query",
                step="memory",
                question_id=question_id,
                phase=phase,
                turn=turn,
                temperature=temperature,
                **{k: v for k, v in stats.items() if k != "lengths"},
            )
        return {
            "temperature": temperature,
            "memory_wall_s": stats.get("wall_s"),
            "memory_new_tokens": stats.get("new_tokens"),
            "qa": [
                {"question": r.question, "answer": r.answer, "idk": r.idk, "tokens": r.tokens}
                for r in replies
            ],
        }

    def result(answer: FinalAnswer | None, error: str | None, confirmed, was_confirmed) -> dict:
        final = calls[-1] if calls and calls[-1]["step"] == "final" else None
        replies = [r for rnd in history for r in rnd.replies]
        rec = {
            "question_id": question_id,
            "question": question,
            "answer": answer.answer if answer else None,
            "abstained": answer.abstained if answer else None,
            "ok": answer is not None and error is None,
            "error": error,
            "confirmed_entity": confirmed,
            "entity_was_confirmed": was_confirmed,
            "turns": {
                "grounding": 1,
                "entity": sum(c["step"] == "entity" for c in calls),
                "answer": sum(c["step"] == "answer" for c in calls),
            },
            "memory_questions": len(replies),
            "memory_idk": sum(r.idk for r in replies),
            "executive_calls": len(calls),
            "model": final["model"] if final else None,
            "served_model": final["served_model"] if final else None,
            "stop_reason": final["stop_reason"] if final else None,
            "refusal_category": final["refusal_category"] if final else None,
            "fallback_used": any(c["fallback_used"] for c in calls),
            "input_tokens": sum(c["input_tokens"] for c in calls),
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "cache_read_tokens": sum(c["cache_read_tokens"] for c in calls),
            "cache_write_tokens": sum(c["cache_write_tokens"] for c in calls),
            "cost_usd": round(sum(c["cost_usd"] or 0.0 for c in calls), 6),
            "executive_s": round(sum(c["wall_s"] for c in calls), 3),
            "memory_s": round(memory_s, 3),
            "total_s": round(time.perf_counter() - t0, 3),
            "final_known_facts": [f.model_dump() for f in facts],
            "calls": calls,
            "trace": trace,
        }
        return rec

    # Stage 1: grounding (one Executive turn, sub-questions answered as one batch)
    g, info = executive.ground(question, question_id)
    calls.append(info)
    if g is None or not g.sub_questions:
        return result(
            None,
            f"grounding failed: {_unusable(info)}"
            if g is None
            else "grounding produced no sub-questions",
            None,
            False,
        )
    trace["grounding"] = {
        "clues": [c.model_dump() for c in g.clues],
        **ask(
            [s.question for s in g.sub_questions], pc.memory_temperature_grounding, "grounding", 0
        ),
    }

    # Stage 2: entity identification
    confirmed: str | None = None
    was_confirmed = False
    for turn in range(1, pc.entity_turns + 1):
        e, info = executive.pin(
            question, history, facts, cands, pc.entity_turns - turn, turn == 1, question_id, turn
        )
        calls.append(info)
        if e is None:
            history.append(Round(len(history), "entity", executive_note=_unusable(info)))
            trace["entity"].append({"turn": turn, "error": _unusable(info)})
            continue
        facts, cands = e.known_facts, e.candidate_entities
        meta = {"turn": turn, **e.model_dump()}
        if e.entity_confirmed and e.confirmed_entity:
            confirmed, was_confirmed = e.confirmed_entity, True
            trace["entity"].append(meta)
            break
        if e.decision == "exhaust" or not e.sub_questions:
            confirmed, _ = pick_best(cands)
            meta["decision"] = "exhaust"
            trace["entity"].append(meta)
            break
        meta.update(
            ask(
                [s.question for s in e.sub_questions],
                pc.memory_temperature_entity,
                "entity",
                turn,
                {s.question.strip(): s.targets_candidate for s in e.sub_questions},
            )
        )
        trace["entity"].append(meta)
    else:
        confirmed, _ = pick_best(cands)

    # Stage 3: answer seeking (skipped when no candidate was found at all)
    if confirmed is not None:
        for turn in range(1, pc.answer_turns + 1):
            a, info = executive.seek(
                question,
                history,
                facts,
                cands,
                confirmed,
                was_confirmed,
                pc.answer_turns - turn,
                question_id,
                turn,
            )
            calls.append(info)
            if a is None:
                history.append(Round(len(history), "answer", executive_note=_unusable(info)))
                trace["answer"].append({"turn": turn, "error": _unusable(info)})
                continue
            facts = a.known_facts
            if a.entity_pivot and a.entity_pivot != confirmed:
                confirmed, was_confirmed = a.entity_pivot, False
            meta = {"turn": turn, "entity": confirmed, **a.model_dump()}
            if a.decision == "answer" or not a.sub_questions:
                if a.decision != "answer":
                    meta["decision"] = "answer"
                    meta["reasoning"] += " (no new sub-questions; forcing the answer)"
                trace["answer"].append(meta)
                break
            meta.update(
                ask(
                    [s.question for s in a.sub_questions],
                    pc.memory_temperature_answer,
                    "answer",
                    turn,
                )
            )
            trace["answer"].append(meta)

    # Final synthesis over every memory answer that was not "I don't know"
    answered = [r for rnd in history for r in rnd.replies if not r.idk]
    f, info = executive.final(
        question, answered, facts, [confirmed] if confirmed else [], question_id
    )
    calls.append(info)
    error = None if f is not None else f"final answer failed: {_unusable(info)}"
    return result(f, error, confirmed, was_confirmed)


# --- cost estimate (dry run) ---------------------------------------------------------------------


@dataclass
class EstimateAssumptions:
    """Per-question call shapes, measured on the 9 base dev questions (2026-12-03,
    ``memo-answer-20261203-032316``: $0.048/question; mean output tokens incl. thinking)."""

    chars_per_token: float = 3.1
    entity_calls: float = 1.0  # every dev question named its entity: confirmed on the first turn
    answer_calls: float = 1.8
    grounding_out: int = 700
    phase_out: int = 1000  # entity ~770, answer ~1,090
    final_out: int = 150
    history_chars_per_round: int = 2500  # ~10 short Q/A pairs
    question_chars: int = 300


def _schema_tokens(schema: type[BaseModel]) -> float:
    import anthropic

    return 400 + len(json.dumps(anthropic.transform_schema(schema))) / 2.35


def estimate_question_cost(cfg: Config, a: EstimateAssumptions | None = None) -> dict[str, Any]:
    """Expected, heavy (every turn budget used) and ceiling (every call at max_tokens) cost."""
    a = a or EstimateAssumptions()
    pc, pricing = cfg.memo_protocol, load_pricing()
    systems = system_prompts(pc.max_sub_questions)
    sys_tok = {k: len(v) / a.chars_per_token for k, v in systems.items()}
    schema = {
        "grounding": _schema_tokens(GroundingOut),
        "entity": _schema_tokens(EntityOut),
        "answer": _schema_tokens(AnswerOut),
        "final": _schema_tokens(FinalAnswer),
    }
    phase_route, final_route = cfg.route(PHASE_ROUTE), cfg.route(FINAL_ROUTE)

    def usd(route, inp: float, out: float) -> float:
        u = Usage(input_tokens=round(inp), output_tokens=round(out))
        return cost_usd(route.model, u, pricing) or 0.0

    def scenario(entity_calls: float, answer_calls: float, out_override: int | None) -> dict:
        q = a.question_chars / a.chars_per_token
        rows = []
        # grounding: question only
        rows.append(
            (
                "grounding",
                1,
                sys_tok["grounding"] + schema["grounding"] + q,
                out_override or a.grounding_out,
                phase_route,
            )
        )
        # each later turn sees the history so far (grounding round + one round per turn)
        for phase, n, start in (
            ("entity", entity_calls, 1),
            ("answer", answer_calls, 1 + entity_calls),
        ):
            hist = (start + n / 2) * a.history_chars_per_round / a.chars_per_token
            rows.append(
                (
                    phase,
                    n,
                    sys_tok[phase] + schema[phase] + q + hist + 400,
                    out_override or a.phase_out,
                    phase_route,
                )
            )
        total_rounds = 1 + entity_calls + answer_calls
        final_in = (
            sys_tok["final"]
            + schema["final"]
            + q
            + total_rounds * a.history_chars_per_round * 0.7 / a.chars_per_token
        )
        rows.append(("final", 1, final_in, out_override or a.final_out, final_route))
        cost = sum(n * usd(route, inp, out) for _, n, inp, out, route in rows)
        return {
            "calls": round(sum(n for _, n, *_ in rows), 1),
            "input_tokens": round(sum(n * inp for _, n, inp, *_ in rows)),
            "output_tokens": round(sum(n * out for _, n, _, out, _ in rows)),
            "cost_usd": cost,
        }

    max_out = phase_route.max_tokens or cfg.llm.default_max_tokens
    return {
        "expected": scenario(a.entity_calls, a.answer_calls, None),
        "heavy": scenario(pc.entity_turns, pc.answer_turns, None),
        "ceiling": scenario(pc.entity_turns, pc.answer_turns, max_out),
        "assumptions": asdict(a),
    }
