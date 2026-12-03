"""Offline tests of the Executive-Memory protocol: scripted Executive and memory, no API, no GPU."""

import json
from types import SimpleNamespace as NS

import pytest

from memo_rag_lab.config import load_config
from memo_rag_lab.llm import LLM
from memo_rag_lab.memo.executive import (
    AnswerOut,
    Candidate,
    EntityOut,
    Executive,
    GroundingOut,
    KnownFact,
    Round,
    answer_message,
    candidate_idk_streaks,
    dead_ends,
    entity_message,
    estimate_question_cost,
    final_message,
    pick_best,
    render_history,
    run_protocol,
)
from memo_rag_lab.memo.memory import MemoryReply
from memo_rag_lab.schemas import ABSTAIN_TEXT, FinalAnswer

CFG = load_config()
Q = "What was NVIDIA Corporation's product warranty liability in fiscal year 2026?"


# --- builders ---------------------------------------------------------------------------------


def grounding(*questions):
    return GroundingOut.model_validate(
        {
            "clues": [
                {"text": "warranty liability", "kind": "answer_carrying", "narrowing": "low"}
            ],
            "sub_questions": [
                {"question": q, "clue_indices": [0], "purpose": "p"} for q in questions
            ],
        }
    )


def cand(name, rank):
    return {
        "name": name,
        "rank": rank,
        "supporting_clues": [],
        "disqualifying_clues": [],
        "confidence_note": "n",
    }


def entity(confirmed=None, decision="continue", subs=(), cands=(), facts=()):
    return EntityOut.model_validate(
        {
            "assessment": "a",
            "new_memory_response_evaluation": [],
            "known_facts": [{"fact": f, "entity": "NVIDIA"} for f in facts],
            "candidate_entities": list(cands),
            "primary_candidate": None,
            "eliminated_candidates": [],
            "ambiguous": False,
            "entity_confirmed": confirmed is not None,
            "confirmed_entity": confirmed,
            "reasoning": "r",
            "decision": decision,
            "sub_questions": [
                {
                    "question": q,
                    "purpose": "p",
                    "targets_candidate": t,
                    "complexity": "single-fact",
                    "is_simplification_of": None,
                }
                for q, t in subs
            ],
        }
    )


def answer(decision="continue", subs=(), pivot=None, facts=()):
    return AnswerOut.model_validate(
        {
            "assessment": "a",
            "entity_role": "subject",
            "answer_subject": "NVIDIA",
            "new_memory_response_evaluation": [],
            "known_facts": [{"fact": f, "entity": "NVIDIA"} for f in facts],
            "remaining_unknowns": [],
            "entity_pivot": pivot,
            "decision": decision,
            "reasoning": "r",
            "sub_questions": [
                {
                    "question": q,
                    "purpose": "p",
                    "uses_known_fact": None,
                    "complexity": "single-fact",
                    "is_simplification_of": None,
                }
                for q in subs
            ],
        }
    )


def info(step, turn, ok=True):
    return {
        "step": step,
        "turn": turn,
        "route": "executive",
        "ok": ok,
        "stop_reason": "end_turn",
        "parse_error": None if ok else "bad json",
        "refusal_category": None,
        "model": "claude-sonnet-5-5",
        "served_model": "claude-sonnet-5-5",
        "fallback_used": False,
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cost_usd": 0.001,
        "wall_s": 0.5,
    }


class ScriptedExecutive:
    """Returns scripted outputs per phase; None means an unusable output for that turn."""

    def __init__(self, ground, pins=(), seeks=(), final=None):
        self.g, self.pins, self.seeks = ground, list(pins), list(seeks)
        self.f = final or FinalAnswer(answer="$2,807 million", abstained=False)
        self.calls: list[tuple] = []

    def ground(self, question, qid=None):
        self.calls.append(("ground",))
        return self.g, info("grounding", 0, self.g is not None)

    def pin(self, question, history, facts, candidates, remaining, first_turn, qid, turn):
        self.calls.append(("pin", remaining, first_turn, len(history)))
        out = (
            self.pins.pop(0) if self.pins else entity(decision="continue", subs=[("again?", None)])
        )
        return out, info("entity", turn, out is not None)

    def seek(self, question, history, facts, candidates, ent, confirmed, remaining, qid, turn):
        self.calls.append(("seek", ent, confirmed, remaining))
        out = self.seeks.pop(0) if self.seeks else answer(subs=["more?"])
        return out, info("answer", turn, out is not None)

    def final(self, question, answered, facts, entities, qid=None):
        self.calls.append(("final", [r.question for r in answered], entities))
        return self.f, info("final", -1)


class FakeMemory:
    """Answers from a dict by substring; anything else gets "I don't know"."""

    def __init__(self, known: dict[str, str]):
        self.known, self.asked = known, []

    def ask(self, questions, temperature):
        self.asked.append((list(questions), temperature))
        out = []
        for q in questions:
            hit = next((a for k, a in self.known.items() if k in q), None)
            out.append(MemoryReply(q, hit or "I don't know", hit is None, raw=hit or "", tokens=5))
        return out, {"wall_s": 0.1, "new_tokens": 5 * len(questions)}


# --- protocol flow --------------------------------------------------------------------------------


def test_confirmed_entity_then_answer_seeking_then_final():
    ex = ScriptedExecutive(
        grounding(
            "What was NVIDIA Corporation's warranty liability in fiscal year 2026?",
            "What was NVIDIA Corporation's revenue in fiscal year 2026?",
        ),
        pins=[entity(confirmed="NVIDIA Corporation fiscal year 2026")],
        seeks=[
            answer(subs=["What were NVIDIA Corporation's warranty additions in fiscal year 2026?"]),
            answer(decision="answer", facts=["warranty liability $2,807 million"]),
        ],
    )
    mem = FakeMemory(
        {"warranty liability": "$2,807 million", "warranty additions": "$2,474 million"}
    )
    rec = run_protocol(Q, ex, mem, CFG, "dev-sh-01")

    assert rec["ok"] and rec["answer"] == "$2,807 million" and rec["abstained"] is False
    assert rec["confirmed_entity"] == "NVIDIA Corporation fiscal year 2026"
    assert rec["entity_was_confirmed"] is True
    assert rec["turns"] == {"grounding": 1, "entity": 1, "answer": 2}
    assert rec["executive_calls"] == 5 and rec["memory_questions"] == 3 and rec["memory_idk"] == 1
    # memory temperatures per phase: grounding 0.1, answer seeking 0.3
    pc = CFG.memo_protocol
    assert [t for _, t in mem.asked] == [
        pc.memory_temperature_grounding,
        pc.memory_temperature_answer,
    ]
    # the final answer sees only the answers that were not "I don't know"
    final = ex.calls[-1]
    assert final[0] == "final" and len(final[1]) == 2 and "revenue" not in " ".join(final[1])
    assert final[2] == ["NVIDIA Corporation fiscal year 2026"]
    assert rec["final_known_facts"] == [
        {"fact": "warranty liability $2,807 million", "entity": "NVIDIA"}
    ]
    assert rec["cost_usd"] == pytest.approx(0.005) and rec["input_tokens"] == 500
    json.dumps(rec)  # JSON-ready


def test_exhaust_takes_the_rank_1_candidate_unconfirmed():
    ex = ScriptedExecutive(
        grounding("Which NVIDIA Corporation segment ...?"),
        pins=[
            entity(decision="exhaust", cands=[cand("Graphics", 2), cand("Compute & Networking", 1)])
        ],
        seeks=[answer(decision="answer")],
    )
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    assert (
        rec["confirmed_entity"] == "Compute & Networking" and rec["entity_was_confirmed"] is False
    )
    seek = next(c for c in ex.calls if c[0] == "seek")
    assert seek[1] == "Compute & Networking" and seek[2] is False


def test_no_candidates_skips_answer_seeking():
    ex = ScriptedExecutive(grounding("q1?"), pins=[entity(decision="exhaust")])
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    assert rec["turns"]["answer"] == 0 and rec["confirmed_entity"] is None
    assert [c[0] for c in ex.calls] == ["ground", "pin", "final"]
    assert ex.calls[-1][2] == []  # no identified entities
    assert rec["ok"]  # the final answer still runs (it may abstain)


def test_turn_budgets_are_enforced_and_count_down():
    pc = CFG.memo_protocol
    ex = ScriptedExecutive(grounding("q?"))  # pins and seeks always continue with a sub-question
    ex.pins = [
        entity(decision="continue", subs=[(f"entity q{i}?", None)], cands=[cand("A", 1)])
        for i in range(pc.entity_turns)
    ]
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    pins = [c for c in ex.calls if c[0] == "pin"]
    seeks = [c for c in ex.calls if c[0] == "seek"]
    assert len(pins) == pc.entity_turns and len(seeks) == pc.answer_turns
    assert [p[1] for p in pins] == list(range(pc.entity_turns - 1, -1, -1))
    assert [s[3] for s in seeks] == list(range(pc.answer_turns - 1, -1, -1))
    assert pins[0][2] is True and not any(p[2] for p in pins[1:])  # only the first is first_turn
    assert rec["confirmed_entity"] == "A"  # budget out: the top-ranked candidate


def test_entity_pivot_switches_the_working_entity():
    ex = ScriptedExecutive(
        grounding("q?"),
        pins=[entity(confirmed="AMD fiscal year 2025")],
        seeks=[
            answer(subs=["Intel q?"], pivot="Intel Corporation fiscal year 2025"),
            answer(decision="answer"),
        ],
    )
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    seeks = [c for c in ex.calls if c[0] == "seek"]
    assert seeks[0][1:3] == ("AMD fiscal year 2025", True)
    assert seeks[1][1:3] == ("Intel Corporation fiscal year 2025", False)
    assert rec["confirmed_entity"] == "Intel Corporation fiscal year 2025"


def test_answer_turn_without_sub_questions_forces_the_answer():
    ex = ScriptedExecutive(grounding("q?"), pins=[entity(confirmed="X")], seeks=[answer(subs=[])])
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    assert rec["turns"]["answer"] == 1
    assert rec["trace"]["answer"][0]["decision"] == "answer"


def test_unusable_executive_output_consumes_the_turn_and_is_noted():
    ex = ScriptedExecutive(
        grounding("q?"), pins=[None, entity(confirmed="X")], seeks=[answer(decision="answer")]
    )
    rec = run_protocol(Q, ex, FakeMemory({}), CFG)
    pins = [c for c in ex.calls if c[0] == "pin"]
    assert len(pins) == 2 and pins[1][1] == CFG.memo_protocol.entity_turns - 2
    assert pins[1][3] == 2  # history: grounding round + the note round
    assert rec["trace"]["entity"][0]["error"].startswith("bad json")
    assert rec["ok"]


def test_grounding_failure_is_a_recorded_failure():
    rec = run_protocol(Q, ScriptedExecutive(None), FakeMemory({}), CFG, "q1")
    assert rec["ok"] is False and rec["error"].startswith("grounding failed")
    assert rec["answer"] is None and rec["executive_calls"] == 1


def test_sub_questions_are_deduplicated_and_capped():
    many = [f"What was item {i} of NVIDIA Corporation?" for i in range(30)]
    ex = ScriptedExecutive(
        grounding(*many, many[0], " " + many[1].upper()), pins=[entity(decision="exhaust")]
    )
    mem = FakeMemory({})
    run_protocol(Q, ex, mem, CFG)
    asked = mem.asked[0][0]
    assert len(asked) == CFG.memo_protocol.max_sub_questions and len(set(asked)) == len(asked)


# --- state helpers and prompts --------------------------------------------------------------------


def _r(q, idk):
    return MemoryReply(q, "I don't know" if idk else "an answer", idk)


def test_dead_ends_and_candidate_idk_streaks():
    hist = [
        Round(0, "grounding", [_r("a?", True), _r("b?", False)]),
        Round(1, "entity", [_r("a?", True), _r("c?", True)], {"a?": "AMD", "c?": "AMD"}),
        Round(2, "entity", [_r("a?", True), _r("d?", False)], {"a?": "AMD", "d?": "Intel"}),
    ]
    assert dead_ends(hist, 3) == ["a?"] and dead_ends(hist, 2) == ["a?"]
    assert candidate_idk_streaks(hist) == {"AMD": 3}  # grounding round is not entity-phase


def test_pick_best_ranks_and_flags_ties():
    assert pick_best([]) == (None, False)
    cs = [Candidate.model_validate(cand("B", 2)), Candidate.model_validate(cand("A", 1))]
    assert pick_best(cs) == ("A", False)
    cs.append(Candidate.model_validate(cand("C", 1)))
    assert pick_best(cs)[1] is True


def test_history_rendering_marks_idk_and_latest_round():
    hist = [Round(0, "grounding", [_r("a?", True)]), Round(1, "entity", executive_note="bad json")]
    text = render_history(hist)
    assert "A: I DON'T KNOW" in text and "--- Round 1 (entity) (most recent) ---" in text
    assert "--- Round 0 (grounding) ---\n" in text
    assert "unusable: bad json" in text


def test_entity_and_answer_messages_carry_state():
    hist = [Round(i, "entity", [_r("a?", True)], {"a?": "AMD"}) for i in range(3)]
    facts = [KnownFact(fact="f1", entity="AMD")]
    cs = [Candidate.model_validate(cand("AMD", 1))]
    msg = entity_message(Q, hist, facts, cs, remaining=1, first_turn=False, threshold=3)
    assert "IMPORTANT: You have 1 turn(s)" in msg and '"exhaust"' in msg
    assert "DEAD ENDS" in msg and "  - a?" in msg and "AMD: 3" in msg and "[AMD]:" in msg
    assert msg.index("Original question") < msg.index("Conversation history")
    first = entity_message(Q, [], [], [], remaining=6, first_turn=True, threshold=3)
    assert "none yet" in first and "DEAD ENDS" not in first
    msg = answer_message(Q, hist, facts, cs, "AMD fiscal year 2025", False, 5, 3)
    assert "working hypothesis" in msg and "ALTERNATIVE CANDIDATES" in msg
    assert "You have 5 turn(s)" in msg
    assert "confirmed as" in answer_message(Q, [], [], [], "AMD", True, 5, 3)


def test_final_message_lists_only_given_pairs():
    msg = final_message(Q, [_r("b?", False)], [], ["NVIDIA"])
    assert "Q: b?\nA: an answer" in msg and "Identified entities" in msg
    assert "(none)" in final_message(Q, [], [], [])


# --- requests through llm.py (fake client, no network) -------------------------------------------


def _usage():
    return NS(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
        iterations=None,
    )


class FakeClient:
    def __init__(self, texts):
        self.texts, self.requests = list(texts), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **req):
        self.requests.append(req)
        text = self.texts.pop(0)
        return NS(
            model=req["model"],
            stop_reason="end_turn",
            stop_details=None,
            content=[NS(type="text", text=text)],
            usage=_usage(),
            _request_id="r",
        )


def test_executive_requests_use_routes_cached_system_and_no_sampling_params():
    g = grounding("What was NVIDIA Corporation's revenue in fiscal year 2026?").model_dump_json()
    f = FinalAnswer(answer=ABSTAIN_TEXT, abstained=True).model_dump_json()
    client = FakeClient([g, f])
    ex = Executive(LLM(CFG, client=client), CFG)
    out, inf = ex.ground(Q, "q1")
    assert isinstance(out, GroundingOut) and inf["ok"] and inf["step"] == "grounding"
    fin, _ = ex.final(Q, [], [], [], "q1")
    assert fin.abstained is True
    g_req, f_req = client.requests
    for req in (g_req, f_req):
        assert not {"temperature", "top_p", "top_k"} & set(req)
        assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert req["output_config"]["format"]["type"] == "json_schema"
        assert req["model"] == CFG.models.reasoning
    assert g_req["output_config"]["effort"] == CFG.route("executive").effort
    assert f_req["output_config"]["effort"] == CFG.route("rag_answer").effort  # parity with RAG
    assert "Not found in the provided documents." in f_req["system"][0]["text"]


def test_cost_estimate_orders_scenarios():
    est = estimate_question_cost(CFG)
    e, h, c = est["expected"], est["heavy"], est["ceiling"]
    assert 0 < e["cost_usd"] < h["cost_usd"] < c["cost_usd"]
    pc = CFG.memo_protocol
    assert h["calls"] == 1 + pc.entity_turns + pc.answer_turns + 1
