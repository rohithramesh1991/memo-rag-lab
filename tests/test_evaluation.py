"""Phase 4 evaluation harness, offline: numbers, statistics, the judge (DeepEval driven through a
fake Anthropic client), the closed-book baseline and the runner's resume logic."""

import json
from types import SimpleNamespace as NS

import pytest

from memo_rag_lab.config import load_config
from memo_rag_lab.evaluation import runner
from memo_rag_lab.evaluation.baselines import closed_book_answer
from memo_rag_lab.evaluation.judge import (
    estimate_judge,
    evidence_context,
    fact_message,
    is_abstention,
    judge_answer,
    strip_citations,
)
from memo_rag_lab.evaluation.numeric import figures, numeric_match
from memo_rag_lab.evaluation.stats import bootstrap_mean, score_table
from memo_rag_lab.evaluation.systems import System
from memo_rag_lab.llm import LLM
from memo_rag_lab.schemas import ABSTAIN_TEXT, Question
from memo_rag_lab.telemetry import Telemetry

CFG = load_config()

Q = Question.model_validate(
    {
        "id": "sh-001",
        "category": "single_hop",
        "question": "What was NVIDIA's product warranty liability at the end of fiscal year 2026?",
        "gold_answer": "$2,807 million",
        "answer_type": "number",
        "required_facts": [
            {
                "fact": "NVIDIA's warranty liability was $2,807 million at January 25, 2026",
                "evidence": {
                    "doc_id": "nvda-10k-fy2026-financials",
                    "page": 81,
                    "quote": "Product warranty liabilities 2,807",
                },
            },
            {
                "fact": "It was $1,290 million a year earlier",
                "evidence": {
                    "doc_id": "nvda-10k-fy2026-financials",
                    "page": 81,
                    "quote": "Product warranty liabilities 2,807 1,290",
                },
            },
        ],
        "requires_base_corpus": False,
    }
)


# --- numeric ------------------------------------------------------------------------------------


def test_figures_are_scale_aware_and_skip_years():
    vals = {(f.value, f.percent) for f in figures("$2,807 million in 2026, up 61.1%; 3 segments")}
    assert vals == {(2.807e9, False), (61.1, True)}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("$2,807 million", 1.0),
        ("about $2.807 billion", 1.0),
        ("$2.8 billion", 0.0),  # coarser rounding is not an exact match
        ("Not found in the provided documents.", 0.0),
    ],
)
def test_numeric_match(answer, expected):
    assert numeric_match(answer, Q.gold_answer, Q.question) == expected


def test_accounting_negatives_keep_their_scale():
    assert numeric_match("an operating loss of $10,318 million", "$(10,318) million") == 1.0
    assert numeric_match("a loss of $10.3 billion", "$(10,318) million") == 0.0


def test_numeric_match_ignores_figures_the_question_states():
    q = "Broadcom's total current assets rose from $19,595 million to $31,573 million; by what %?"
    gold = "From $19,595 million to $31,573 million, about 61.1%"
    assert numeric_match("61.1%", gold, q) == 1.0
    assert numeric_match("62%", gold, q) == 0.0
    assert numeric_match("anything", "no figures here", q) is None


# --- stats --------------------------------------------------------------------------------------


def test_bootstrap_mean_interval_brackets_the_mean():
    est = bootstrap_mean([0, 1, 1, 1, 0, 1, 1, 1, 1, 0], 2000, 0.95, 1)
    assert est.mean == pytest.approx(0.7) and est.lo < 0.7 < est.hi and est.n == 10
    assert bootstrap_mean([], 100, 0.95, 1).mean is None
    assert bootstrap_mean([None, 0.5], 100, 0.95, 1).n == 1


def test_score_table_groups_by_system_and_category():
    js = [
        {
            "system": "rag",
            "category": "single_hop",
            "correctness": 1.0,
            "correct": True,
            "abstained": False,
            "hallucinated": False,
            "fact_recall": 1.0,
        },
        {
            "system": "rag",
            "category": "multi_hop",
            "correctness": 0.5,
            "correct": False,
            "abstained": False,
            "hallucinated": True,
            "fact_recall": 0.5,
        },
        {
            "system": "memo",
            "category": "single_hop",
            "correctness": 0.0,
            "correct": False,
            "abstained": True,
            "hallucinated": False,
            "fact_recall": 0.0,
        },
    ]
    t = score_table(js, 500, 0.95, 1)
    assert set(t) == {"memo", "rag"}
    assert set(t["rag"]) == {"all", "single_hop", "multi_hop"}
    assert t["rag"]["all"]["correct"]["mean"] == 0.5
    assert t["rag"]["all"]["hallucinated"]["mean"] == 0.5
    assert t["memo"]["all"]["abstained"]["mean"] == 1.0
    assert "faithfulness" not in t["rag"]["all"]  # never measured here


# --- judge --------------------------------------------------------------------------------------


def _usage():
    return NS(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
        iterations=None,
    )


class SchemaClient:
    """Answers each structured request with a canned reply chosen by the requested schema."""

    def __init__(self, n_facts: int, hallucination: str = "yes"):
        self.n_facts, self.hallucination, self.requests = n_facts, hallucination, []
        self.beta = NS(messages=NS(create=self._create))

    def _reply(self, schema: dict) -> dict:
        title, defs = schema.get("title"), set(schema.get("$defs", {}))
        if title == "ReasonScore":
            return {"reason": "matches", "score": 8}
        if title == "Verdicts" and "HallucinationVerdict" in defs:
            return {"verdicts": [{"verdict": self.hallucination, "reason": "r"}] * self.n_facts}
        if title == "FactVerdicts":
            return {
                "verdicts": [
                    {"fact": 1, "verdict": "correct", "reason": "r"},
                    {"fact": 2, "verdict": "incorrect", "reason": "r"},
                ]
            }
        if title == "Truths":
            return {"truths": ["Warranty liabilities were $2,807 million."]}
        if title == "Claims":
            return {"claims": ["The liability was $2,807 million."]}
        if title == "Verdicts" and "FaithfulnessVerdict" in defs:
            return {"verdicts": [{"verdict": "yes", "reason": None}]}
        raise AssertionError(f"unexpected schema {title} {defs}")

    def _create(self, **req):
        self.requests.append(req)
        text = json.dumps(self._reply(req["output_config"]["format"]["schema"]))
        return NS(
            model=req["model"],
            stop_reason="end_turn",
            stop_details=None,
            content=[NS(type="text", text=text)],
            usage=_usage(),
            _request_id="r",
        )


def test_strip_citations_and_abstention():
    a = "It was $2,807 million [nvda-10k-fy2026-financials p.81], up from $1,290 million."
    assert strip_citations(a) == "It was $2,807 million, up from $1,290 million."
    assert is_abstention({"answer": ABSTAIN_TEXT, "abstained": False})
    assert is_abstention({"answer": "x", "abstained": True})
    assert not is_abstention({"answer": "x", "abstained": False})


def test_judge_inputs_carry_evidence_but_not_the_system():
    ctx = evidence_context(Q)
    assert len(ctx) == 2 and '"Product warranty liabilities 2,807"' in ctx[0]
    msg = fact_message(Q, "It was $2,807 million.")
    assert "1. NVIDIA's warranty liability" in msg and "2. It was $1,290 million" in msg
    assert "rag" not in msg.lower() and "memo" not in msg.lower()


def test_abstained_and_failed_answers_cost_no_judge_calls():
    client = SchemaClient(2)
    llm = LLM(CFG, client=client)
    for rec in (
        {"system": "memo", "ok": True, "answer": ABSTAIN_TEXT, "abstained": True},
        {"system": "rag", "ok": False, "answer": None, "abstained": None},
    ):
        j = judge_answer(rec, Q, llm, CFG, ["chunk"])
        assert j["correctness"] == 0.0 and j["hallucinated"] is False and j["judge_calls"] == 0
        assert [f["verdict"] for f in j["facts"]] == ["missing", "missing"]
    assert client.requests == []
    assert (
        judge_answer(
            *(
                {"system": "memo", "ok": True, "answer": ABSTAIN_TEXT, "abstained": True},
                Q,
                llm,
                CFG,
            )
        )["abstained"]
        is True
    )


def test_judge_runs_every_metric_through_llm_with_no_sampling_params():
    client = SchemaClient(2, hallucination="no")
    llm = LLM(CFG, client=client)
    rec = {
        "system": "rag",
        "ok": True,
        "abstained": False,
        "answer": "$2,807 million [nvda-10k-fy2026-financials p.81]",
    }
    j = judge_answer(rec, Q, llm, CFG, ["[page 81]\nProduct warranty liabilities 2,807 1,290"])
    assert j["errors"] == {}
    assert j["correctness"] == pytest.approx(0.8) and j["correct"] is True
    assert j["hallucinated"] is True and j["hallucination_agreement"] == 0.0
    assert j["fact_recall"] == 0.5 and j["facts_incorrect"] == 1
    assert j["faithfulness"] == 1.0
    assert j["numeric_match"] == 1.0
    assert j["judge_calls"] == len(client.requests) == 6  # G-Eval, hallucination, facts, 3 faith.
    for req in client.requests:
        assert not {"temperature", "top_p", "top_k"} & set(req)
        assert req["model"] == CFG.route("judge").model
        assert req["output_config"]["effort"] == CFG.route("judge").effort
        assert req["output_config"]["format"]["type"] == "json_schema"
        body = json.dumps(req["messages"])
        assert "p.81]" not in body  # citations stripped before judging


def test_judge_skips_faithfulness_without_retrieval_context():
    client = SchemaClient(2)
    j = judge_answer(
        {"system": "memo", "ok": True, "abstained": False, "answer": "$2,807 million"},
        Q,
        LLM(CFG, client=client),
        CFG,
    )
    assert j["faithfulness"] is None and j["hallucinated"] is False and len(client.requests) == 3


def test_judge_estimate_charges_rag_for_faithfulness():
    rows, _ = estimate_judge(CFG, {"rag": 10, "memo": 10})
    assert rows["rag"]["expected"] > rows["memo"]["expected"] > 0
    assert rows["rag"]["ceiling"] > rows["rag"]["expected"]


# --- closed-book baseline -----------------------------------------------------------------------


class TextClient:
    def __init__(self, text):
        self.text, self.requests = text, []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **req):
        self.requests.append(req)
        return NS(
            model=req["model"],
            stop_reason="end_turn",
            stop_details=None,
            content=[NS(type="text", text=self.text)],
            usage=_usage(),
            _request_id="r",
        )


def test_closed_book_matches_the_rag_answerer_route_and_abstains_alike():
    client = TextClient(json.dumps({"answer": ABSTAIN_TEXT, "abstained": True}))
    rec = closed_book_answer(LLM(CFG, client=client), Q.question, Q.id)
    assert rec["ok"] and rec["abstained"] is True and rec["answer"] == ABSTAIN_TEXT
    (req,) = client.requests
    assert not {"temperature", "top_p", "top_k"} & set(req)
    assert req["model"] == CFG.route("rag_answer").model
    assert req["output_config"]["effort"] == CFG.route("rag_answer").effort
    assert ABSTAIN_TEXT in req["system"]
    assert "excerpt" not in json.dumps(req["messages"]).lower()  # no corpus


# --- runner -------------------------------------------------------------------------------------


def test_served_switches_index_and_adapter_after_the_update():
    pre, post = runner.served(CFG, "pre"), runner.served(CFG, "post")
    assert pre["rag_table"] == CFG.retrieval.table
    assert post["rag_table"] == CFG.evaluation.rag_table_updated != pre["rag_table"]
    assert pre["memo_adapter"].as_posix().endswith(CFG.memo_protocol.adapter)
    assert CFG.memo_update.run_id in post["memo_adapter"].as_posix()


class FakeSystem(System):
    def __init__(self, name, log):
        super().__init__(CFG, None, None)
        self.name, self.log = name, log

    def load(self):
        self.log.append(("load", self.name))
        return {"wall_s": 0.0}

    def _answer(self, q):
        if q.id == "boom":
            raise RuntimeError("API down")
        return {"ok": True, "answer": f"{self.name}:{q.id}", "abstained": False, "cost_usd": 0.01}

    def close(self):
        self.log.append(("close", self.name))


def test_run_appends_records_resumes_and_records_errors(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(runner, "build_system", lambda name, *a, **k: FakeSystem(name, log))
    monkeypatch.setattr(runner, "write_run_config", lambda *a, **k: None)
    tel = Telemetry("eval-test", runs_dir=tmp_path)
    qs = [Q, Q.model_copy(update={"id": "boom"})]
    recs = runner.run(CFG, tel, ["rag", "closed_book"], qs, [], "pre")
    assert [(r["system"], r["question_id"], r["ok"]) for r in recs] == [
        ("rag", "sh-001", True),
        ("rag", "boom", False),
        ("closed_book", "sh-001", True),
        ("closed_book", "boom", False),
    ]
    assert recs[1]["error"] == "RuntimeError: API down" and recs[0]["phase"] == "pre"
    assert log == [
        ("load", "rag"),
        ("close", "rag"),
        ("load", "closed_book"),
        ("close", "closed_book"),
    ]
    # A rerun of the same run id skips everything already answered and loads nothing.
    log.clear()
    assert runner.run(CFG, tel, ["rag", "closed_book"], qs, [], "pre") == [] and log == []
    summary = runner.summarise_records(recs)
    assert summary["rag"]["ok"] == 1 and summary["rag"]["failed"] == 1


# --- judge version 2: hallucination prompt amended for partial abstentions ----------------------


def _hallucination_requests(client):
    return [
        r
        for r in client.requests
        if "HallucinationVerdict" in r["output_config"]["format"]["schema"].get("$defs", {})
    ]


def test_hallucination_prompt_says_unavailable_is_not_a_contradiction():
    from memo_rag_lab.evaluation.judge import HALLUCINATION_RULE, JUDGE_VERSION

    client = SchemaClient(2)
    j = judge_answer(
        {
            "system": "rag",
            "ok": True,
            "abstained": False,
            "answer": "$2,807 million; the prior-year figure is not in the excerpts.",
        },
        Q,
        LLM(CFG, client=client),
        CFG,
    )
    (req,) = _hallucination_requests(client)
    assert HALLUCINATION_RULE.strip() in req["messages"][0]["content"]
    assert j["judge_version"] == JUDGE_VERSION


def test_rescore_keeps_the_first_verdict_and_skips_abstentions():
    from memo_rag_lab.evaluation.judge import JUDGE_VERSION, rescore_hallucination

    client = SchemaClient(2, hallucination="yes")
    llm = LLM(CFG, client=client)
    rec = {"system": "rag", "ok": True, "abstained": False, "answer": "$2,807 million"}
    old = {
        "system": "rag",
        "question_id": Q.id,
        "ok": True,
        "abstained": False,
        "errors": {},
        "hallucinated": True,
        "hallucination_agreement": 0.5,
        "judge_calls": 6,
        "judge_cost_usd": 0.04,
        "numeric_match": 0.0,
    }
    new = rescore_hallucination(old, rec, Q, llm)
    assert new["hallucinated"] is False and new["hallucinated_v1"] is True
    assert new["hallucination_agreement_v1"] == 0.5 and new["judge_version"] == JUDGE_VERSION
    assert new["judge_calls"] == 7 and new["numeric_match"] == 1.0
    assert len(client.requests) == 1
    assert rescore_hallucination(new, rec, Q, llm) == new  # already current: no calls
    abst = {**old, "abstained": True, "hallucinated": False}
    assert rescore_hallucination(abst, rec, Q, llm)["judge_version"] == JUDGE_VERSION
    assert len(client.requests) == 1
