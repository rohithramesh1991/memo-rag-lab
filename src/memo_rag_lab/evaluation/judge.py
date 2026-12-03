"""Judging saved answers: DeepEval metrics on a Claude judge that calls through ``llm.py``.

Per answer (the judge never sees which system wrote it; RAG's ``[doc_id p.N]`` citations are
stripped first, since only RAG cites):
- ``correctness``: DeepEval G-Eval against the gold answer, with fixed evaluation steps that
  settle units, scale and rounding (a coarser rounding, or a calculation from a figure the
  filing itself rounds, earns half credit for that element). 0-1; ``correct`` means at least
  ``evaluation.correct_threshold``.
- ``hallucinated``: DeepEval's HallucinationMetric with the gold evidence (each required fact with
  its verbatim source text) as context: true when the answer contradicts any of it. Abstentions
  are never hallucinations.
- ``fact_recall``: our per-fact judge (one structured call): the share of the question's
  required facts the answer states correctly; ``facts_incorrect`` counts facts stated wrongly.
- ``faithfulness`` (RAG only): DeepEval's FaithfulnessMetric against the chunks the answerer saw.
- ``numeric_match`` (number questions, no API): ``evaluation.numeric``, a cross-check on the judge.

Abstained or failed answers cost no judge calls: correctness 0, facts missing, not hallucinated.
The judge is Sonnet (route ``judge``, effort medium) with no sampling parameters; DeepEval's own
Anthropic class is not used, and its telemetry and .env loading are switched off.
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

import asyncio  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import warnings  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from typing import Any, Literal  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402

from memo_rag_lab.config import Config  # noqa: E402
from memo_rag_lab.evaluation.numeric import numeric_match  # noqa: E402
from memo_rag_lab.llm import LLM, Usage, cost_usd  # noqa: E402
from memo_rag_lab.schemas import ABSTAIN_TEXT, Question  # noqa: E402

ROUTE = "judge"
# DeepEval 4.x flipped HallucinationMetric to 1 = no contradiction; the code above reads it that
# way, so its one-time notice is noise.
warnings.filterwarnings(
    "ignore", message="'HallucinationMetric' now scores", category=DeprecationWarning
)
_CITATION = re.compile(r"\s*\[[a-z0-9][a-z0-9-]*?\s+p\.?\s*\d+\]")  # as rag.answer cites

CORRECTNESS_STEPS = [
    "Identify every element the input question asks for (each figure, date, name, comparison or "
    "judgement) and its value in the expected output.",
    "For each element, find the actual output's value. It is correct if it matches the expected "
    "value, allowing a different unit or scale (for example $1,316 million and $1.316 billion) and "
    "rounding no coarser than the expected output's own precision.",
    "An element is approximately correct if it differs only because the actual output rounds more "
    "coarsely or calculates from a rounded figure, staying within about 1% of the expected value. "
    "It is wrong if it differs by more, or if it refers to a different company, fiscal period, "
    "line item or unit.",
    "If the actual output says it cannot answer or that the information was not found, every "
    "element is missing.",
    "Score 10 when every element is correct. Otherwise give each element an equal share of 10: a "
    "correct element counts in full, an approximately correct one as half, a wrong or missing one "
    "as zero.",
    "Do not reward or penalise length, style, hedging or extra supporting detail, unless the "
    "extra detail contradicts the expected output, which costs one element's share.",
]

FACT_SYSTEM = """\
You check an answer to a question about SEC filings against the facts the question requires. \
Each required fact comes with its verbatim source text from the filing. For each required fact \
decide:
- correct: the answer states the fact with the same value or meaning. A different unit or scale \
is fine ($1,316 million = $1.316 billion), and so is a coarser rounding that is consistent with \
the fact ($1.3 billion for $1,316 million).
- incorrect: the answer states this fact with a different value or meaning (another figure, \
date, name, fiscal period or company).
- missing: the answer does not state this fact.
Judge only what the answer states, not how it says it. Ignore hedging and extra detail. Return \
exactly one verdict per required fact, numbered as given."""


class FactVerdict(BaseModel):
    fact: int = Field(description="Number of the required fact, as given")
    verdict: Literal["correct", "incorrect", "missing"]
    reason: str = Field(description="One short sentence")


class FactVerdicts(BaseModel):
    verdicts: list[FactVerdict]


class JudgeCallError(RuntimeError):
    pass


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text or "").strip()


def evidence_context(q: Question) -> list[str]:
    return [
        f'{f.fact} (source: {f.evidence.doc_id} page {f.evidence.page}: "{f.evidence.quote}")'
        for f in q.required_facts
    ]


def fact_message(q: Question, answer: str) -> str:
    facts = "\n".join(
        f'{i}. {f.fact}\n   source text: "{f.evidence.quote}"'
        for i, f in enumerate(q.required_facts, start=1)
    )
    return (
        f"<question>\n{q.question}\n</question>\n\n<required_facts>\n{facts}\n</required_facts>"
        f"\n\n<answer>\n{answer}\n</answer>"
    )


def is_abstention(rec: dict) -> bool:
    return bool(rec.get("abstained")) or (rec.get("answer") or "").strip() == ABSTAIN_TEXT


class _Tally:
    """Judge cost and calls for one answer (shared by its metrics)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.cost = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, r) -> None:
        with self.lock:
            self.calls += 1
            self.cost += r.cost_usd or 0.0
            self.input_tokens += r.usage.prompt_tokens
            self.output_tokens += r.usage.output_tokens


def judge_call(llm: LLM, tally: _Tally, tags: dict, content: str, schema=None, system=None):
    r = llm.call(
        ROUTE,
        [{"role": "user", "content": content}],
        system=system,
        output_format=schema,
        run_system="judge",
        stage="judge",
        step=f"judge_{tags['metric']}",
        question_id=tags.get("question_id"),
        log_fields={"judged_system": tags.get("system")},  # telemetry only, never sent
    )
    tally.add(r)
    if not r.ok:
        raise JudgeCallError(f"{tags['metric']}: stop_reason {r.stop_reason}, {r.parse_error}")
    return r


def make_judge_model(llm: LLM, tally: _Tally, tags: dict):
    """A DeepEval model whose every request goes through ``llm.call`` on the judge route."""
    from deepeval.models import DeepEvalBaseLLM

    class ClaudeJudge(DeepEvalBaseLLM):
        def __init__(self):
            super().__init__(llm.cfg.route(ROUTE).model)

        def load_model(self, *args, **kwargs):
            return self

        def generate(self, prompt, schema=None, **kwargs):
            if not isinstance(prompt, str):
                raise TypeError("text prompts only")
            r = judge_call(llm, tally, tags, prompt, schema)
            return r.parsed if schema is not None else r.text

        async def a_generate(self, prompt, schema=None, **kwargs):
            return await asyncio.to_thread(self.generate, prompt, schema)

        def get_model_name(self, *args, **kwargs):
            return llm.cfg.route(ROUTE).model

        def supports_log_probs(self):
            return False

        def supports_temperature(self):
            return False  # Claude 5.5 models reject sampling parameters

        def supports_structured_outputs(self):
            return True

        def supports_multimodal(self):
            return False

    return ClaudeJudge()


# Judge version 2 (2026-12-03): DeepEval's hallucination prompt counted "this figure is not in
# the excerpts" as contradicting evidence that contains the figure, so partial abstentions were
# scored as hallucinations (all 5 RAG flags in the first pre-update judging). One rule is added
# after the prompt's own "only a contradiction" instruction; everything else is DeepEval's text.
JUDGE_VERSION = 2
HALLUCINATION_ANCHOR = "you should ONLY provide a 'no' answer if IT IS A CONTRADICTION."
HALLUCINATION_RULE = (
    "\nSaying that a fact or figure is not available, not provided, not found or cannot be "
    "determined is NOT a contradiction: it is missing detail, so the verdict for that context is "
    "'yes'. Only a stated value or claim that conflicts with the context is a contradiction."
)


def hallucination_template():
    """DeepEval's HallucinationTemplate with the abstention rule added to its verdict prompt."""
    from deepeval.metrics.hallucination import HallucinationTemplate

    class AbstentionAwareHallucinationTemplate(HallucinationTemplate):
        @staticmethod
        def generate_verdicts(**kwargs):
            prompt = HallucinationTemplate.generate_verdicts(**kwargs)
            if HALLUCINATION_ANCHOR not in prompt:
                raise RuntimeError("DeepEval's hallucination prompt changed; review the added rule")
            return prompt.replace(HALLUCINATION_ANCHOR, HALLUCINATION_ANCHOR + HALLUCINATION_RULE)

    return AbstentionAwareHallucinationTemplate


def hallucination(llm: LLM, tally: _Tally, tags: dict, q: Question, answer: str) -> dict:
    """DeepEval's HallucinationMetric against the gold evidence, with the amended prompt."""
    from deepeval.metrics import HallucinationMetric
    from deepeval.test_case import LLMTestCase

    m = HallucinationMetric(
        model=make_judge_model(llm, tally, {**tags, "metric": "hallucination"}),
        include_reason=False,
        async_mode=False,
        evaluation_template=hallucination_template(),
    )
    _measure(m, LLMTestCase(input=q.question, actual_output=answer, context=evidence_context(q)))
    return {
        "hallucination_agreement": float(m.score),
        "hallucinated": m.score < 1.0,
        "hallucination_verdicts": [
            {"verdict": str(getattr(v.verdict, "value", v.verdict)), "reason": v.reason}
            for v in (m.verdicts or [])
        ],
    }


def rescore_hallucination(j: dict, rec: dict, q: Question, llm: LLM) -> dict:
    """Re-run only the hallucination metric on a saved judgment (keeping the old values as
    ``*_v1``) and recompute the free numeric match. Abstained or failed answers are unchanged."""
    out = dict(j)
    if out.get("judge_version", 1) >= JUDGE_VERSION:
        return out
    if out["ok"] and not out["abstained"]:
        answer = strip_citations(rec["answer"])
        if q.answer_type == "number":
            out["numeric_match"] = numeric_match(answer, q.gold_answer, q.question)
        for k in ("hallucinated", "hallucination_agreement", "hallucination_verdicts"):
            if k in out:
                out[f"{k}_v1"] = out[k]
        tally = _Tally()
        try:
            out.update(
                hallucination(llm, tally, {"question_id": q.id, "system": j["system"]}, q, answer)
            )
            out["errors"].pop("hallucination", None)
        except Exception as exc:
            out["errors"]["hallucination"] = f"{type(exc).__name__}: {exc}"
            out["hallucinated"] = None
        out["judge_calls"] = out.get("judge_calls", 0) + tally.calls
        out["judge_cost_usd"] = round(out.get("judge_cost_usd", 0.0) + tally.cost, 6)
        out["rescore_cost_usd"] = round(tally.cost, 6)
    out["judge_version"] = JUDGE_VERSION
    return out


def _measure(metric, test_case) -> None:
    metric.measure(test_case, _show_indicator=False)


def judge_answer(
    rec: dict,
    q: Question,
    llm: LLM,
    cfg: Config,
    retrieval_context: list[str] | None = None,
) -> dict[str, Any]:
    """Every metric for one saved answer. Errors are recorded per metric, never raised."""
    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    out: dict[str, Any] = {
        "system": rec["system"],
        "question_id": q.id,
        "category": q.category,
        "answer_type": q.answer_type,
        "ok": bool(rec.get("ok")) and rec.get("answer") is not None,
        "abstained": False,
        "errors": {},
        "judge_version": JUDGE_VERSION,
    }
    n_facts = len(q.required_facts)
    is_number = q.answer_type == "number"
    if not out["ok"] or is_abstention(rec):
        out.update(
            abstained=out["ok"],
            correctness=0.0,
            correct=False,
            fact_recall=0.0,
            facts=[
                {"fact": i, "verdict": "missing", "reason": "no answer"}
                for i in range(1, n_facts + 1)
            ],
            facts_incorrect=0,
            hallucinated=False,
            numeric_match=0.0 if is_number else None,
            faithfulness=None,
            judge_calls=0,
            judge_cost_usd=0.0,
        )
        return out

    answer = strip_citations(rec["answer"])
    tally = _Tally()
    base_tags = {"question_id": q.id, "system": rec["system"]}
    out["numeric_match"] = numeric_match(answer, q.gold_answer, q.question) if is_number else None

    # Correctness: G-Eval with fixed steps (no extra call to generate steps).
    try:
        m = GEval(
            name="Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=CORRECTNESS_STEPS,
            model=make_judge_model(llm, tally, {**base_tags, "metric": "correctness"}),
            threshold=cfg.evaluation.correct_threshold,
            async_mode=False,
        )
        _measure(
            m, LLMTestCase(input=q.question, actual_output=answer, expected_output=q.gold_answer)
        )
        out["correctness"] = float(m.score)
        out["correct"] = m.score >= cfg.evaluation.correct_threshold
        out["correctness_reason"] = m.reason
    except Exception as exc:
        out["errors"]["correctness"] = f"{type(exc).__name__}: {exc}"
        out["correctness"] = out["correct"] = None

    # Hallucination against the gold evidence.
    try:
        out.update(hallucination(llm, tally, base_tags, q, answer))
    except Exception as exc:
        out["errors"]["hallucination"] = f"{type(exc).__name__}: {exc}"
        out["hallucinated"] = None

    # Per-fact recall.
    try:
        r = judge_call(
            llm,
            tally,
            {**base_tags, "metric": "facts"},
            fact_message(q, answer),
            FactVerdicts,
            FACT_SYSTEM,
        )
        verdicts = {v.fact: v for v in r.parsed.verdicts}
        facts = [
            {"fact": i, "verdict": verdicts[i].verdict, "reason": verdicts[i].reason}
            if i in verdicts
            else {"fact": i, "verdict": "missing", "reason": "no verdict"}
            for i in range(1, n_facts + 1)
        ]
        out["facts"] = facts
        out["fact_recall"] = sum(f["verdict"] == "correct" for f in facts) / max(1, n_facts)
        out["facts_incorrect"] = sum(f["verdict"] == "incorrect" for f in facts)
    except Exception as exc:
        out["errors"]["facts"] = f"{type(exc).__name__}: {exc}"
        out["fact_recall"] = out["facts_incorrect"] = None

    # Faithfulness to the retrieved chunks (RAG only).
    out["faithfulness"] = None
    if retrieval_context:
        try:
            m = FaithfulnessMetric(
                model=make_judge_model(llm, tally, {**base_tags, "metric": "faithfulness"}),
                include_reason=False,
                async_mode=False,
            )
            _measure(
                m,
                LLMTestCase(
                    input=q.question, actual_output=answer, retrieval_context=retrieval_context
                ),
            )
            out["faithfulness"] = float(m.score)
        except Exception as exc:
            out["errors"]["faithfulness"] = f"{type(exc).__name__}: {exc}"

    out["judge_calls"] = tally.calls
    out["judge_cost_usd"] = round(tally.cost, 6)
    out["judge_input_tokens"] = tally.input_tokens
    out["judge_output_tokens"] = tally.output_tokens
    return out


# --- dry-run estimate --------------------------------------------------------------------------


@dataclass
class JudgeAssumptions:
    """Per answered (non-abstained) question, measured in the judge pilot on the 18 dev answers
    (2026-12-03): RAG 6.0 calls, 11.4K input and 2.2K output tokens ($0.045); MeMo 3.0 calls,
    3.6K input and 0.4K output tokens ($0.011)."""

    calls_common: float = 3  # correctness, hallucination, facts
    input_common: int = 3600
    output_common: int = 400  # incl. thinking at effort medium (small in practice)
    calls_faithfulness: float = 3  # truths, claims, verdicts (reason off)
    input_faithfulness: int = 7750  # truths extraction reads the five chunks
    output_faithfulness: int = 1800
    answered_share: float = 0.9


def estimate_judge(cfg: Config, n_by_system: dict[str, int], a: JudgeAssumptions | None = None):
    """Expected and ceiling judge cost for answers per system (faithfulness for RAG only)."""
    a = a or JudgeAssumptions()
    route = cfg.route(ROUTE)
    max_out = route.max_tokens or cfg.llm.default_max_tokens

    def usd(i: float, o: float) -> float:
        return cost_usd(route.model, Usage(input_tokens=round(i), output_tokens=round(o))) or 0.0

    rows = {}
    for system, n in n_by_system.items():
        answered = n * a.answered_share
        calls, inp, out = (a.calls_common, a.input_common, a.output_common)
        if system == "rag":
            calls += a.calls_faithfulness
            inp += a.input_faithfulness
            out += a.output_faithfulness
        rows[system] = {
            "answers": n,
            "calls": round(answered * calls),
            "expected": usd(answered * inp, answered * out),
            "ceiling": usd(n * inp, n * calls * max_out),
        }
    return rows, asdict(a)
