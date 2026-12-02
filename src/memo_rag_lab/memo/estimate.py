"""Dry-run estimates for MeMo data synthesis (no API calls).

Step 1's prompts are known exactly (one direct and one indirect call per chunk), so its input
tokens are computed from the real prompts. Later steps depend on how many pairs earlier steps
yield, so they use the yield assumptions below; the pilot replaces them with measured values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from memo_rag_lab.chunking import Chunk
from memo_rag_lab.config import Config, load_pricing
from memo_rag_lab.corpus import Doc
from memo_rag_lab.llm import Usage, cost_usd
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.memo.datagen import section_groups, step1_units


@dataclass
class Assumptions:
    """Defaults measured in the pilot (nvda-10k-fy2026-financials, 2026-12-02, prompts v1)."""

    chars_per_token: float = 3.1  # measured on this corpus
    direct_pairs_per_1k_tokens: float = 44.4  # of chunk text
    indirect_pairs_per_1k_tokens: float = 18.9
    tokens_per_pair: float = 95.0  # output per direct/indirect pair (1,545 tokens per call)
    tokens_per_consolidated: float = 200.0  # incl. thinking (1,939 per call, ~8 pairs)
    tokens_per_entity_pair: float = 400.0  # incl. thinking (2,922 per call, ~6 pairs)
    consolidated_per_input: float = 0.31  # outputs per input pair
    entity_per_input: float = 0.19  # per verified input pair
    verdict_tokens: float = 140.0  # per pair checked, incl. thinking (2,865 per call, ~17 pairs)
    fixed_rate: float = 0.12  # share of pairs rewritten in step 3
    drop_rate: float = 0.03  # 1% in the pilot; v2 also drops navigation pairs
    call_overhead_out: float = 300.0  # light thinking at effort low, framing
    crossdoc_out: float = 1800.0  # Sonnet, effort medium, a few pairs per call
    crossdoc_tokens_per_candidate: float = 120.0


@dataclass
class StepEstimate:
    step: str
    route: str
    calls: int = 0
    system_tokens: int = 0  # per call (cached after the first)
    user_tokens: int = 0  # summed
    output_tokens: int = 0  # summed
    pairs_out: int = 0
    cost: float = 0.0
    ceiling: float = 0.0


def _tok(s: str | int, a: Assumptions) -> int:
    return round((len(s) if isinstance(s, str) else s) / a.chars_per_token)


def _price(est: StepEstimate, cfg: Config) -> None:
    route = cfg.route(est.route)
    pricing = load_pricing()
    max_tokens = route.max_tokens or cfg.llm.default_max_tokens
    if not est.calls:
        return
    per_call_user = est.user_tokens / est.calls
    per_call_out = est.output_tokens / est.calls
    first = Usage(
        input_tokens=round(per_call_user),
        output_tokens=round(per_call_out),
        cache_write_5m_tokens=est.system_tokens,
    )
    rest = Usage(
        input_tokens=round(per_call_user),
        output_tokens=round(per_call_out),
        cache_read_tokens=est.system_tokens,
    )
    c_first = cost_usd(route.model, first, pricing) or 0.0
    c_rest = cost_usd(route.model, rest, pricing) or 0.0
    est.cost = c_first + c_rest * (est.calls - 1)
    worst = Usage(
        input_tokens=round(per_call_user),
        output_tokens=max_tokens,
        cache_write_5m_tokens=est.system_tokens,
    )
    est.ceiling = (cost_usd(route.model, worst, pricing) or 0.0) * est.calls


def estimate_doc(doc: Doc, chunks: list[Chunk], cfg: Config, a: Assumptions) -> list[StepEstimate]:
    m = cfg.memo_datagen
    meta_tok = 80
    # Step 1: exact prompts, assumed yields.
    s1 = StepEstimate("1 facts (direct + indirect)", "qa_extract")
    s1.system_tokens = _tok(max(P.DIRECT_FACTS, P.INDIRECT_FACTS, key=len), a)
    yields: dict[str, float] = {}
    for u in step1_units(doc, chunks, cfg):
        c_tok = next(c.n_tokens for c in chunks if c.chunk_id == u.payload["chunk_id"])
        rate = (
            a.direct_pairs_per_1k_tokens if u.payload["kind"] == "d"
            else a.indirect_pairs_per_1k_tokens
        )  # fmt: skip
        n = rate * c_tok / 1000
        yields[u.payload["chunk_id"]] = yields.get(u.payload["chunk_id"], 0) + n
        s1.calls += 1
        s1.user_tokens += _tok(u.user, a)
        s1.output_tokens += round(a.call_overhead_out + n * a.tokens_per_pair)
        s1.pairs_out += round(n)

    # Step 2: consolidation over section groups.
    s2 = StepEstimate("2 consolidation", "qa_consolidate", system_tokens=_tok(P.CONSOLIDATION, a))
    counts = {k: round(v) for k, v in yields.items()}
    s2_by_first: dict[str, float] = {}
    for group in section_groups(chunks, counts, m.consolidation_max_pairs):
        n_in = sum(counts.get(c.chunk_id, 0) for c in group)
        calls = max(1, -(-n_in // m.consolidation_max_pairs)) if n_in >= 2 else 0
        for _ in range(calls):
            n = min(n_in / calls, m.consolidation_max_pairs)
            out = min(40, a.consolidated_per_input * n)
            s2.calls += 1
            s2.user_tokens += round(meta_tok + n * a.tokens_per_pair)
            s2.output_tokens += round(a.call_overhead_out + out * a.tokens_per_consolidated)
            s2.pairs_out += round(out)
            s2_by_first[group[0].chunk_id] = s2_by_first.get(group[0].chunk_id, 0) + out

    # Step 3: check + fix per chunk (step-1 pairs) and per group (consolidated pairs).
    s3 = StepEstimate(
        "3 self-containment", "qa_selfcontain",
        system_tokens=_tok(P.SELF_CONTAINMENT_CHECK_FIX, a),
    )  # fmt: skip
    budget = m.check_max_pairs
    for c in chunks:  # step-1 pairs, checked against their chunk in batches of `budget`
        n_all = counts.get(c.chunk_id, 0)
        for start in range(0, n_all, budget):
            n = min(budget, n_all - start)
            s3.calls += 1
            s3.user_tokens += round(meta_tok + c.n_tokens * 1.1 + n * a.tokens_per_pair)
            s3.output_tokens += round(
                a.call_overhead_out + n * (a.verdict_tokens + a.fixed_rate * a.tokens_per_pair)
            )
    n_groups = max(1, round(s2.calls))
    avg_group_text = sum(c.n_tokens for c in chunks) / n_groups
    per_group = s2.pairs_out / max(s2.calls, 1)
    for _ in range(s2.calls):  # consolidated pairs, against their group's chunks
        for start in range(0, round(per_group), budget):
            n = min(budget, per_group - start)
            s3.calls += 1
            s3.user_tokens += round(meta_tok + avg_group_text * 1.1 + n * a.tokens_per_consolidated)
            s3.output_tokens += round(
                a.call_overhead_out
                + n * (a.verdict_tokens + a.fixed_rate * a.tokens_per_consolidated)
            )
    verified = (s1.pairs_out + s2.pairs_out) * (1 - a.drop_rate)
    s3.pairs_out = round(verified)

    # Step 4: entity surfacing over section groups of verified pairs.
    s4 = StepEstimate("4 entity surfacing", "qa_entity", system_tokens=_tok(P.ENTITY_SURFACING, a))
    vcounts = {
        cid: round((n + s2_by_first.get(cid, 0)) * (1 - a.drop_rate)) for cid, n in yields.items()
    }
    for group in section_groups(chunks, vcounts, m.entity_max_pairs):
        n_in = sum(vcounts.get(c.chunk_id, 0) for c in group)
        calls = max(1, -(-n_in // m.entity_max_pairs)) if n_in >= 3 else 0
        for _ in range(calls):
            n = min(n_in / calls, m.entity_max_pairs)
            out = min(40, a.entity_per_input * n)
            s4.calls += 1
            s4.user_tokens += round(meta_tok + n * a.tokens_per_pair)
            s4.output_tokens += round(a.call_overhead_out + out * a.tokens_per_entity_pair)
            s4.pairs_out += round(out)

    steps = [s1, s2, s3, s4]
    for s in steps:
        _price(s, cfg)
    return steps


def estimate_crossdoc(n_docs: int, cfg: Config, a: Assumptions) -> StepEstimate:
    m = cfg.memo_datagen
    s5 = StepEstimate(
        "5 cross-document (Sonnet)", "qa_synthesis", system_tokens=_tok(P.CROSSDOC, a)
    )
    s5.calls = n_docs * m.crossdoc_anchors_per_doc
    s5.user_tokens = round(s5.calls * (m.crossdoc_candidates + 1) * a.crossdoc_tokens_per_candidate)
    s5.output_tokens = round(s5.calls * a.crossdoc_out)
    s5.pairs_out = s5.calls * 3
    _price(s5, cfg)
    return s5


def assumptions_dict(a: Assumptions) -> dict:
    return asdict(a)
