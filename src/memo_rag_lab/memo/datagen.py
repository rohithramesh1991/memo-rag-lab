"""MeMo training-data synthesis over the base corpus chunks (five steps, see memo/prompts.py).

Step outputs are JSONL files under ``data/memo/gen/<doc_id>/`` (step 5 under ``gen/crossdoc/``),
one record per work unit, keyed by a hash of the unit's inputs and the prompt version, so a run
resumes where it stopped and redoes only units whose inputs changed. Every QA pair carries an id
encoding its origin (``<chunk_id>-d03``, ``<group_id>-c07``, ...).

Units: step 1 = one chunk (direct and indirect are separate calls); steps 2 and 4 = a section
group (consecutive chunks sharing their top two heading levels, packed up to a pair budget);
step 3 = the pairs of one chunk or one consolidation group, checked against its source text;
step 5 = one sampled anchor pair against its most similar pairs from other companies.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from memo_rag_lab.chunking import Chunk, load_chunks
from memo_rag_lab.config import Config, load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.llm import LLM
from memo_rag_lab.memo import prompts as P

# --- structured outputs --------------------------------------------------------


class QA(BaseModel):
    question: str
    answer: str


class QABatch(BaseModel):
    qa_pairs: list[QA]


class Consolidated(BaseModel):
    question: str
    answer: str
    combined_from: list[int]
    commonality: str


class ConsolidatedBatch(BaseModel):
    consolidated_qa_pairs: list[Consolidated]


class Verdict(BaseModel):
    number: int
    verdict: Literal["pass", "fixed", "drop"]
    question: str  # the rewritten question when fixed, else ""
    answer: str  # the rewritten answer when fixed, else ""
    reason: str  # why it failed, else ""


class VerdictBatch(BaseModel):
    verdicts: list[Verdict]


class EntityQA(BaseModel):
    entity: str
    question: str
    answer: str
    complexity: Literal["single-fact", "two-fact", "multi-fact", "relationship-traversal"]
    facts_used: list[str]


class EntityBatch(BaseModel):
    entity_surfacing_qa_pairs: list[EntityQA]


class CrossQA(BaseModel):
    type: Literal["converging_clues", "parallel_property"]
    question: str
    answer: str
    source_doc_ids: list[str]


class CrossBatch(BaseModel):
    crossdoc_qa_pairs: list[CrossQA]


class Paraphrase(BaseModel):
    number: int
    question: str


class ParaphraseBatch(BaseModel):
    paraphrases: list[Paraphrase]


# --- units -----------------------------------------------------------------------


@dataclass
class Unit:
    """One LLM call's worth of work."""

    step: str
    unit_id: str
    doc_id: str
    route: str
    system: str
    user: str
    schema: type[BaseModel]
    payload: dict[str, Any] = field(default_factory=dict)  # what the parser needs

    @property
    def key(self) -> str:
        h = hashlib.sha256(f"{P.PROMPT_VERSION}\n{self.system}\n{self.user}".encode()).hexdigest()
        return h[:16]


def gen_dir(cfg: Config, doc_id: str) -> Path:
    return cfg.paths.resolve("memo_data") / "gen" / doc_id


def _meta(doc: Doc, chunks: list[Chunk]) -> str:
    pages = sorted({p for c in chunks for p in c.pages})
    span = f"{pages[0]}-{pages[-1]}" if pages else "?"
    sections = "; ".join(dict.fromkeys(c.section_path for c in chunks if c.section_path))
    return P.metadata_block(
        doc.company, doc.form, doc.fiscal_period, str(doc.period_end), sections[:300], span
    )


def _numbered(pairs: list[dict]) -> str:
    return "\n".join(
        f"{i}. Q: {p['question']}\n   A: {p['answer']}" for i, p in enumerate(pairs, start=1)
    )


def step1_units(doc: Doc, chunks: list[Chunk], cfg: Config) -> list[Unit]:
    units = []
    for c in chunks:
        user = f"{_meta(doc, [c])}\n\n<excerpt>\n{c.text}\n</excerpt>"
        for kind, system, route in (
            ("d", P.DIRECT_FACTS, "qa_extract"),
            ("i", P.INDIRECT_FACTS, "qa_extract"),
        ):
            units.append(
                Unit(
                    "step1",
                    f"{c.chunk_id}-{kind}",
                    doc.doc_id,
                    route,
                    system,
                    user,
                    QABatch,
                    {"chunk_id": c.chunk_id, "kind": kind},
                )  # fmt: skip
            )
    return units


def section_groups(chunks: list[Chunk], counts: dict[str, int], budget: int) -> list[list[Chunk]]:
    """Consecutive chunks sharing their top two heading levels, packed up to ``budget`` pairs."""
    groups: list[list[Chunk]] = []
    cur: list[Chunk] = []
    cur_key, used = None, 0
    for c in chunks:
        key = " > ".join(c.section_path.split(" > ")[:2])
        n = counts.get(c.chunk_id, 0)
        if cur and (key != cur_key or used + n > budget):
            groups.append(cur)
            cur, used = [], 0
        cur.append(c)
        cur_key, used = key, used + n
    if cur:
        groups.append(cur)
    return groups


def _split(pairs: list[dict], budget: int) -> list[list[dict]]:
    return [pairs[i : i + budget] for i in range(0, len(pairs), budget)] or [[]]


def step2_units(doc: Doc, chunks: list[Chunk], step1: dict[str, list[dict]], budget: int):
    counts = {c.chunk_id: len(step1.get(c.chunk_id, [])) for c in chunks}
    units = []
    for gi, group in enumerate(section_groups(chunks, counts, budget)):
        pairs = [p for c in group for p in step1.get(c.chunk_id, [])]
        for si, part in enumerate(_split(pairs, budget)):
            if len(part) < 2:
                continue
            gid = f"{doc.doc_id}-g{gi:03d}{'' if si == 0 else f's{si}'}"
            user = f"{_meta(doc, group)}\n\n<qa_pairs>\n{_numbered(part)}\n</qa_pairs>"
            units.append(
                Unit(
                    "step2",
                    gid,
                    doc.doc_id,
                    "qa_consolidate",
                    P.CONSOLIDATION,
                    user,
                    ConsolidatedBatch,
                    {"inputs": [p["qid"] for p in part], "chunk_ids": [c.chunk_id for c in group]},
                )  # fmt: skip
            )
    return units


def step3_units(
    doc: Doc, chunks: list[Chunk], step1: dict[str, list[dict]], step2: dict[str, list[dict]],
    step2_chunks: dict[str, list[str]], budget: int, only: set[str] | None = None,
    suffix: str = "",
) -> list[Unit]:  # fmt: skip
    """Check-and-fix units of at most ``budget`` pairs, each with its source text.

    ``only`` restricts the units to those pair ids (the retry pass for pairs whose verdicts a
    first pass did not return); ``suffix`` keeps retry unit ids distinct.
    """
    by_id = {c.chunk_id: c for c in chunks}
    units = []
    sources: list[tuple[str, list[Chunk], list[dict]]] = [
        (cid, [by_id[cid]], pairs) for cid, pairs in step1.items() if pairs
    ]
    sources += [
        (gid, [by_id[c] for c in step2_chunks[gid]], pairs) for gid, pairs in step2.items() if pairs
    ]
    for uid, src_chunks, pairs in sources:
        if only is not None:
            pairs = [p for p in pairs if p["qid"] in only]
        text = "\n\n".join(c.text for c in src_chunks)
        for si, part in enumerate(_split(pairs, budget)):
            if not part:
                continue
            user = (
                f"{_meta(doc, src_chunks)}\n\n<source_text>\n{text}\n</source_text>\n\n"
                f"<qa_pairs>\n{_numbered(part)}\n</qa_pairs>\n\n"
                f"Return exactly one verdict for each of the {len(part)} pairs, numbered 1 to "
                f"{len(part)}."
            )
            units.append(
                Unit(
                    "step3",
                    f"{uid}-chk{suffix}{si}",
                    doc.doc_id,
                    "qa_selfcontain",
                    P.SELF_CONTAINMENT_CHECK_FIX,
                    user,
                    VerdictBatch,
                    {
                        "qids": [p["qid"] for p in part],
                        "hashes": [pair_hash(p["question"], p["answer"]) for p in part],
                    },
                )
            )
    return units


def missing_verdicts(cfg: Config, doc: Doc) -> set[str]:
    """Pair ids a step-3 unit was given but got no verdict for from any unit."""
    asked, answered = set(), set()
    for rec in load_records(gen_dir(cfg, doc.doc_id) / "step3.jsonl").values():
        if rec.get("ok"):
            answered |= set(rec["verdicts"])
            asked |= set(rec["verdicts"]) | set(rec.get("missing", []))
    return asked - answered


def step4_units(doc: Doc, chunks: list[Chunk], verified: dict[str, list[dict]], budget: int):
    counts = {c.chunk_id: len(verified.get(c.chunk_id, [])) for c in chunks}
    units = []
    for gi, group in enumerate(section_groups(chunks, counts, budget)):
        pairs = [p for c in group for p in verified.get(c.chunk_id, [])]
        for si, part in enumerate(_split(pairs, budget)):
            if len(part) < 3:
                continue
            gid = f"{doc.doc_id}-e{gi:03d}{'' if si == 0 else f's{si}'}"
            user = f"{_meta(doc, group)}\n\n<qa_pairs>\n{_numbered(part)}\n</qa_pairs>"
            units.append(
                Unit(
                    "step4",
                    gid,
                    doc.doc_id,
                    "qa_entity",
                    P.ENTITY_SURFACING,
                    user,
                    EntityBatch,
                    {"chunk_ids": [c.chunk_id for c in group]},
                )  # fmt: skip
            )
    return units


# --- running -----------------------------------------------------------------------


def load_records(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["unit_id"]] = rec
    return out


@dataclass
class StepStats:
    step: str
    units: int = 0
    done_before: int = 0
    ok: int = 0
    failed: list[str] = field(default_factory=list)
    pairs: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0


def run_units(
    llm: LLM,
    units: list[Unit],
    path: Path,
    workers: int,
    parse: Callable[[Unit, BaseModel], dict],
    log_extra: dict | None = None,
    prune: bool = True,
) -> StepStats:
    """Run every unit not already done (same unit_id and key, ok); append one record each.

    With ``prune`` the file is then rewritten to hold only these units' latest records, so
    results from units that no longer exist (an older prompt version or batching) cannot leak
    into later steps. A retry pass over a subset of units passes ``prune=False``.
    """
    stats = StepStats(units[0].step if units else "?", units=len(units))
    existing = load_records(path)
    todo = [
        u for u in units
        if not (existing.get(u.unit_id, {}).get("ok") and existing[u.unit_id]["key"] == u.key)
    ]  # fmt: skip
    stats.done_before = len(units) - len(todo)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(u: Unit) -> None:
        system = [{"type": "text", "text": u.system, "cache_control": {"type": "ephemeral"}}]
        r = llm.call(
            u.route,
            [{"role": "user", "content": u.user}],
            system=system,
            output_format=u.schema,
            run_system="memo",
            stage="ingest",
            step=f"datagen_{u.step}",
            log_fields={"doc_id": u.doc_id, "unit_id": u.unit_id, **(log_extra or {})},
        )
        ok = r.ok and r.parsed is not None
        rec = {
            "unit_id": u.unit_id,
            "key": u.key,
            "step": u.step,
            "doc_id": u.doc_id,
            "ok": ok,
            "stop_reason": r.stop_reason,
            "refusal_category": r.refusal_category,
            "parse_error": (r.parse_error or "")[:300] or None,
            "served_model": r.served_model,
            "input_tokens": r.usage.input_tokens,
            "cache_read_tokens": r.usage.cache_read_tokens,
            "output_tokens": r.usage.output_tokens,
            "cost_usd": r.cost_usd,
            **(parse(u, r.parsed) if ok else {}),
        }
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats.cost_usd += r.cost_usd or 0.0
            stats.input_tokens += r.usage.input_tokens
            stats.cache_read_tokens += r.usage.cache_read_tokens
            stats.output_tokens += r.usage.output_tokens
            if ok:
                stats.ok += 1
            else:
                stats.failed.append(u.unit_id)

    if todo:
        one(todo[0])  # writes the system-prompt cache before going parallel
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, todo[1:]))
    final = load_records(path)
    if prune and path.exists():
        current = {u.unit_id for u in units}
        kept = [rec for uid, rec in final.items() if uid in current]
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8"
        )
    stats.pairs = sum(len(final[u.unit_id].get("pairs", [])) for u in units if u.unit_id in final)
    return stats


def pair_hash(question: str, answer: str) -> str:
    return hashlib.sha256(f"{question}\n{answer}".encode()).hexdigest()[:12]


# --- parsers (model output -> stored pairs with ids) --------------------------------


def parse_step1(u: Unit, out: QABatch) -> dict:
    cid, kind = u.payload["chunk_id"], u.payload["kind"]
    return {
        "chunk_id": cid,
        "pairs": [
            {"qid": f"{cid}-{kind}{i:02d}", "question": q.question, "answer": q.answer}
            for i, q in enumerate(out.qa_pairs, start=1)
        ],
    }


def parse_step2(u: Unit, out: ConsolidatedBatch) -> dict:
    inputs = u.payload["inputs"]
    pairs = []
    for i, c in enumerate(out.consolidated_qa_pairs, start=1):
        src = [inputs[n - 1] for n in c.combined_from if 1 <= n <= len(inputs)]
        pairs.append(
            {
                "qid": f"{u.unit_id}-c{i:02d}",
                "question": c.question,
                "answer": c.answer,
                "combined_from": src,
                "commonality": c.commonality,
            }  # fmt: skip
        )
    return {"chunk_ids": u.payload["chunk_ids"], "pairs": pairs}


def parse_step3(u: Unit, out: VerdictBatch) -> dict:
    qids, hashes = u.payload["qids"], u.payload["hashes"]
    verdicts = {}
    for v in out.verdicts:
        if 1 <= v.number <= len(qids):
            verdicts[qids[v.number - 1]] = {
                "verdict": v.verdict,
                "question": v.question,
                "answer": v.answer,
                "reason": v.reason,
                "pair_hash": hashes[v.number - 1],  # the exact pair this verdict judged
            }
    return {"verdicts": verdicts, "missing": [q for q in qids if q not in verdicts]}


def parse_step4(u: Unit, out: EntityBatch) -> dict:
    return {
        "chunk_ids": u.payload["chunk_ids"],
        "pairs": [
            {
                "qid": f"{u.unit_id}-s{i:02d}",
                "question": e.question,
                "answer": e.answer,
                "entity": e.entity,
                "complexity": e.complexity,
            }  # fmt: skip
            for i, e in enumerate(out.entity_surfacing_qa_pairs, start=1)
        ],
    }


# --- reading step outputs -------------------------------------------------------------


def step1_pairs(cfg: Config, doc: Doc) -> dict[str, list[dict]]:
    """chunk_id -> step-1 pairs (direct then indirect)."""
    out: dict[str, list[dict]] = defaultdict(list)
    for rec in load_records(gen_dir(cfg, doc.doc_id) / "step1.jsonl").values():
        if rec.get("ok"):
            out[rec["chunk_id"]].extend(rec["pairs"])
    for pairs in out.values():
        pairs.sort(key=lambda p: p["qid"])
    return dict(out)


def step2_pairs(cfg: Config, doc: Doc) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    pairs, chunk_ids = {}, {}
    for rec in load_records(gen_dir(cfg, doc.doc_id) / "step2.jsonl").values():
        if rec.get("ok"):
            pairs[rec["unit_id"]] = rec["pairs"]
            chunk_ids[rec["unit_id"]] = rec["chunk_ids"]
    return pairs, chunk_ids


def verified_pairs(cfg: Config, doc: Doc) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """chunk_id -> step-1/2 pairs that passed or were fixed in step 3; plus verdict counts.

    A consolidated pair is assigned to the first chunk of its group, for grouping in step 4.
    """
    s1 = step1_pairs(cfg, doc)
    s2, s2_chunks = step2_pairs(cfg, doc)
    verdicts: dict[str, dict] = {}
    for rec in load_records(gen_dir(cfg, doc.doc_id) / "step3.jsonl").values():
        if rec.get("ok"):
            verdicts.update(rec["verdicts"])
    out: dict[str, list[dict]] = defaultdict(list)
    counts = {"pass": 0, "fixed": 0, "drop": 0, "unchecked": 0}
    candidates = [(cid, p, "step1") for cid, ps in s1.items() for p in ps]
    candidates += [(s2_chunks[g][0], p, "step2") for g, ps in s2.items() for p in ps]
    for cid, p, origin in candidates:
        v = verdicts.get(p["qid"])
        if v is None or v.get("pair_hash") != pair_hash(p["question"], p["answer"]):
            counts["unchecked"] += 1  # no verdict, or a verdict on an earlier version of it
            continue
        counts[v["verdict"]] += 1
        if v["verdict"] == "drop":
            continue
        q, a = (v["question"], v["answer"]) if v["verdict"] == "fixed" else (
            p["question"], p["answer"])  # fmt: skip
        if not q.strip() or not a.strip():
            counts["drop"] += 1
            continue
        out[cid].append({**p, "question": q, "answer": a, "origin": origin,
                         "verdict": v["verdict"]})  # fmt: skip
    return dict(out), counts


def entity_pairs(cfg: Config, doc: Doc) -> list[dict]:
    return [
        {**p, "origin": "step4"}
        for rec in load_records(gen_dir(cfg, doc.doc_id) / "step4.jsonl").values()
        if rec.get("ok")
        for p in rec["pairs"]
    ]


def load_doc_chunks(doc: Doc, cfg: Config | None = None, allow_fresh: bool = False) -> list[Chunk]:
    """A document's chunks. The fresh filing is refused unless the caller is the update
    experiment (``allow_fresh``), so it cannot slip into the base training data."""
    if doc.split != "base" and not allow_fresh:
        raise ValueError(f"{doc.doc_id} is not a base document")
    return load_chunks(doc, cfg or load_config())


def sample(items: list, k: int, seed: int) -> list:
    rng = random.Random(seed)
    return items if len(items) <= k else rng.sample(items, k)


def run_doc_steps(
    llm: LLM, doc: Doc, cfg: Config, workers: int, allow_fresh: bool = False
) -> list[StepStats]:
    """Steps 1-4 on one document, resumable (completed units are skipped on rerun)."""
    m = cfg.memo_datagen
    out = gen_dir(cfg, doc.doc_id)
    chunks = load_doc_chunks(doc, cfg, allow_fresh)
    stats = []

    units = step1_units(doc, chunks, cfg)
    stats.append(run_units(llm, units, out / "step1.jsonl", workers, parse_step1))
    s1 = step1_pairs(cfg, doc)

    units = step2_units(doc, chunks, s1, m.consolidation_max_pairs)
    stats.append(run_units(llm, units, out / "step2.jsonl", workers, parse_step2))
    s2, s2_chunks = step2_pairs(cfg, doc)

    budget = m.check_max_pairs
    units = step3_units(doc, chunks, s1, s2, s2_chunks, budget)
    st3 = run_units(llm, units, out / "step3.jsonl", workers, parse_step3)
    missing = missing_verdicts(cfg, doc)
    if missing:  # one retry pass for pairs the checker skipped
        retry = step3_units(doc, chunks, s1, s2, s2_chunks, budget, only=missing, suffix="r")
        r = run_units(llm, retry, out / "step3.jsonl", workers, parse_step3, prune=False)
        st3.units += r.units
        st3.cost_usd += r.cost_usd
        st3.output_tokens += r.output_tokens
        st3.cache_read_tokens += r.cache_read_tokens
        print(f"  step3 retry: {len(missing)} pairs without a verdict, {r.units} units")
    verified, verdicts = verified_pairs(cfg, doc)
    st3.pairs = sum(len(v) for v in verified.values())
    stats.append(st3)

    units = step4_units(doc, chunks, verified, m.entity_max_pairs)
    stats.append(run_units(llm, units, out / "step4.jsonl", workers, parse_step4))
    stats[-1].pairs = len(entity_pairs(cfg, doc))
    print(f"  verdicts: {verdicts}")
    return stats
