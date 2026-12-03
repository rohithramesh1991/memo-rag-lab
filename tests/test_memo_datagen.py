"""MeMo data synthesis mechanics with a fake API client (no network)."""

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from memo_rag_lab.chunking import Chunk
from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.llm import LLM
from memo_rag_lab.memo import datagen as G
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.telemetry import Telemetry


def _reply(text):
    usage = NS(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cache_creation=None,
        iterations=None,
    )
    return NS(
        model="claude-haiku-5-5",
        stop_reason="end_turn",
        stop_details=None,
        content=[NS(type="text", text=text)],
        usage=usage,
        _request_id="r",
    )


class StepClient:
    """Answers each step's system prompt with a canned structured response."""

    def __init__(self):
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **req):
        self.requests.append(req)
        system = req["system"][0]["text"]
        if system == P.DIRECT_FACTS:
            body = {"qa_pairs": [{"question": "NVIDIA FY2026 q1?", "answer": "a1"},
                                 {"question": "NVIDIA FY2026 q2?", "answer": "a2"}]}  # fmt: skip
        elif system == P.INDIRECT_FACTS:
            body = {"qa_pairs": [{"question": "NVIDIA FY2026 derived?", "answer": "d"}]}
        else:
            raise AssertionError("unexpected step")
        return _reply(json.dumps(body))


@pytest.fixture
def cfg(tmp_path):
    base = load_config()
    return base.model_copy(update={"paths": base.paths.model_copy(update={"memo_data": tmp_path})})


def _doc() -> Doc:
    return Doc(
        doc_id="t-doc",
        filing_id="t",
        company="NVIDIA Corporation",
        ticker="NVDA",
        form="10-K",
        fiscal_year=2026,
        fiscal_period="FY2026",
        period_end=date(2026, 1, 25),
        split="base",
        title="t",
        sections=[],
        path=Path("unused.pdf"),
        page_map=[1, 2],
        sha256="x",
    )


def _chunk(i: int, section: str = "Item 7. MD&A > Results", text: str = "Revenue was $1.") -> Chunk:
    return Chunk(
        chunk_id=f"t-doc-c{i:04d}",
        doc_id="t-doc",
        filing_id="t",
        company="NVIDIA Corporation",
        ticker="NVDA",
        form="10-K",
        fiscal_year=2026,
        fiscal_period="FY2026",
        split="base",
        section_path=section,
        page_start=1,
        page_end=1,
        pages=[1],
        is_table=False,
        n_tokens=len(text.split()),
        text=text,
        text_sha=f"sha{i}",
    )


def test_step1_runs_once_and_resumes(cfg, tmp_path):
    client = StepClient()
    llm = LLM(cfg, telemetry=Telemetry("t", runs_dir=tmp_path), client=client)
    doc, chunks = _doc(), [_chunk(0), _chunk(1)]
    path = G.gen_dir(cfg, doc.doc_id) / "step1.jsonl"
    units = G.step1_units(doc, chunks, cfg)
    stats = G.run_units(llm, units, path, 2, G.parse_step1)
    assert stats.ok == 4 and len(client.requests) == 4
    req = client.requests[0]
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}  # instructions cached
    assert "Company: NVIDIA Corporation" in req["messages"][0]["content"]
    pairs = G.step1_pairs(cfg, doc)
    assert [p["qid"] for p in pairs["t-doc-c0000"]] == [
        "t-doc-c0000-d01", "t-doc-c0000-d02", "t-doc-c0000-i01"]  # fmt: skip
    G.run_units(llm, units, path, 2, G.parse_step1)  # rerun: nothing left to do
    assert len(client.requests) == 4
    changed = G.step1_units(doc, [_chunk(0, text="Revenue was $2."), _chunk(1)], cfg)
    G.run_units(llm, changed, path, 2, G.parse_step1)  # edited chunk: only its 2 calls redo
    assert len(client.requests) == 6


def test_rerun_prunes_records_of_units_that_no_longer_exist(cfg, tmp_path):
    llm = LLM(cfg, telemetry=Telemetry("t", runs_dir=tmp_path), client=StepClient())
    doc = _doc()
    path = G.gen_dir(cfg, doc.doc_id) / "step1.jsonl"
    G.run_units(llm, G.step1_units(doc, [_chunk(0), _chunk(1)], cfg), path, 2, G.parse_step1)
    G.run_units(llm, G.step1_units(doc, [_chunk(0)], cfg), path, 2, G.parse_step1)
    assert set(G.load_records(path)) == {"t-doc-c0000-d", "t-doc-c0000-i"}


def test_consolidated_pairs_map_back_to_their_sources():
    u = G.Unit("step2", "g1", "t-doc", "qa_consolidate", "s", "u", G.ConsolidatedBatch,
               {"inputs": ["q-a", "q-b", "q-c"], "chunk_ids": ["c0"]})  # fmt: skip
    out = G.ConsolidatedBatch(
        consolidated_qa_pairs=[
            G.Consolidated(question="Q", answer="A", combined_from=[1, 3, 9], commonality="x")
        ]
    )
    (pair,) = G.parse_step2(u, out)["pairs"]
    assert pair["combined_from"] == ["q-a", "q-c"] and pair["qid"] == "g1-c01"


def test_verified_pairs_apply_verdicts(cfg):
    doc = _doc()
    d = G.gen_dir(cfg, doc.doc_id)
    d.mkdir(parents=True)
    pairs = [{"qid": f"t-doc-c0000-d0{i}", "question": f"q{i}", "answer": f"a{i}"}
             for i in (1, 2, 3, 4)]  # fmt: skip
    (d / "step1.jsonl").write_text(json.dumps(
        {"unit_id": "t-doc-c0000-d", "key": "k", "ok": True, "chunk_id": "t-doc-c0000",
         "pairs": pairs}) + "\n", encoding="utf-8")  # fmt: skip
    h = {p["qid"]: G.pair_hash(p["question"], p["answer"]) for p in pairs}
    verdicts = {
        "t-doc-c0000-d01": {"verdict": "pass", "question": "", "answer": "", "reason": "",
                            "pair_hash": h["t-doc-c0000-d01"]},
        "t-doc-c0000-d02": {"verdict": "fixed", "question": "NVIDIA q2?", "answer": "A2",
                            "reason": "pronoun", "pair_hash": h["t-doc-c0000-d02"]},
        "t-doc-c0000-d03": {"verdict": "drop", "question": "", "answer": "", "reason": "x",
                            "pair_hash": h["t-doc-c0000-d03"]},
        # a verdict on an earlier version of d04 (different text): must not be applied
        "t-doc-c0000-d04": {"verdict": "pass", "question": "", "answer": "", "reason": "",
                            "pair_hash": G.pair_hash("old q4", "old a4")},
    }  # fmt: skip
    (d / "step3.jsonl").write_text(json.dumps(
        {"unit_id": "t-doc-c0000-chk", "key": "k", "ok": True, "verdicts": verdicts}) + "\n",
        encoding="utf-8")  # fmt: skip
    verified, counts = G.verified_pairs(cfg, doc)
    got = {p["qid"]: (p["question"], p["answer"]) for p in verified["t-doc-c0000"]}
    assert got == {"t-doc-c0000-d01": ("q1", "a1"), "t-doc-c0000-d02": ("NVIDIA q2?", "A2")}
    assert counts == {"pass": 1, "fixed": 1, "drop": 1, "unchecked": 1}


def test_section_groups_follow_headings_and_budget():
    chunks = [_chunk(0, "Item 7 > A"), _chunk(1, "Item 7 > A"), _chunk(2, "Item 7 > A"),
              _chunk(3, "Item 7 > B")]  # fmt: skip
    counts = {c.chunk_id: 15 for c in chunks}
    groups = G.section_groups(chunks, counts, budget=40)
    assert [[c.chunk_id[-1] for c in g] for g in groups] == [["0", "1"], ["2"], ["3"]]


def test_step3_batches_and_retries_only_missing_verdicts(cfg):
    doc, chunk = _doc(), _chunk(0)
    pairs = [{"qid": f"t-doc-c0000-d{i:02d}", "question": "q", "answer": "a"} for i in range(45)]
    units = G.step3_units(doc, [chunk], {chunk.chunk_id: pairs}, {}, {}, budget=20)
    assert [len(u.payload["qids"]) for u in units] == [20, 20, 5]
    assert all(chunk.text in u.user for u in units)  # every batch carries its source text
    d = G.gen_dir(cfg, doc.doc_id)
    d.mkdir(parents=True)
    rec = {"unit_id": units[0].unit_id, "key": "k", "ok": True,
           "verdicts": {q: {"verdict": "pass"} for q in units[0].payload["qids"][:18]},
           "missing": units[0].payload["qids"][18:]}  # fmt: skip
    (d / "step3.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    missing = G.missing_verdicts(cfg, doc)
    assert missing == set(units[0].payload["qids"][18:])
    retry = G.step3_units(doc, [chunk], {chunk.chunk_id: pairs}, {}, {}, 20, missing, "r")
    assert len(retry) == 1 and set(retry[0].payload["qids"]) == missing
    assert retry[0].unit_id.endswith("-chkr0")


def test_fresh_documents_are_refused(cfg):
    fresh = _doc().model_copy(update={"split": "fresh"})
    with pytest.raises(ValueError, match="not a base document"):
        G.load_doc_chunks(fresh, cfg)
    with pytest.raises(ValueError, match="not a base document"):
        G.run_doc_steps(None, fresh, cfg, 1)  # the base pipeline's default
