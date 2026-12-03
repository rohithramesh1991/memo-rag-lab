"""MeMo update experiment, offline: replay sampling, file locations and step-5 candidates."""

from datetime import date
from pathlib import Path

import numpy as np

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.memo import update as U
from memo_rag_lab.memo.crossdoc import step5_units

CFG = load_config()


def test_replay_count_and_sample():
    assert U.replay_count(100, 2.0, 10_000) == 200
    assert U.replay_count(100, 2.0, 50) == 50
    assert U.replay_count(100, 0.0, 10_000) == 0
    rows = [{"messages": [i], "meta": {"qid": str(i)}} for i in range(1000)]
    a, b = U.replay_sample(rows, 50, 7), U.replay_sample(rows, 50, 7)
    assert a == b and len(a) == 50 and all(r["meta"]["replay"] for r in a)
    assert len({r["meta"]["qid"] for r in a}) == 50
    assert "replay" not in rows[0]["meta"]  # the originals are not modified


def test_training_steps():
    assert U.training_steps(3591, 16, 6) == 225 * 6


def test_update_files_stay_out_of_the_base_training_data():
    p = U.update_paths(CFG, "nvda-10q-fy2027q2")
    base = CFG.paths.resolve("memo_data")
    assert p.root == base / "update" / "nvda-10q-fy2027q2"
    for f in (p.train, p.probe, p.new_pairs, p.stats, p.probe_paraphrases):
        assert f.parent == p.root
        assert f != base / "train.jsonl" and f != base / "probe.jsonl"
    assert p.crossdoc.parent.name == "crossdoc-update-nvda-10q-fy2027q2"


def _doc(doc_id: str, ticker: str, split: str = "base") -> Doc:
    return Doc(
        doc_id=doc_id,
        filing_id=doc_id,
        company=ticker,
        ticker=ticker,
        form="10-K",
        fiscal_year=2026,
        fiscal_period="FY2026",
        period_end=date(2026, 1, 25),
        split=split,
        title=doc_id,
        sections=[],
        path=Path(f"{doc_id}.pdf"),
        page_map=[1],
        sha256=None,
    )


def _pool():
    pool, vecs = [], []
    for i, (doc_id, ticker) in enumerate(
        [("nvda-10q", "NVDA"), ("nvda-10k", "NVDA"), ("amd-10k", "AMD"), ("nvda-10q", "NVDA")]
    ):
        pool.append(
            {
                "qid": f"q{i}",
                "question": f"Q{i}",
                "answer": f"A{i}",
                "doc_id": doc_id,
                "ticker": ticker,
                "origin": "step1",
            }
        )
        vecs.append([1.0, 0.1 * i])
    v = np.array(vecs)
    return pool, v / np.linalg.norm(v, axis=1, keepdims=True)


def test_update_step5_takes_same_company_candidates_from_other_documents():
    pool, vecs = _pool()
    fresh = _doc("nvda-10q", "NVDA", "fresh")
    units = step5_units(
        CFG, [fresh], vecs, pool, exclude="doc_id", anchors_per_doc=2, system=P.CROSSDOC_UPDATE
    )
    assert units and all(u.system == P.CROSSDOC_UPDATE for u in units)
    for u in units:
        assert u.payload["anchor_doc"] == "nvda-10q"
        assert set(u.payload["candidate_docs"]) == {"nvda-10k", "amd-10k"}  # not its own doc


def test_base_step5_still_excludes_the_anchor_company():
    pool, vecs = _pool()
    units = step5_units(CFG, [_doc("nvda-10q", "NVDA")], vecs, pool, anchors_per_doc=2)
    assert units and all(u.system == P.CROSSDOC for u in units)
    assert all(u.payload["candidate_docs"] == ["amd-10k"] for u in units)
