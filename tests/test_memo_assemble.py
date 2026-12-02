import numpy as np

from memo_rag_lab.memo import assemble as A
from memo_rag_lab.memo import crossdoc as X
from memo_rag_lab.memo.datagen import CrossBatch, CrossQA, Unit


def test_step5_keeps_only_pairs_spanning_two_documents():
    u = Unit("step5", "x-a", "nvda", "qa_synthesis", "s", "u", CrossBatch,
             {"anchor_doc": "nvda", "candidate_docs": ["amd", "intc"]})  # fmt: skip
    out = CrossBatch(
        crossdoc_qa_pairs=[
            CrossQA(
                type="parallel_property", question="q1", answer="a1", source_doc_ids=["nvda", "amd"]
            ),  # fmt: skip
            CrossQA(type="converging_clues", question="q2", answer="a2", source_doc_ids=["nvda"]),
            CrossQA(
                type="converging_clues", question="q3", answer="a3", source_doc_ids=["nvda", "avgo"]
            ),  # avgo was not shown to the model  # fmt: skip
        ]
    )
    res = X.parse_step5(u, out)
    assert [p["question"] for p in res["pairs"]] == ["q1"]
    assert res["rejected_single_doc"] == 2


def test_step5_candidates_come_from_other_companies_only(monkeypatch):
    from memo_rag_lab.config import load_config

    cfg = load_config()
    pool = [
        {"qid": f"{t}-{i}", "question": f"{t} q{i}", "answer": "a", "doc_id": f"{t}-doc",
         "ticker": t, "origin": "step4" if i == 0 else "step1"}
        for t in ("NVDA", "AMD") for i in range(3)
    ]  # fmt: skip
    vecs = np.eye(len(pool), dtype=np.float32) + 0.1
    docs = [type("D", (), {"doc_id": "NVDA-doc"})()]
    units = X.step5_units(cfg, docs, vecs, pool)
    assert units and all("[Doc AMD-doc]" in u.user for u in units)
    assert all("Q: NVDA" not in u.user.split("<candidates>")[1] for u in units)


def test_assembly_dedups_and_filters_near_duplicates():
    pairs = [
        {"qid": "a", "doc_id": "d", "question": "What was NVIDIA's revenue?", "answer": "x"},
        {"qid": "b", "doc_id": "d", "question": "what was NVIDIA's revenue", "answer": "y"},
    ]
    kept, n = A.dedup_exact(pairs)
    assert n == 1 and kept[0]["qid"] == "a"
    train = np.array([[1.0, 0.0], [0.0, 1.0]])
    evalv = np.array([[0.96, 0.28]])
    mask, best, score = A.near_duplicates(train, evalv, 0.9)
    assert mask.tolist() == [True, False] and best.tolist() == [0, 0]


def test_probe_sample_covers_every_source():
    pairs = [{"qid": f"{d}-{o}-{i}", "doc_id": d, "origin": o, "question": "q", "answer": "a"}
             for d in ("d1", "d2") for o in ("step1", "step4") for i in range(10)]  # fmt: skip
    probe = A.sample_probe(pairs, 8, seed=1)
    assert len(probe) == 8
    assert {(p["doc_id"], p["origin"]) for p in probe} == {
        ("d1", "step1"), ("d1", "step4"), ("d2", "step1"), ("d2", "step4")}  # fmt: skip
    rec = A.chat_record(probe[0])
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant"]
