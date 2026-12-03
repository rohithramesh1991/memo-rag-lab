"""Phase 5 report data, offline: outcome classes, cost accounting, the update comparison, probes."""

import json

import pytest

from memo_rag_lab.config import load_config, load_pricing
from memo_rag_lab.report import data as D
from memo_rag_lab.report.summary import usd

CFG = load_config()


def _j(qid, system="rag", category="single_hop", **kw):
    base = {
        "system": system,
        "question_id": qid,
        "category": category,
        "ok": True,
        "abstained": False,
        "correct": False,
        "hallucinated": False,
        "correctness": 0.0,
        "fact_recall": 0.0,
    }
    return {**base, **kw}


def test_outcome_classes_are_exclusive_and_ordered():
    assert D.outcome(_j("a", ok=False)) == "failed"
    assert D.outcome(_j("a", abstained=True, hallucinated=True)) == "abstained"
    assert D.outcome(_j("a", correct=True, hallucinated=True)) == "hallucinated"
    assert D.outcome(_j("a", correct=True)) == "correct"
    assert D.outcome(_j("a")) == "partial"


def test_api_cost_skips_stage_summaries():
    evs = [
        {"system": "rag", "step": "contextualize", "model": "claude-haiku-5-5", "cost_usd": 0.2},
        {"system": "rag", "step": "contextualize", "model": "claude-haiku-5-5", "cost_usd": 0.1},
        {"system": "rag", "step": "contextualize_all", "model": None, "cost_usd": 0.3},
        {"system": "judge", "step": "judge_facts", "model": "claude-sonnet-5-5", "cost_usd": 1.0},
    ]
    assert D.api_cost(evs) == pytest.approx(1.3)
    assert D.api_cost(evs, "rag") == pytest.approx(0.3)


def test_percentile_matches_the_runner():
    assert D.percentile([], 0.5) is None
    v = list(range(1, 51))
    assert D.percentile(v, 0.5) == 25.5  # statistics.median, as runner.summarise_records
    assert D.percentile(v, 0.95) == 48


def test_cost_item_prices_gpu_two_ways():
    lc = load_pricing().local_compute
    it = D.CostItem("build", "memo", "train", 1.0, gpu_s=7200, energy_kwh=0.5).priced(
        load_pricing()
    )
    assert it["gpu_cloud_usd"] == pytest.approx(2 * lc.cloud_gpu_usd_per_hour)
    assert it["energy_usd"] == pytest.approx(0.5 * lc.electricity_usd_per_kwh)
    assert it["total_cloud_usd"] == pytest.approx(1.0 + 2 * lc.cloud_gpu_usd_per_hour)
    unsampled = D.CostItem("build", "rag", "index", 0.3, gpu_s=10).priced(load_pricing())
    assert unsampled["energy_usd"] is None


def test_cost_summary_counts_the_shared_parse_and_leaves_unsampled_energy_empty():
    p = load_pricing()
    items = [
        D.CostItem("build", "shared", "parse", 0.0, gpu_s=3600).priced(p),
        D.CostItem("build", "rag", "ingest", 0.3).priced(p),
        D.CostItem("build", "memo", "train", 0.0, gpu_s=3600, energy_kwh=0.1).priced(p),
        D.CostItem("update", "rag", "u", 0.01).priced(p),
        D.CostItem("update", "memo", "u", 0.5, energy_kwh=0.1).priced(p),
    ]
    for s, api in (("rag", 0.5), ("memo", 2.0), ("closed_book", 0.1)):
        items.append(D.CostItem("query-pre", s, "q", api, n=50).priced(p))
    c = D.cost_summary(items)
    rate = p.local_compute.cloud_gpu_usd_per_hour
    assert c["rag"]["build_total"] == pytest.approx(0.3 + rate)  # parse GPU hour included
    assert c["memo"]["build_total"] == pytest.approx(2 * rate)
    assert c["rag"]["build_energy_usd"] is None
    assert c["memo"]["update_energy_usd"] == pytest.approx(
        0.1 * p.local_compute.electricity_usd_per_kwh
    )
    assert c["rag"]["per_100_api"] == pytest.approx(1.0)
    assert c["closed_book"]["per_100_total"] == pytest.approx(0.2)


def _run(run_id, judgments, answers=()):
    return D.EvalRun(run_id, list(answers), judgments, [], {})


def test_update_experiment_counts_learning_and_regressions():
    pre = _run(
        "eval-pre-x",
        [
            _j("fr-1", category="fresh", abstained=True),
            _j("sh-1", correct=True, fact_recall=1.0),
            _j("sh-2", correct=True, fact_recall=1.0),
        ],
        [
            {"system": "rag", "question_id": "sh-1", "category": "single_hop",
             "retrieved": [{"chunk_id": "a", "doc_id": "base"}]},
            {"system": "rag", "question_id": "sh-2", "category": "single_hop",
             "retrieved": [{"chunk_id": "b", "doc_id": "base"}]},
        ],
    )  # fmt: skip
    post = _run(
        "eval-post-x",
        [
            _j("fr-1", category="fresh", correct=True, fact_recall=1.0),
            _j("sh-1", correct=False, fact_recall=0.5),
            _j("sh-2", correct=True, fact_recall=1.0),
        ],
        [
            {"system": "rag", "question_id": "sh-1", "category": "single_hop",
             "retrieved": [{"chunk_id": "n", "doc_id": "new"}]},
            {"system": "rag", "question_id": "sh-2", "category": "single_hop",
             "retrieved": [{"chunk_id": "b", "doc_id": "base"}]},
        ],
    )  # fmt: skip
    u = D.update_experiment(pre, post, "new")["rag"]
    assert u["fresh"]["correct_pre"] == 0 and u["fresh"]["correct_post"] == 1
    assert u["fresh"]["abstained_pre"] == 1
    assert u["base"]["no_longer_correct"] == ["sh-1"]
    assert u["base"]["fact_recall_pre"] == 1.0 and u["base"]["fact_recall_post"] == 0.75
    assert u["base_top5_changed"] == 1 and u["base_with_new_chunk"] == ["sh-1"]


def test_probe_rows_are_labelled_by_adapter_and_probe_set(tmp_path):
    rows = [
        {"step": "probe_base_on_paraphrase", "run_id_train": "memo-lora-v1", "questions": 200,
         "unstated_figure_recall": 0.01, "n_with_unstated_figures": 71},
        {"step": "probe_adapter_on_paraphrase", "run_id_train": "memo-lora-v2",
         "adapter": "epoch-6", "questions": 200, "unstated_figure_recall": 0.44},
        {"step": "probe_adapter_on_trained_question", "run_id_train": "memo-lora-v2",
         "adapter": "epoch-6", "questions": 200, "unstated_figure_recall": 0.6},
        {"step": "probe_adapter_on_paraphrase", "run_id_train": "memo-lora-v2-update",
         "adapter": "adapter", "questions": 50, "unstated_figure_recall": 0.63},
        {"step": "probe_adapter_on_paraphrase", "run_id_train": "memo-lora-v1",
         "questions": 200, "figure_recall": 0.5},  # no unstated metric: skipped
    ]  # fmt: skip
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "events.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    out = D.probes(tmp_path, ["p1"])
    assert [(r["probe_set"], r["order"]) for r in out] == [("base", 0), ("base", 6), ("update", 7)]
    e6 = out[1]
    assert e6["paraphrase_unstated_recall"] == 0.44 and e6["trained_unstated_recall"] == 0.6


def test_usd_keeps_small_amounts_visible():
    assert usd(None) == "-" and usd(0) == "$0"
    assert usd(0.0095) == "$0.0095"
    assert usd(0.012) == "$0.012"
    assert usd(7.284) == "$7.28"


# --- dashboard ------------------------------------------------------------------------------


def test_compact_trace_keeps_turns_questions_and_conflicts():
    from memo_rag_lab.report.dashboard import compact_trace

    trace = {
        "grounding": {"qa": [{"question": "Q1", "answer": "A1"}]},
        "entity": [
            {"turn": "1", "reasoning": "named", "decision": "exhaust", "qa": [], "known_facts": []}
        ],
        "answer": [
            {
                "turn": "1",
                "assessment": "conflict",
                "reasoning": "ask again",
                "decision": "continue",
                "qa": [{"question": "Q2", "answer": "A2"}],
                "known_facts": [{"fact": "F1"}],
                "new_memory_response_evaluation": [
                    {"contradiction_detail": "None"},
                    {"contradiction_detail": "3.6 vs 16.6"},
                ],
            }
        ],
    }
    steps = compact_trace(trace)
    assert [(st["stage"], st["turn"]) for st in steps] == [
        ("grounding", 0),
        ("entity", 1),
        ("answer", 1),
    ]
    assert steps[0]["qa"] == [["Q1", "A1"]]
    assert steps[2]["contradictions"] == ["3.6 vs 16.6"] and steps[2]["facts"] == ["F1"]
    assert compact_trace(None) == []


def test_answer_view_marks_gold_and_new_pages():
    from types import SimpleNamespace

    from memo_rag_lab.report.dashboard import answer_view

    q = SimpleNamespace(
        required_facts=[SimpleNamespace(evidence=SimpleNamespace(doc_id="d", page=55))]
    )
    a = {
        "system": "rag",
        "answer": "x",
        "ok": True,
        "retrieved": [
            {"doc_id": "d", "pages": [54], "rerank_score": 0.9},
            {"doc_id": "d", "pages": [57], "rerank_score": 0.8},
            {"doc_id": "new", "pages": [3], "rerank_score": 0.7},
        ],
        "retrieval_ms": {"a": 500.0, "b": 250.0},
    }
    v = answer_view(a, _j("q", correct=True), q, "new")
    assert [r["gold"] for r in v["retrieved"]] == [True, False, False]
    assert [r["new"] for r in v["retrieved"]] == [False, False, True]
    assert v["retrieval_s"] == 0.75 and v["outcome"] == "correct"


def test_render_cannot_close_the_data_script_early():
    from memo_rag_lab.report.dashboard import PLACEHOLDER, render

    html = render({"answer": "</script><script>alert(1)</script>"})
    assert PLACEHOLDER not in html
    blob = html.split('id="dashboard-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(blob.replace("<\/", "</"))["answer"].startswith("</script>")
