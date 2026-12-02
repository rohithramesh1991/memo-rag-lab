"""Answer questions with System A: retrieve (hybrid + rerank) and answer with Sonnet.

Fresh-category questions are skipped unless --include-fresh is given: the held-out filing only
enters the index through pipelines/rag/update.py.

    uv run python pipelines/rag/answer.py --dry-run --questions data/dev_questions.json
    uv run python pipelines/rag/answer.py --questions data/dev_questions.json --show
    uv run python pipelines/rag/answer.py --questions data/eval_questions.json

--dry-run runs retrieval locally to assemble the exact prompts, then prints call count, token and
cost estimates without contacting the API. Answers go to results/runs/<run_id>/answers.jsonl.
Correctness is scored later by eval/judge.py; this script reports only mechanics (abstentions,
citations, latency, cost). Use --show for dev questions only: eval answers are not for tuning.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Annotated

import typer

from memo_rag_lab import gpu
from memo_rag_lab.config import load_config
from memo_rag_lab.llm import LLM
from memo_rag_lab.rag.answer import ROUTE, answer_question, build_messages, estimate_cost
from memo_rag_lab.rag.retrieve import Retriever
from memo_rag_lab.telemetry import Telemetry, new_run_id

CHARS_PER_TOKEN = 3.1  # measured on this corpus
CHARS_PER_TOKEN_HIGH = 2.35  # dense table text
OUTPUT_TOKENS_EST = 300  # short cited answer plus light thinking at effort low


def _p95(xs: list[float]) -> float:
    return sorted(xs)[max(0, round(0.95 * len(xs)) - 1)]


def main(
    questions: Annotated[list[Path], typer.Option(help="Question files (repeatable)")],
    dry_run: bool = typer.Option(False, "--dry-run", help="Retrieve and estimate; no API calls"),
    include_fresh: bool = typer.Option(False, help="Also answer fresh-category questions"),
    show: bool = typer.Option(False, help="Print each answer next to its gold answer"),
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    qs = []
    for path in questions:
        for q in json.loads(path.read_text(encoding="utf-8")):
            if include_fresh or q["category"] != "fresh":
                qs.append({**q, "_file": path.name})
    skipped = "" if include_fresh else " (fresh questions skipped)"
    print(f"{len(qs)} questions from {', '.join(p.name for p in questions)}{skipped}")

    gpu.apply_vram_cap()
    retriever = Retriever(cfg)
    retriever.retrieve("warm-up query")

    if dry_run:
        route = cfg.route(ROUTE)
        by_file: dict[str, list[int]] = {}
        for q in qs:
            res = retriever.retrieve(q["question"])
            msgs = build_messages(q["question"], res.top)
            by_file.setdefault(q["_file"], []).append(len(msgs[0]["content"]))
        print(
            f"\nPlan: {len(qs)} calls to {route.model} (route {ROUTE}, effort {route.effort}, "
            f"max_tokens {route.max_tokens or cfg.llm.default_max_tokens:,}), structured output, "
            "one call per question, top-5 reranked chunks per prompt\n"
        )
        all_chars = [c for cs in by_file.values() for c in cs]
        for name, chars in [*by_file.items(), ("total", all_chars)]:
            tok, exp, ceil = estimate_cost(chars, cfg, CHARS_PER_TOKEN, OUTPUT_TOKENS_EST)
            _, exp_hi, _ = estimate_cost(chars, cfg, CHARS_PER_TOKEN_HIGH, OUTPUT_TOKENS_EST)
            print(
                f"  {name:<22} {len(chars):>3} questions  ~{tok // max(len(chars), 1):,} input "
                f"tokens each  expected ${exp:.2f} (dense ${exp_hi:.2f})  ceiling ${ceil:.2f}"
            )
        print(
            f"\nAssumptions: 3.1 chars/token (2.35 dense), ~{OUTPUT_TOKENS_EST} output tokens per "
            "answer; the ceiling has every call reach max_tokens. A call served by the "
            "claude-sonnet-5 fallback costs the same. No API calls were made."
        )
        return

    tel = Telemetry(new_run_id("rag-answer"))
    llm = LLM(cfg, telemetry=tel)
    out_path = tel.run_dir / "answers.jsonl"
    records = []
    with out_path.open("w", encoding="utf-8") as f:
        for q in qs:
            res = retriever.retrieve(q["question"])
            rec = answer_question(llm, q["question"], res, q["id"])
            rec.update(category=q["category"], source_file=q["_file"], system="rag")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records.append(rec)
            flag = "ABSTAIN" if rec["abstained"] else ("FAILED" if not rec["ok"] else "ok")
            print(f"  {q['id']:<11} {flag:<7} cites {len(rec['citations'])} "
                  f"(invalid {len(rec['invalid_citations'])})", flush=True)  # fmt: skip
            if show:
                print(f"      Q: {q['question']}\n      gold: {q['gold_answer']}")
                print(f"      RAG:  {rec['answer']}\n")

    ok = [r for r in records if r["ok"]]
    lat = [
        r["retrieval_ms"]["embed_and_search"] / 1000
        + r["retrieval_ms"]["rerank"] / 1000
        + r["generation_s"]
        for r in records
    ]
    n_abstained = sum(bool(r["abstained"]) for r in ok)
    n_failed = len(records) - len(ok)
    print(f"\n{len(records)} answered: {len(ok)} ok, {n_abstained} abstained, "
          f"{n_failed} failed (refusal, truncation or parse error)")  # fmt: skip
    n_cites = sum(len(r["citations"]) for r in ok)
    n_bad = sum(len(r["invalid_citations"]) for r in ok)
    print(f"citations {n_cites}, outside the retrieved pages {n_bad}; "
          f"fallback-served {sum(r['fallback_used'] for r in records)}")  # fmt: skip
    print(f"end-to-end latency p50 {statistics.median(lat):.2f}s, p95 {_p95(lat):.2f}s "
          f"(p95 over {len(lat)} questions is coarse)")  # fmt: skip
    print(f"API cost ${llm.total_cost_usd:.3f}; answers {out_path}")


if __name__ == "__main__":
    typer.run(main)
