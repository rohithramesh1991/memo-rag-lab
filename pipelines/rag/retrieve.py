"""Query the System A index, or measure gold-evidence hit rates on a question set.

A required fact counts as retrieved at k when one of the top-k chunks from its document contains
the fact's evidence quote (normalised; a quote split across two chunks counts if either half is
found). Fresh questions are skipped: the held-out filing is not in the base index.

    uv run python pipelines/rag/retrieve.py --query "NVIDIA fiscal 2026 product warranty liability"
    uv run python pipelines/rag/retrieve.py --questions data/dev_questions.json
    uv run python pipelines/rag/retrieve.py --questions data/dev_questions.json --raw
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
from memo_rag_lab.rag.retrieve import Hit, Retriever
from memo_rag_lab.telemetry import Telemetry, new_run_id
from memo_rag_lab.textmatch import quote_in


def _found(fact: dict, hits: list[Hit]) -> bool:
    ev = fact["evidence"]
    return any(h.doc_id == ev["doc_id"] and quote_in(ev["quote"], h.text) for h in hits)


def main(
    query: Annotated[str | None, typer.Option(help="One ad-hoc query")] = None,
    questions: Annotated[
        Path | None, typer.Option(help="Question file for gold-evidence hit rates")
    ] = None,
    raw: bool = typer.Option(False, help="Use the no-context ablation table"),
    table: Annotated[str | None, typer.Option(help="Query this table by name")] = None,
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    gpu.apply_vram_cap()
    table = table or (cfg.retrieval.raw_table if raw else cfg.retrieval.table)
    retriever = Retriever(cfg, table=table)
    k_fused, k_top = cfg.retrieval.fusion_top_k, cfg.retrieval.rerank_top_k

    if query:
        res = retriever.retrieve(query)
        print(f"table {table}; {res.timings_ms}; {res.n_rerank_pairs} rerank pairs")
        for h in res.top:
            print(
                f"\n[{h.rerank_score:.3f}] fused #{h.fused_rank} {h.chunk_id} "
                f"p{h.pages[0]}-{h.pages[-1]} {h.section_path[:70]}"
            )
            if h.context:
                print(f"  context: {h.context[:200]}")
            print(f"  {h.text[:300]!r}")
        return

    if questions is None:
        raise typer.BadParameter("pass --query or --questions")
    qs = [q for q in json.loads(questions.read_text(encoding="utf-8")) if q["category"] != "fresh"]
    tel = Telemetry(new_run_id("retrieval"))
    retriever.retrieve("warm-up query")  # first call pays CUDA kernel set-up
    rows, lat = [], []
    for q in qs:
        res = retriever.retrieve(q["question"])
        facts = q["required_facts"]
        at_fused = [_found(f, res.fused) for f in facts]
        at_top = [_found(f, res.top) for f in facts]
        rows.append((q, at_fused, at_top))
        lat.append(res.timings_ms["embed_and_search"] + res.timings_ms["rerank"])
        tel.log(
            system="rag",
            stage="query",
            step="retrieve",
            question_id=q["id"],
            wall_s=round(lat[-1] / 1000, 3),
            table=table,
            facts=len(facts),
            hit_fused=sum(at_fused),
            hit_top=sum(at_top),
            rerank_pairs=res.n_rerank_pairs,
            **{f"{k}_ms": v for k, v in res.timings_ms.items()},
        )
        mark = "".join(
            "✓" if t else ("·" if f else "✗") for f, t in zip(at_fused, at_top, strict=True)
        )
        print(f"  {q['id']:<11} {q['category']:<10} facts {mark:<4} {q['question'][:70]}")

    n_facts = sum(len(f) for _, f, _ in rows)
    fact_fused = sum(sum(f) for _, f, _ in rows) / n_facts
    fact_top = sum(sum(t) for _, _, t in rows) / n_facts
    all_fused = sum(all(f) for _, f, _ in rows) / len(rows)
    all_top = sum(all(t) for _, _, t in rows) / len(rows)
    print(f"\ntable '{table}', {len(rows)} questions, {n_facts} required facts")
    print(f"  fact recall      @{k_fused}: {fact_fused:.0%}   @{k_top}: {fact_top:.0%}")
    print(f"  all facts found  @{k_fused}: {all_fused:.0%}   @{k_top}: {all_top:.0%}")
    print(
        f"  retrieval latency p50 {statistics.median(lat):.0f} ms, max {max(lat):.0f} ms "
        "(embed + hybrid search + rerank, warm)"
    )
    print("  legend: ✓ in top-5, · in top-25 only, ✗ missed")
    print(f"telemetry: {tel.path}")


if __name__ == "__main__":
    typer.run(main)
