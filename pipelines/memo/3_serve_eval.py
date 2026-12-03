"""MeMo step 3: answer questions with the Executive-Memory protocol (System B).

Sonnet (the Executive) never sees a document: it breaks each question into sub-questions, the
memory model (Qwen2.5-3B plus the trained LoRA, in-process) answers them, and after up to three
stages (grounding, entity identification, answer seeking; see memo_rag_lab.memo.executive) the
Executive writes the final answer under the same rules and route settings as the RAG answerer.

    uv run python pipelines/memo/3_serve_eval.py --dry-run --questions data/dev_questions.json
    uv run python pipelines/memo/3_serve_eval.py --check-memory 60       # local GPU, no API
    uv run python pipelines/memo/3_serve_eval.py --questions data/dev_questions.json --show

--dry-run prints the call plan and a cost estimate without loading a model or calling the API.
--check-memory compares, on probe questions, the merged bf16 model with the unmerged 4-bit one
(agreement, speed, VRAM) and the "official" and "plain" memory prompts (I-don't-know rate,
recall), so the serving choices are made on the probe set. Answers go to
results/runs/<run_id>/answers.jsonl with every turn's sub-questions, memory answers, tokens and
timings. Fresh-category questions are skipped unless --include-fresh is given. Use --show for dev
questions only: eval answers are not for tuning.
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
from memo_rag_lab.memo.executive import (
    FINAL_ROUTE,
    PHASE_ROUTE,
    Executive,
    estimate_question_cost,
    run_protocol,
)
from memo_rag_lab.telemetry import Telemetry, new_run_id


def _p95(xs: list[float]) -> float:
    return sorted(xs)[max(0, round(0.95 * len(xs)) - 1)]


def load_questions(paths: list[Path], include_fresh: bool, ids: list[str] | None) -> list[dict]:
    qs = []
    for path in paths:
        for q in json.loads(path.read_text(encoding="utf-8")):
            if (include_fresh or q["category"] != "fresh") and (not ids or q["id"] in ids):
                qs.append({**q, "_file": path.name})
    return qs


def dry_run(cfg, qs: list[dict]) -> None:
    pc = cfg.memo_protocol
    est = estimate_question_cost(cfg)
    phase, final = cfg.route(PHASE_ROUTE), cfg.route(FINAL_ROUTE)
    print(
        f"\nPlan per question: 1 grounding turn, up to {pc.entity_turns} entity turns and "
        f"{pc.answer_turns} answer turns on {phase.model} (route {PHASE_ROUTE}, effort "
        f"{phase.effort}), then the final answer on {final.model} (route {FINAL_ROUTE}, effort "
        f"{final.effort}, same as the RAG answerer); structured outputs, system prompts cached.\n"
        f"Memory model: local ({cfg.models.memory_base} + {pc.adapter}, "
        f"{'merged bf16' if pc.merge_adapter else '4-bit + LoRA'}, prompt "
        f"'{pc.memory_prompt}'), no API cost.\n"
    )
    n = len(qs)
    for name in ("expected", "heavy", "ceiling"):
        s = est[name]
        print(
            f"  {name:<9} {s['calls']:>5} calls/question  ~{s['input_tokens']:,} in + "
            f"{s['output_tokens']:,} out tokens  ${s['cost_usd']:.3f}/question  "
            f"x {n} = ${s['cost_usd'] * n:.2f}"
        )
    a = est["assumptions"]
    print(
        f"\nAssumptions: expected = {a['entity_calls']} entity and {a['answer_calls']} answer "
        f"turns, ~{a['phase_out']:,} output tokens per phase turn (thinking included), "
        f"{a['final_out']} for the final answer; heavy = every turn budget used; ceiling = every "
        "call at max_tokens. Turns and output tokens are measured on the dev run; cached system "
        "prompts are priced as uncached input, so 'expected' runs about 1.6x high (dev run "
        "measured $0.048/question). No model was loaded and no API call made."
    )


def check_memory(cfg, adapter_dir: Path, n: int) -> None:
    """Merged vs unmerged, official vs plain prompt, on probe paraphrases. Local GPU only."""
    from memo_rag_lab.memo.memory import MemoryModel, parse_reply
    from memo_rag_lab.memo.probe_eval import summarise, token_f1

    rows = [
        json.loads(line)
        for line in (cfg.paths.resolve("memo_data") / "probe.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    rows = rows[:: max(1, len(rows) // n)][:n]  # spread over the stratified file
    qs, golds = [r["question"] for r in rows], [r["answer"] for r in rows]
    tel = Telemetry(new_run_id("memo-memcheck"))
    gpu.apply_vram_cap()
    results, answers = {}, {}
    for merge in (False, True):
        gpu.reset_peak()
        mem = MemoryModel(cfg, adapter_dir, merge=merge)
        mem.answer(qs[:2], style="plain")  # warm-up
        for style in ("plain", "official"):
            label = f"{'merged' if merge else 'unmerged'}/{style}"
            raw, stats = mem.answer(qs, temperature=0.0, style=style)
            lengths = stats.pop("lengths")
            replies = [
                parse_reply(q, r, style, k) for q, r, k in zip(qs, raw, lengths, strict=True)
            ]
            texts = [r.answer for r in replies]
            answers[label] = texts
            s = {
                **summarise(texts, golds, qs),
                **stats,
                "load_s": mem.load_s,
                "idk_rate": round(sum(r.idk for r in replies) / len(replies), 3),
            }
            if style == "official":
                s["json_answer_rate"] = round(
                    sum(r.answer != r.raw.strip() for r in replies) / len(replies), 3
                )
            results[label] = s
            tel.log(system="memo", stage="query", step="memory_check", label=label, **s)
            print(
                f"{label:<18} unstated-figure recall {s['unstated_figure_recall']:.1%}  token F1 "
                f"{s['token_f1']:.3f}  idk {s['idk_rate']:.0%}  {stats['tokens_per_s']:.0f} tok/s "
                f"({stats['wall_s']:.0f}s)  peak {stats['peak_vram_mb'] / 1024:.1f} GiB  "
                f"load {mem.load_s:.0f}s",
                flush=True,
            )
        del mem
        gpu.free_gpu()
    for style in ("plain", "official"):
        a, b = answers[f"unmerged/{style}"], answers[f"merged/{style}"]
        same = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
        f1 = statistics.mean(token_f1(x, y) for x, y in zip(a, b, strict=True))
        results[f"agreement/{style}"] = {"identical": round(same, 3), "token_f1": round(f1, 3)}
        print(f"merged vs unmerged ({style}): identical {same:.0%}, token F1 {f1:.3f}")
    out = tel.run_dir / "memory_check.json"
    out.write_text(
        json.dumps(
            {
                "adapter": str(adapter_dir),
                "n": len(qs),
                "results": results,
                "answers": answers,
                "questions": qs,
                "golds": golds,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"details: {out}")


def main(
    questions: Annotated[
        list[Path] | None, typer.Option(help="Question files (repeatable)")
    ] = None,
    dry_run_: bool = typer.Option(False, "--dry-run", help="Plan and estimate; no model, no API"),
    check_memory_: int = typer.Option(
        0, "--check-memory", help="Probe N questions: merged vs unmerged, prompt styles (no API)"
    ),
    include_fresh: bool = typer.Option(False, help="Also answer fresh-category questions"),
    ids: Annotated[list[str] | None, typer.Option("--id", help="Only these question ids")] = None,
    adapter: str | None = typer.Option(None, help="Adapter under models/ (default: config)"),
    no_merge: bool = typer.Option(False, help="Serve the 4-bit base with the LoRA unmerged"),
    show: bool = typer.Option(False, help="Print each answer next to its gold answer (dev only)"),
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    pc = cfg.memo_protocol
    adapter_dir = cfg.paths.resolve("models") / (adapter or pc.adapter)

    if check_memory_:
        if not adapter_dir.exists():
            raise typer.BadParameter(f"no adapter at {adapter_dir}")
        check_memory(cfg, adapter_dir, check_memory_)
        return
    if not questions:
        raise typer.BadParameter("--questions is required (or use --check-memory)")
    qs = load_questions(questions, include_fresh, ids)
    skipped = "" if include_fresh else " (fresh questions skipped)"
    print(f"{len(qs)} questions from {', '.join(p.name for p in questions)}{skipped}")
    if show and any("eval" in p.name for p in questions):
        print("warning: --show on eval questions; eval answers are for the record, not tuning")
    if dry_run_:
        dry_run(cfg, qs)
        return
    if not adapter_dir.exists():
        raise typer.BadParameter(f"no adapter at {adapter_dir}")

    from memo_rag_lab.llm import LLM
    from memo_rag_lab.memo.memory import MemoryModel

    tel = Telemetry(new_run_id("memo-answer"))
    llm = LLM(cfg, telemetry=tel)
    merge = pc.merge_adapter and not no_merge
    (tel.run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "adapter": str(adapter_dir),
                "merge": merge,
                "memo_protocol": pc.model_dump(),
                "routes": {r: cfg.route(r).model_dump() for r in (PHASE_ROUTE, FINAL_ROUTE)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    gpu.apply_vram_cap()
    with tel.timed(system="memo", stage="query", step="memory_load", gpu=True, merge=merge) as ev:
        mem = MemoryModel(cfg, adapter_dir, merge=merge)
        mem.ask(
            ["What was NVIDIA Corporation's total revenue in fiscal year 2026?"],
            pc.memory_temperature_grounding,
        )  # warm-up
    print(
        f"memory model ready in {ev['wall_s']:.0f}s ({'merged bf16' if merge else '4-bit + LoRA'}"
        f", prompt '{pc.memory_prompt}', peak {ev['peak_vram_mb'] / 1024:.1f} GiB)"
    )
    executive = Executive(llm, cfg)

    out_path = tel.run_dir / "answers.jsonl"
    records = []
    with out_path.open("w", encoding="utf-8") as f:
        for q in qs:
            try:
                rec = run_protocol(q["question"], executive, mem, cfg, q["id"], tel)
            except Exception as exc:  # an API error after retries: record it, keep going
                rec = {
                    "question_id": q["id"],
                    "question": q["question"],
                    "ok": False,
                    "answer": None,
                    "abstained": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rec.update(category=q["category"], source_file=q["_file"], system="memo")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            records.append(rec)
            flag = "ABSTAIN" if rec.get("abstained") else ("FAILED" if not rec["ok"] else "ok")
            t = rec.get("turns", {})
            print(
                f"  {q['id']:<11} {flag:<7} turns e{t.get('entity', 0)}/a{t.get('answer', 0)}  "
                f"memory {rec.get('memory_questions', 0)} q ({rec.get('memory_idk', 0)} idk)  "
                f"{rec.get('total_s', 0):.0f}s  ${rec.get('cost_usd', 0):.3f}",
                flush=True,
            )
            if show:
                print(f"      Q: {q['question']}\n      gold: {q['gold_answer']}")
                print(f"      MeMo: {rec['answer']}\n")

    ok = [r for r in records if r["ok"]]
    print(
        f"\n{len(records)} answered: {len(ok)} ok, {sum(bool(r['abstained']) for r in ok)} "
        f"abstained, {len(records) - len(ok)} failed"
    )
    if ok:
        lat = [r["total_s"] for r in ok]
        n_mem = sum(r["memory_questions"] for r in ok)
        idk_share = sum(r["memory_idk"] for r in ok) / max(1, n_mem)
        print(
            f"turns per question: entity {statistics.mean(r['turns']['entity'] for r in ok):.1f}"
            f", answer {statistics.mean(r['turns']['answer'] for r in ok):.1f}; memory "
            f"sub-questions {n_mem / len(ok):.1f} ({idk_share:.0%} I don't know)"
        )
        print(
            f"latency p50 {statistics.median(lat):.1f}s, p95 {_p95(lat):.1f}s (executive "
            f"{statistics.median(r['executive_s'] for r in ok):.1f}s + memory "
            f"{statistics.median(r['memory_s'] for r in ok):.1f}s median; p95 over "
            f"{len(lat)} questions is coarse)"
        )
        print(
            f"fallback-served {sum(r['fallback_used'] for r in ok)}; cache reads "
            f"{sum(r['cache_read_tokens'] for r in ok):,} tokens"
        )
    print(f"API cost ${llm.total_cost_usd:.3f}; answers {out_path}")


if __name__ == "__main__":
    typer.run(main)
