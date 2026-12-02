"""MeMo step 1: synthesise training QA pairs from the base corpus (five-step pipeline).

Steps 1-4 run per document (Haiku): 1 direct + indirect fact extraction per chunk, 2
consolidation per section group, 3 self-containment check and fix against the source text,
4 entity surfacing. Step 5 (cross-document synthesis, Sonnet) and the final assembly of
data/memo/train.jsonl and the probe set run once every document has finished steps 1-4.
Prompts are adapted from the official MeMo repository (see memo_rag_lab/memo/prompts.py).

Every unit's result is saved as it completes (data/memo/gen/<doc_id>/stepN.jsonl), so an
interrupted run resumes. The held-out filing is never read here.

    uv run python pipelines/memo/1_generate_qa.py --pilot --dry-run   # estimate, one document
    uv run python pipelines/memo/1_generate_qa.py --pilot             # run steps 1-4 on it
    uv run python pipelines/memo/1_generate_qa.py --dry-run           # estimate, all documents
    uv run python pipelines/memo/1_generate_qa.py                     # steps 1-4, all documents
    uv run python pipelines/memo/1_generate_qa.py --crossdoc --dry-run
    uv run python pipelines/memo/1_generate_qa.py --crossdoc          # step 5 (Sonnet)
    uv run python pipelines/memo/1_generate_qa.py --assemble --dry-run
    uv run python pipelines/memo/1_generate_qa.py --assemble          # train.jsonl + probe set
"""

from __future__ import annotations

import sys
import time
from typing import Annotated

import typer

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.llm import LLM
from memo_rag_lab.memo import datagen as G
from memo_rag_lab.memo.estimate import Assumptions, estimate_crossdoc, estimate_doc
from memo_rag_lab.telemetry import Telemetry, new_run_id


def _print_estimates(rows, title: str) -> tuple[float, float]:
    print(f"\n{title}")
    print(f"  {'step':<30} {'calls':>6} {'input tok':>10} {'output tok':>11} {'pairs':>7} "
          f"{'expected':>9} {'ceiling':>9}")  # fmt: skip
    tot, ceil = 0.0, 0.0
    for s in rows:
        inp = s.user_tokens + s.system_tokens * s.calls
        print(f"  {s.step:<30} {s.calls:>6} {inp:>10,} {s.output_tokens:>11,} {s.pairs_out:>7,} "
              f"${s.cost:>8.2f} ${s.ceiling:>8.2f}")  # fmt: skip
        tot += s.cost
        ceil += s.ceiling
    print(f"  {'total':<30} {sum(s.calls for s in rows):>6} {'':>10} {'':>11} {'':>7} "
          f"${tot:>8.2f} ${ceil:>8.2f}")  # fmt: skip
    return tot, ceil


def _merge(rows_per_doc):
    merged = {}
    for rows in rows_per_doc:
        for s in rows:
            m = merged.setdefault(s.step, type(s)(s.step, s.route, system_tokens=s.system_tokens))
            for f in ("calls", "user_tokens", "output_tokens", "pairs_out", "cost", "ceiling"):
                setattr(m, f, getattr(m, f) + getattr(s, f))
    return list(merged.values())


def run_doc(llm: LLM, doc, cfg, workers: int) -> list[G.StepStats]:
    m = cfg.memo_datagen
    out = G.gen_dir(cfg, doc.doc_id)
    chunks = G.load_doc_chunks(doc, cfg)
    stats = []

    units = G.step1_units(doc, chunks, cfg)
    stats.append(G.run_units(llm, units, out / "step1.jsonl", workers, G.parse_step1))
    s1 = G.step1_pairs(cfg, doc)

    units = G.step2_units(doc, chunks, s1, m.consolidation_max_pairs)
    stats.append(G.run_units(llm, units, out / "step2.jsonl", workers, G.parse_step2))
    s2, s2_chunks = G.step2_pairs(cfg, doc)

    budget = m.check_max_pairs
    units = G.step3_units(doc, chunks, s1, s2, s2_chunks, budget)
    st3 = G.run_units(llm, units, out / "step3.jsonl", workers, G.parse_step3)
    missing = G.missing_verdicts(cfg, doc)
    if missing:  # one retry pass for pairs the checker skipped
        retry = G.step3_units(doc, chunks, s1, s2, s2_chunks, budget, only=missing, suffix="r")
        r = G.run_units(llm, retry, out / "step3.jsonl", workers, G.parse_step3, prune=False)
        st3.units += r.units
        st3.cost_usd += r.cost_usd
        st3.output_tokens += r.output_tokens
        st3.cache_read_tokens += r.cache_read_tokens
        print(f"  step3 retry: {len(missing)} pairs without a verdict, {r.units} units")
    verified, verdicts = G.verified_pairs(cfg, doc)
    st3.pairs = sum(len(v) for v in verified.values())
    stats.append(st3)

    units = G.step4_units(doc, chunks, verified, m.entity_max_pairs)
    stats.append(G.run_units(llm, units, out / "step4.jsonl", workers, G.parse_step4))
    stats[-1].pairs = len(G.entity_pairs(cfg, doc))
    print(f"  verdicts: {verdicts}")
    return stats


def _embed_texts(cfg, texts: list[str]):
    from memo_rag_lab import gpu
    from memo_rag_lab.rag.index import embed, load_embedder

    gpu.apply_vram_cap()
    model = load_embedder(cfg)
    vecs = embed(model, texts, 64)
    del model
    gpu.free_gpu()
    return vecs


def run_crossdoc(cfg, base, dry_run: bool, workers: int) -> None:
    from memo_rag_lab.memo import crossdoc as X
    from memo_rag_lab.memo.estimate import StepEstimate, _price

    unfinished = [
        d.doc_id for d in base if not G.load_records(G.gen_dir(cfg, d.doc_id) / "step4.jsonl")
    ]
    if unfinished:
        print(f"Steps 1-4 not finished for {unfinished}; run them first.")
        sys.exit(1)
    pool = X.pair_pool(cfg, base)
    print(f"step 5: {len(pool):,} verified and entity pairs from {len(base)} documents; embedding")
    vecs = _embed_texts(cfg, [f"Q: {p['question']}\nA: {p['answer']}" for p in pool])
    units = X.step5_units(cfg, base, vecs, pool)
    if dry_run:
        a = Assumptions()
        est = StepEstimate("5 cross-document (Sonnet)", "qa_synthesis")
        est.calls = len(units)
        est.system_tokens = round(len(units[0].system) / a.chars_per_token)
        est.user_tokens = round(sum(len(u.user) for u in units) / a.chars_per_token)
        est.output_tokens = round(len(units) * a.crossdoc_out)
        est.pairs_out = len(units) * 3
        _price(est, cfg)
        _print_estimates([est], "Step 5 dry run (exact prompts; output assumed)")
        print(f"\nAssumption: ~{a.crossdoc_out:.0f} output tokens per call (Sonnet, effort "
              "medium). No API calls were made.")  # fmt: skip
        return
    tel = Telemetry(new_run_id("memo-crossdoc"))
    llm = LLM(cfg, telemetry=tel)
    path = G.gen_dir(cfg, "crossdoc") / "step5.jsonl"
    s = G.run_units(llm, units, path, workers, X.parse_step5)
    rejected = sum(r.get("rejected_single_doc", 0) for r in G.load_records(path).values())
    print(f"step 5: {s.units} anchors, {s.pairs:,} cross-document pairs ({rejected} rejected as "
          f"single-document), {len(s.failed)} failed, ${s.cost_usd:.3f}")  # fmt: skip
    print(f"telemetry {tel.path}")


def run_assemble(cfg, base, dry_run: bool, workers: int) -> None:
    import json

    from memo_rag_lab.memo import assemble as A

    m = cfg.memo_datagen
    pairs, n_exact = A.dedup_exact(A.collect(cfg, base))
    evalq = []
    for key in ("eval_questions", "dev_questions"):
        evalq += json.loads(cfg.paths.resolve(key).read_text(encoding="utf-8"))
    vecs = _embed_texts(cfg, [p["question"] for p in pairs] + [q["question"] for q in evalq])
    tv, ev = vecs[: len(pairs)], vecs[len(pairs) :]
    mask, best, score = A.near_duplicates(tv, ev, m.near_duplicate_cosine)
    kept = [p for p, drop in zip(pairs, mask, strict=True) if not drop]
    dropped = [
        {"question": p["question"], "eval_id": evalq[b]["id"],
         "eval_question": evalq[b]["question"], "cosine": round(float(s), 3)}
        for p, drop, b, s in zip(pairs, mask, best, score, strict=True) if drop
    ]  # fmt: skip
    probe = A.sample_probe(kept, m.probe_size, m.seed)
    units = A.probe_units(probe)
    print(f"{len(pairs) + n_exact:,} pairs collected, {n_exact} exact duplicates dropped, "
          f"{len(dropped)} near-duplicates of eval/dev questions dropped "
          f"(cosine >= {m.near_duplicate_cosine}); {len(kept):,} training pairs")  # fmt: skip
    print(f"by origin: {A.stats(kept)['by_origin']}")
    print(f"closest training question to any eval/dev question: cosine {float(score.max()):.3f}")
    for d in sorted(dropped, key=lambda x: -x["cosine"])[:5]:
        print(f"  dropped ({d['cosine']}) {d['question'][:90]}\n     ~ {d['eval_id']}: "
              f"{d['eval_question'][:90]}")  # fmt: skip
    if dry_run:
        print(f"\nprobe: {len(probe)} pairs, {len(units)} Haiku paraphrase calls (well under "
              "$0.05). No API calls were made; nothing written.")  # fmt: skip
        return
    tel = Telemetry(new_run_id("memo-assemble"))
    llm = LLM(cfg, telemetry=tel)
    path = G.gen_dir(cfg, "probe") / "paraphrases.jsonl"
    G.run_units(llm, units, path, workers, A.parse_probe)
    para = {}
    for rec in G.load_records(path).values():
        para.update(rec.get("paraphrases", {}))
    probe_rows = [
        {"probe_id": f"probe-{i:03d}", "question": para[p["qid"]], "original_question":
         p["question"], "answer": p["answer"], "qid": p["qid"], "doc_id": p["doc_id"],
         "origin": p.get("origin")}
        for i, p in enumerate(probe) if p["qid"] in para
    ]  # fmt: skip
    out = cfg.paths.resolve("memo_data")
    A.write_jsonl(out / "train.jsonl", [A.chat_record(p) for p in kept])
    A.write_jsonl(out / "probe.jsonl", probe_rows)
    (out / "stats.json").write_text(json.dumps({
        "pairs_collected": len(pairs) + n_exact, "exact_duplicates": n_exact,
        "near_duplicates": dropped, "train_pairs": len(kept), **A.stats(kept),
        "probe_pairs": len(probe_rows), "cost_usd_probe": round(llm.total_cost_usd, 4),
    }, indent=2), encoding="utf-8")  # fmt: skip
    print(f"wrote {out / 'train.jsonl'} ({len(kept):,}), probe.jsonl ({len(probe_rows)}), "
          f"stats.json; probe cost ${llm.total_cost_usd:.3f}")  # fmt: skip


def main(
    pilot: bool = typer.Option(False, help="Only the pilot document (memo_datagen.pilot_doc)"),
    docs: Annotated[list[str] | None, typer.Option(help="Only these doc_ids")] = None,
    dry_run: bool = typer.Option(False, "--dry-run", help="Estimate calls and cost; no API"),
    workers: int = typer.Option(0, help="Parallel calls (default memo_datagen.workers)"),
    crossdoc: bool = typer.Option(False, help="Run step 5 (after steps 1-4 on every document)"),
    assemble: bool = typer.Option(False, help="Write train.jsonl, probe.jsonl and stats.json"),
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    base = load_manifest().docs("base", cfg)
    if crossdoc or assemble:
        run = run_crossdoc if crossdoc else run_assemble
        run(cfg, base, dry_run, workers or cfg.memo_datagen.workers)
        return
    if pilot:
        targets = [d for d in base if d.doc_id == cfg.memo_datagen.pilot_doc]
    elif docs:
        targets = [d for d in base if d.doc_id in docs]
        missing = set(docs) - {d.doc_id for d in targets}
        if missing:
            raise typer.BadParameter(f"not base doc_ids: {sorted(missing)}")
    else:
        targets = base
    workers = workers or cfg.memo_datagen.workers

    if dry_run:
        a = Assumptions()
        per_doc = []
        for d in targets:
            chunks = G.load_doc_chunks(d, cfg)
            per_doc.append(estimate_doc(d, chunks, cfg, a))
            print(f"{d.doc_id}: {len(chunks)} chunks, {sum(c.n_tokens for c in chunks):,} tokens")
        label = "Pilot" if pilot else "Steps 1-4"
        tot, ceil = _print_estimates(_merge(per_doc), f"{label}: steps 1-4 on {len(targets)} "
                                     "document(s), Haiku 5.5 at effort low")  # fmt: skip
        if pilot:
            full = [estimate_doc(d, G.load_doc_chunks(d, cfg), cfg, a) for d in base]
            s5 = estimate_crossdoc(len(base), cfg, a)
            ftot, fceil = _print_estimates(
                [*_merge(full), s5], f"Projection for the full run ({len(base)} documents, "
                "yields measured in the pilot)"
            )  # fmt: skip
        print(
            f"\nAssumptions: {a.chars_per_token} chars/token (measured); "
            f"{a.direct_pairs_per_1k_tokens:.0f} direct + {a.indirect_pairs_per_1k_tokens:.0f} "
            f"indirect pairs per 1K chunk tokens; ~{a.tokens_per_pair:.0f} output tokens per pair; "
            f"{a.fixed_rate:.0%} of pairs rewritten and {a.drop_rate:.0%} dropped in step 3; "
            "system prompts cached after each step's first call. The ceiling has every call "
            "reach max_tokens. No API calls were made."
        )
        return

    tel = Telemetry(new_run_id("memo-datagen-pilot" if pilot else "memo-datagen"))
    llm = LLM(cfg, telemetry=tel)
    t0 = time.perf_counter()
    for d in targets:
        print(f"\n== {d.doc_id}")
        t_doc = time.perf_counter()
        for s in run_doc(llm, d, cfg, workers):
            failed = f", {len(s.failed)} FAILED" if s.failed else ""
            print(f"  {s.step}: {s.units} units ({s.done_before} done before{failed}), "
                  f"{s.pairs:,} pairs, ${s.cost_usd:.3f}, out {s.output_tokens:,} tok, "
                  f"cache read {s.cache_read_tokens:,} tok")  # fmt: skip
        print(f"  {time.perf_counter() - t_doc:.0f}s")
    print(f"\nAPI cost ${llm.total_cost_usd:.3f}; {time.perf_counter() - t0:.0f}s; "
          f"telemetry {tel.path}")  # fmt: skip


if __name__ == "__main__":
    typer.run(main)
