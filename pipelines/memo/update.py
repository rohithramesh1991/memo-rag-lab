"""System B update: teach the memory model one newly added filing, timed and costed end to end.

Steps, each logged to telemetry (system "memo", stage "update"):
  1. parse     Docling on the GPU, always from the PDF (no cached parse), so timing is honest
  2. chunk     the same structure-aware chunks as the base corpus
  3. steps1-4  fact extraction, consolidation, self-containment check, entity surfacing (Haiku)
  4. step5     cross-document pairs: the new filing's anchors against every base document's pairs,
               the same company's 10-K included (Sonnet, prompt CROSSDOC_UPDATE)
  5. assemble  exact dedup, eval/dev near-duplicate filter, a held-out paraphrased probe of the new
               pairs (Haiku), and a replayed sample of the original training pairs
  6. train     continue training the served adapter (memo_protocol.adapter) on new + replay pairs;
               the pre-update adapter stays untouched; output in models/<memo_update.run_id>/

    uv run python pipelines/memo/update.py --dry-run   # chunk locally, estimate API cost and hours
    uv run python pipelines/memo/update.py             # the update experiment (needs a go-ahead)

Data steps resume from disk, and training resumes from its last checkpoint, so a crash or sleep
loses little; a resumed run under-reports time and cost, so report the first complete run. Probe
afterwards (local, no API):

    uv run python pipelines/memo/2_train_lora.py --probe --run-id memo-lora-v2-update --skip-base \\
        --probe-file data/memo/update/nvda-10q-fy2027q2/probe.jsonl      # learning
    uv run python pipelines/memo/2_train_lora.py --probe --run-id memo-lora-v2-update --skip-base
                                                                         # forgetting
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from memo_rag_lab import gpu
from memo_rag_lab.chunking import chunk_doc, load_chunks
from memo_rag_lab.config import Config, load_config, load_pricing
from memo_rag_lab.corpus import Doc, load_manifest
from memo_rag_lab.llm import LLM
from memo_rag_lab.memo import assemble as A
from memo_rag_lab.memo import datagen as G
from memo_rag_lab.memo import prompts as P
from memo_rag_lab.memo import update as U
from memo_rag_lab.memo.estimate import Assumptions, StepEstimate, _price, _tok, estimate_doc
from memo_rag_lab.parsing import parse_from_pdf, parsed_dir
from memo_rag_lab.telemetry import Telemetry, new_run_id

Opt = typer.Option
S_PER_STEP_FALLBACK = 3.22  # memo-lora-v2, micro 8 x accum 2


def resolve_fresh(doc_id: str) -> tuple[Doc, list[Doc]]:
    manifest = load_manifest()
    known = {d.doc_id: d for d in manifest.docs()}
    if doc_id not in known:
        raise typer.BadParameter(f"{doc_id} is not in the manifest")
    doc = known[doc_id]
    if doc.split == "base":
        raise typer.BadParameter(f"{doc_id} is a base document; the adapter already learned it")
    return doc, manifest.docs("base")


def s_per_step(cfg: Config) -> float:
    run = cfg.memo_protocol.adapter.split("/")[0]
    path = cfg.paths.resolve("models") / run / "train_summary.json"
    if not path.exists():
        return S_PER_STEP_FALLBACK
    s = json.loads(path.read_text(encoding="utf-8"))
    return s["wall_s"] / max(1, s["global_steps"] - s.get("start_step", 0))


def dry_run(cfg: Config, doc: Doc) -> None:
    """Chunk the addendum from its existing parse (local) and estimate the update."""
    mu, lc, a = cfg.memo_update, cfg.lora, Assumptions()
    if not (parsed_dir(doc, cfg) / "docling.json").exists():
        print(f"{doc.doc_id} has no parse yet; run scripts/parse_corpus.py first for the estimate")
        sys.exit(1)
    meta = chunk_doc(doc, cfg)
    chunks = load_chunks(doc, cfg)
    steps = estimate_doc(doc, chunks, cfg, a)
    s5 = StepEstimate("5 cross-document (Sonnet)", "qa_synthesis")
    s5.system_tokens = _tok(P.CROSSDOC_UPDATE, a)
    s5.calls = mu.crossdoc_anchors
    s5.user_tokens = round(
        s5.calls * (cfg.memo_datagen.crossdoc_candidates + 1) * a.crossdoc_tokens_per_candidate
    )
    s5.output_tokens = round(s5.calls * a.crossdoc_out)
    s5.pairs_out = s5.calls * 2  # base run: 323 pairs from 160 anchors
    _price(s5, cfg)
    probe = StepEstimate("probe paraphrases (Haiku)", "qa_probe")
    probe.calls = -(-mu.probe_size // 20)
    probe.system_tokens = _tok(P.PROBE_PARAPHRASE, a)
    probe.user_tokens = mu.probe_size * 60
    probe.output_tokens = probe.calls * 1500
    _price(probe, cfg)
    rows = [*steps, s5, probe]
    print(f"{doc.doc_id}: {len(doc.page_map)} pages, {meta['n_chunks']} chunks "
          f"({meta['n_table_chunks']} with tables), {meta['tokens_total']:,} tokens "
          f"(chunked from the existing parse; the real run re-parses from the PDF)\n")  # fmt: skip
    print(f"  {'step':<34} {'calls':>5} {'output tok':>10} {'pairs':>6} {'expected':>9} "
          f"{'ceiling':>9}")  # fmt: skip
    for r in rows:
        print(f"  {r.step:<34} {r.calls:>5} {r.output_tokens:>10,} {r.pairs_out:>6} "
              f"${r.cost:>8.2f} ${r.ceiling:>8.2f}")  # fmt: skip
    cost, ceiling = sum(r.cost for r in rows), sum(r.ceiling for r in rows)
    print(f"  {'total API':<34} {sum(r.calls for r in rows):>5} {'':>10} {'':>6} "
          f"${cost:>8.2f} ${ceiling:>8.2f}")  # fmt: skip

    # The trained pairs are the verified ones (steps 1-2 after the step-3 check), entity pairs
    # (step 4) and cross-document pairs (step 5).
    verified = next(r.pairs_out for r in steps if r.step.startswith("3"))
    entity = next((r.pairs_out for r in steps if r.step.startswith("4")), 0)
    n_new = verified + entity + s5.pairs_out
    old = sum(1 for _ in (cfg.paths.resolve("memo_data") / "train.jsonl").open(encoding="utf-8"))
    n_replay = U.replay_count(n_new, mu.replay_ratio, old)
    effective = lc.per_device_batch_size * lc.grad_accum_steps
    n_steps = U.training_steps(n_new + n_replay, effective, mu.epochs)
    sps = s_per_step(cfg)
    hours = n_steps * sps / 3600
    lcp = load_pricing().local_compute
    kwh = lcp.gpu_board_power_w * 0.95 * hours / 1000  # training drew ~130 W on a 135 W board
    print(f"\ntraining: ~{n_new:,} new pairs + {n_replay:,} replayed (ratio {mu.replay_ratio}) x "
          f"{mu.epochs} epochs = ~{n_steps:,} steps at {sps:.2f} s/step ≈ {hours:.1f} h, "
          f"≈{kwh:.2f} kWh (${kwh * lcp.electricity_usd_per_kwh:.2f}; cloud-GPU equivalent "
          f"${hours * lcp.cloud_gpu_usd_per_hour:.2f}); starts from {cfg.memo_protocol.adapter}, "
          f"writes models/{mu.run_id}/")  # fmt: skip
    print("\nPair yields use the base-run rates (a 10-Q may differ). Plus a few minutes of "
          "parsing, embedding and model loading. No API calls were made; the addendum's chunks "
          "were written next to its parse, nothing else.")  # fmt: skip


def run_step5(cfg: Config, llm: LLM, doc: Doc, base: list[Doc], workers: int, path: Path):
    from memo_rag_lab.memo import crossdoc as X
    from memo_rag_lab.rag.index import embed_texts

    pool = X.pair_pool(cfg, [*base, doc])
    vecs = embed_texts(cfg, [f"Q: {p['question']}\nA: {p['answer']}" for p in pool])
    units = X.step5_units(cfg, [doc], vecs, pool, exclude="doc_id",
                          anchors_per_doc=cfg.memo_update.crossdoc_anchors,
                          system=P.CROSSDOC_UPDATE)  # fmt: skip
    return G.run_units(llm, units, path, workers, X.parse_step5)


def assemble(cfg: Config, llm: LLM, doc: Doc, paths: U.UpdatePaths, workers: int) -> dict:
    from memo_rag_lab.memo.training import load_chat_rows
    from memo_rag_lab.rag.index import embed_texts

    mu = cfg.memo_update
    pairs, n_exact = A.dedup_exact(U.new_pairs(cfg, doc, paths.crossdoc))
    evalq = []
    for key in ("eval_questions", "dev_questions"):
        evalq += json.loads(cfg.paths.resolve(key).read_text(encoding="utf-8"))
    vecs = embed_texts(cfg, [p["question"] for p in pairs] + [q["question"] for q in evalq])
    tv, ev = vecs[: len(pairs)], vecs[len(pairs) :]
    mask, best, score = A.near_duplicates(tv, ev, cfg.memo_datagen.near_duplicate_cosine)
    kept = [p for p, drop in zip(pairs, mask, strict=True) if not drop]
    dropped = [
        {"question": p["question"], "eval_id": evalq[b]["id"],
         "eval_question": evalq[b]["question"], "cosine": round(float(s), 3)}
        for p, drop, b, s in zip(pairs, mask, best, score, strict=True) if drop
    ]  # fmt: skip
    probe = A.sample_probe(kept, mu.probe_size, cfg.memo_datagen.seed)
    G.run_units(llm, A.probe_units(probe), paths.probe_paraphrases, workers, A.parse_probe)
    para: dict[str, str] = {}
    for rec in G.load_records(paths.probe_paraphrases).values():
        para.update(rec.get("paraphrases", {}))
    probe_rows = [
        {"probe_id": f"probe-upd-{i:03d}", "question": para[p["qid"]], "original_question":
         p["question"], "answer": p["answer"], "qid": p["qid"], "doc_id": p["doc_id"],
         "origin": p.get("origin")}
        for i, p in enumerate(probe) if p["qid"] in para
    ]  # fmt: skip
    old = load_chat_rows(cfg.paths.resolve("memo_data") / "train.jsonl")
    replay = U.replay_sample(old, U.replay_count(len(kept), mu.replay_ratio, len(old)),
                             cfg.memo_datagen.seed)  # fmt: skip
    new_rows = [A.chat_record(p) for p in kept]
    paths.root.mkdir(parents=True, exist_ok=True)
    A.write_jsonl(paths.new_pairs, new_rows)
    A.write_jsonl(paths.train, new_rows + replay)
    A.write_jsonl(paths.probe, probe_rows)
    stats = {
        "doc_id": doc.doc_id,
        "pairs_collected": len(pairs) + n_exact,
        "exact_duplicates": n_exact,
        "near_duplicates": dropped,
        "new_pairs": len(kept),
        "replay_pairs": len(replay),
        "train_rows": len(new_rows) + len(replay),
        **A.stats(kept),
        "probe_pairs": len(probe_rows),
    }
    paths.stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def train(cfg: Config, tel: Telemetry, paths: U.UpdatePaths) -> dict:
    from datasets import Dataset

    from memo_rag_lab.memo.training import (
        EpochExport,
        TelemetryCallback,
        build_model,
        latest_checkpoint,
        load_rows,
        make_trainer,
    )

    mu, lc = cfg.memo_update, cfg.lora
    models = cfg.paths.resolve("models")
    init = models / cfg.memo_protocol.adapter
    out = models / mu.run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(cfg, paths.train)
    resume = latest_checkpoint(out) is not None
    cap = gpu.apply_vram_cap()
    gpu.reset_peak()
    model, tok = build_model(cfg, init_adapter=init)
    trainer = make_trainer(cfg, model, tok, Dataset.from_list(rows), out,
                           lc.per_device_batch_size, lc.grad_accum_steps,
                           callbacks=[TelemetryCallback(tel, mu.run_id),
                                      EpochExport(out, tok, tel, mu.run_id)],
                           epochs=mu.epochs)  # fmt: skip
    print(f"   training {len(rows):,} rows from {init} for {mu.epochs} epochs -> {out}"
          f"{' (resuming)' if resume else ''}")  # fmt: skip
    with gpu.PowerSampler(cfg.gpu.device) as power:
        t0 = time.perf_counter()
        result = trainer.train(resume_from_checkpoint=resume or None)
        trainer.save_model(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        wall = time.perf_counter() - t0
    lcp = load_pricing().local_compute
    summary = {
        "run_id": mu.run_id,
        "base_model": cfg.models.memory_base,
        "continued_from_adapter": str(init),
        "train_file_sha256": hashlib.sha256(paths.train.read_bytes()).hexdigest(),
        "examples": len(rows),
        "lora": {**lc.model_dump(), "epochs": mu.epochs},
        "replay_ratio": mu.replay_ratio,
        "global_steps": result.global_step,
        "train_loss": result.training_loss,
        "wall_s": round(wall, 1),
        "tokens_seen": trainer.state.num_input_tokens_seen,
        "tokens_per_s": round(trainer.state.num_input_tokens_seen / max(wall, 1), 1),
        "peak_vram_mb": round(gpu.peak_vram_mb(), 1),
        "peak_reserved_mb": round(gpu.peak_reserved_mb(), 1),
        "vram_cap_gib": cap["cap_gib"],
        "power_mean_w": power.mean_w,
        "energy_kwh": power.kwh,
        "energy_cost_usd": power.kwh * lcp.electricity_usd_per_kwh if power.kwh else None,
        "cloud_equivalent_usd": wall / 3600 * lcp.cloud_gpu_usd_per_hour,
        "resumed": resume,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del trainer, model
    gpu.free_gpu()
    return summary


def main(
    doc_id: Annotated[
        str | None, Opt(help="Fresh manifest doc (default memo_update.doc_id)")
    ] = None,
    dry_run_: Annotated[bool, Opt("--dry-run", help="Estimate only; no API, no training")] = False,
    workers: Annotated[int, Opt(help="Parallel API calls (default memo_datagen.workers)")] = 0,
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    doc, base = resolve_fresh(doc_id or cfg.memo_update.doc_id)
    if dry_run_:
        dry_run(cfg, doc)
        return
    workers = workers or cfg.memo_datagen.workers
    paths = U.update_paths(cfg, doc.doc_id)
    tel = Telemetry(new_run_id("memo-update"))
    llm = LLM(cfg, telemetry=tel)
    times: dict[str, float] = {}
    costs: dict[str, float] = {}
    t_all = time.perf_counter()

    def mark(step: str, ev: dict, cost_before: float) -> None:
        times[step] = ev["wall_s"]
        costs[step] = round(llm.total_cost_usd - cost_before, 5)

    print(f"MeMo update with {doc.doc_id} ({len(doc.page_map)} pages, {doc.path})")
    gpu.apply_vram_cap()
    c0 = llm.total_cost_usd
    with tel.timed(system="memo", stage="update", step="parse", gpu=True, doc_id=doc.doc_id) as ev:
        pmeta = parse_from_pdf(doc, cfg)
    mark("parse", ev, c0)
    print(f"1. parse: {pmeta['n_pages']} pages, {pmeta['n_tables']} tables, {ev['wall_s']:.1f}s")

    with tel.timed(system="memo", stage="update", step="chunk", doc_id=doc.doc_id) as ev:
        cmeta = chunk_doc(doc, cfg)
    mark("chunk", ev, c0)
    print(f"2. chunk: {cmeta['n_chunks']} chunks, {ev['wall_s']:.1f}s")

    c0 = llm.total_cost_usd
    with tel.timed(system="memo", stage="update", step="steps1-4", doc_id=doc.doc_id) as ev:
        stats = G.run_doc_steps(llm, doc, cfg, workers, allow_fresh=True)
        failed = sum(len(s.failed) for s in stats)
        ev.update(failed_units=failed, cost_usd=round(llm.total_cost_usd - c0, 5))
    mark("steps1-4", ev, c0)
    pairs = ", ".join(f"{s.step} {s.pairs:,}" for s in stats)
    print(f"3. steps 1-4: {pairs} pairs; {failed} failed units; ${costs['steps1-4']:.3f}, "
          f"{ev['wall_s']:.0f}s")  # fmt: skip

    c0 = llm.total_cost_usd
    with tel.timed(system="memo", stage="update", step="step5", gpu=True, doc_id=doc.doc_id) as ev:
        s5 = run_step5(cfg, llm, doc, base, workers, paths.crossdoc)
        ev.update(pairs=s5.pairs, failed_units=len(s5.failed))
    mark("step5", ev, c0)
    print(f"4. step 5: {s5.units} anchors, {s5.pairs} cross-document pairs, {len(s5.failed)} "
          f"failed; ${costs['step5']:.3f}, {ev['wall_s']:.0f}s")  # fmt: skip

    c0 = llm.total_cost_usd
    with tel.timed(system="memo", stage="update", step="assemble", gpu=True) as ev:
        st = assemble(cfg, llm, doc, paths, workers)
        ev.update(new_pairs=st["new_pairs"], replay_pairs=st["replay_pairs"],
                  near_duplicates=len(st["near_duplicates"]))  # fmt: skip
    mark("assemble", ev, c0)
    print(f"5. assemble: {st['new_pairs']:,} new pairs ({st['exact_duplicates']} exact and "
          f"{len(st['near_duplicates'])} eval/dev near-duplicates dropped) + "
          f"{st['replay_pairs']:,} replayed; probe {st['probe_pairs']}; "
          f"{ev['wall_s']:.0f}s")  # fmt: skip

    with tel.timed(system="memo", stage="update", step="train", gpu=True) as ev:
        summ = train(cfg, tel, paths)
        ev.update(global_steps=summ["global_steps"], energy_kwh=summ["energy_kwh"])
    mark("train", ev, llm.total_cost_usd)
    print(f"6. train: {summ['global_steps']:,} steps, {summ['wall_s'] / 3600:.2f} h, loss "
          f"{summ['train_loss']:.3f}, peak {summ['peak_reserved_mb'] / 1024:.1f} GiB reserved, "
          f"{summ['energy_kwh'] or 0:.3f} kWh")  # fmt: skip

    total = time.perf_counter() - t_all
    tel.log(system="memo", stage="update", step="total", doc_id=doc.doc_id,
            wall_s=round(total, 1), cost_usd=round(llm.total_cost_usd, 5),
            energy_kwh=summ["energy_kwh"], adapter=str(cfg.paths.resolve("models") /
                                                       cfg.memo_update.run_id),
            **{f"{k}_s": v for k, v in times.items()},
            **{f"{k}_usd": v for k, v in costs.items() if v})  # fmt: skip
    parts = ", ".join(f"{k} {v:.0f}s" for k, v in times.items())
    print(f"\nupdate total {total / 3600:.2f} h ({parts}); API ${llm.total_cost_usd:.3f}; "
          f"telemetry {tel.path}")  # fmt: skip


if __name__ == "__main__":
    typer.run(main)
