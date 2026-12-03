"""MeMo step 2: QLoRA fine-tune of the memory model on data/memo/train.jsonl.

4-bit NF4 base (double quantisation, bf16 compute), LoRA on all attention and MLP projections,
gradient checkpointing, loss on answer tokens only (TRL prompt-completion format), batches
grouped by length to limit padding. Hyperparameters come from configs/default.yaml (``lora``).

    uv run python pipelines/memo/2_train_lora.py --benchmark   # time a few steps, estimate the run
    uv run python pipelines/memo/2_train_lora.py               # full run; resumes from checkpoints

The full run writes models/<run_id>/: checkpoints while training, then ``adapter/`` (the LoRA
weights and tokenizer) and ``train_summary.json`` (loss, throughput, wall time, peak VRAM,
energy). Rerunning the same command after a crash or sleep resumes from the last checkpoint.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated

import typer

from memo_rag_lab import gpu
from memo_rag_lab.config import load_config, load_pricing
from memo_rag_lab.memo.training import (
    EpochExport,
    TelemetryCallback,
    build_model,
    latest_checkpoint,
    load_rows,
    make_trainer,
    supervised_preview,
)
from memo_rag_lab.telemetry import Telemetry, new_run_id


def benchmark(cfg, rows, candidates: list[int], steps: int, effective: int) -> None:
    """Time ``steps`` optimizer steps per micro-batch size and extrapolate the full run."""
    from datasets import Dataset
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.durations: list[float] = []

        def on_step_begin(self, args, state, control, **kw):
            self.t0 = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            self.durations.append(time.perf_counter() - self.t0)

    gpu.apply_vram_cap()
    model, tok = build_model(cfg)
    dataset = Dataset.from_list(rows)
    n, epochs = len(rows), cfg.lora.epochs
    pricing = load_pricing().local_compute
    results = []
    for micro in candidates:
        accum = max(1, effective // micro)
        gpu.free_gpu()
        gpu.reset_peak()
        timer = StepTimer()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = make_trainer(cfg, model, tok, dataset, Path(tmp), micro, accum, steps,
                                   [timer])  # fmt: skip
            if micro == candidates[0]:
                full, supervised = supervised_preview(trainer, tok)
                print("one collated example (end):", repr(full[-260:]))
                print("tokens that carry loss:    ", repr(supervised[-200:]))
            with gpu.PowerSampler(cfg.gpu.device, interval_s=2.0) as power:
                t0 = time.perf_counter()
                trainer.train()
                wall = time.perf_counter() - t0
            seen = trainer.state.num_input_tokens_seen
            del trainer
        steady = timer.durations[3:] if len(timer.durations) > 5 else timer.durations
        per_step = statistics.median(steady)
        total_steps = math.ceil(n / (micro * accum)) * epochs
        est_h = per_step * total_steps / 3600
        r = {
            "micro": micro,
            "accum": accum,
            "s_per_step": per_step,
            "tokens_per_s": seen / wall,
            "peak_reserved_mb": gpu.peak_reserved_mb(),
            "watts": power.mean_w or 0.0,
            "steps": total_steps,
            "hours": est_h,
        }
        results.append(r)
        print(f"micro-batch {micro} x accum {accum}: {per_step:.2f} s/step (median of "
              f"{len(steady)}), {r['tokens_per_s']:,.0f} tokens/s, peak reserved "
              f"{r['peak_reserved_mb']:,.0f} MiB, mean power {r['watts']:.0f} W")  # fmt: skip
    rate, cloud = pricing.electricity_usd_per_kwh, pricing.cloud_gpu_usd_per_hour
    print(f"\nFull run: {n:,} examples x {epochs} epochs, effective batch {effective}.")
    for r in results:
        kwh = r["watts"] * r["hours"] / 1000
        print(f"  micro {r['micro']}: {r['steps']:,} steps ≈ {r['hours']:.1f} h, peak "
              f"{r['peak_reserved_mb']:,.0f} MiB (cap {cfg.gpu.vram_cap_gb} GiB), "
              f"≈{kwh:.2f} kWh ≈ ${kwh * rate:.2f} at ${rate}/kWh; "
              f"cloud-GPU equivalent ${r['hours'] * cloud:.2f}")  # fmt: skip
    print("Electricity and cloud rates are pricing.yaml placeholders (unconfirmed). Timing "
          "covers a few dozen length-grouped batches and excludes model loading and checkpoint "
          "saves; treat it as ±20%. Nothing was saved.")  # fmt: skip


def probe(cfg, run_id: str, adapter_name: str = "adapter", skip_base: bool = False,
          probe_file: Path | None = None) -> None:  # fmt: skip
    """Sanity gate: probe recall with the adapter vs the same base model without it."""
    from memo_rag_lab.memo.memory import MemoryModel
    from memo_rag_lab.memo.probe_eval import summarise

    adapter = cfg.paths.resolve("models") / run_id / adapter_name
    if not adapter.exists():
        raise typer.BadParameter(f"no adapter at {adapter}; train first")
    path = probe_file or cfg.paths.resolve("memo_data") / "probe.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    golds = [r["answer"] for r in rows]
    gpu.apply_vram_cap()
    tel = Telemetry(new_run_id("memo-probe"))
    mem = MemoryModel(cfg, adapter)
    results, by_origin, samples, lengths = {}, {}, {}, {}
    runs = [
        ("adapter_on_paraphrase", "question", False),
        ("adapter_on_trained_question", "original_question", False),
        ("base_on_paraphrase", "question", True),
    ]
    if skip_base:  # the base model does not change between adapters
        runs = runs[:2]
    origins = sorted({r["origin"] for r in rows})
    for label, field, base in runs:
        questions = [r[field] for r in rows]
        ctx = mem.base_only() if base else contextlib.nullcontext()
        with ctx:
            answers, stats = mem.answer(questions)
        lengths[label] = stats.pop("lengths")
        results[label] = {**summarise(answers, golds, questions), **stats}
        by_origin[label] = {
            o: summarise(*zip(*[(a, g, q) for a, g, q, r in zip(answers, golds, questions, rows,
                                                                 strict=True)
                                if r["origin"] == o], strict=True))
            for o in origins
        }  # fmt: skip
        samples[label] = answers
        tel.log(system="memo", stage="train", step=f"probe_{label}", run_id_train=run_id,
                adapter=adapter_name,
                **{k: v for k, v in results[label].items() if k != "n"})  # fmt: skip
        r = results[label]
        print(f"{label:<28} figure recall {r['figure_recall']:.1%} (unstated "
              f"{r['unstated_figure_recall']:.1%}), all figures right "
              f"{r['all_figures_correct']:.1%}, token F1 {r['token_f1']:.3f}  "
              f"({stats['wall_s']:.0f}s, {stats['tokens_per_s']:.0f} tok/s, "
              f"{stats['hit_max_new_tokens']} hit max_new_tokens)")  # fmt: skip
    print("\nby origin (unstated figure recall / token F1):")
    for o in origins:
        n = by_origin["adapter_on_paraphrase"][o]["n"]
        short = {"adapter_on_paraphrase": "adapter/para", "base_on_paraphrase": "base/para",
                 "adapter_on_trained_question": "adapter/trained"}  # fmt: skip
        cells = "  ".join(
            f"{short[lab]} {_pct(by_origin[lab][o]['unstated_figure_recall'])} / "
            f"{by_origin[lab][o]['token_f1']:.2f}"
            for lab, _, _ in runs
        )
        print(f"  {o:<6} n={n:<3} {cells}")
    if not skip_base:
        a, b = results["adapter_on_paraphrase"], results["base_on_paraphrase"]
        print(f"\nadapter vs base on paraphrased probes: "
              f"{a['unstated_figure_recall'] - b['unstated_figure_recall']:+.1%} unstated-figure "
              f"recall, {a['token_f1'] - b['token_f1']:+.3f} token F1")  # fmt: skip
    suffix = "" if adapter_name == "adapter" else f"-{adapter_name}"
    if probe_file is not None:
        suffix += f"-{probe_file.stem}"
    out = cfg.paths.resolve("models") / run_id / f"probe_results{suffix}.json"
    answers_out = [
        {"probe_id": r["probe_id"], "origin": r["origin"], "doc_id": r["doc_id"],
         "question": r["question"], "original_question": r["original_question"],
         "gold": r["answer"],
         **{k: samples[k][i] for k in samples},
         **{f"{k}_tokens": lengths[k][i] for k in lengths}}
        for i, r in enumerate(rows)
    ]  # fmt: skip
    out.write_text(json.dumps({"results": results, "by_origin": by_origin,
                               "answers": answers_out}, indent=2, ensure_ascii=False),
                   encoding="utf-8")  # fmt: skip
    print(f"details: {out}")


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x:5.1%}"


def main(
    probe_: bool = typer.Option(False, "--probe", help="Probe recall: adapter vs base model"),
    benchmark_: bool = typer.Option(False, "--benchmark", help="Time a few steps; no training run"),
    steps: int = typer.Option(25, help="Optimizer steps per benchmark candidate"),
    micro: Annotated[list[int] | None, typer.Option(help="Micro-batch sizes to benchmark")] = None,
    run_id: str = typer.Option("memo-lora-v1", help="Output directory name under models/"),
    epochs: int | None = typer.Option(None, help="Override lora.epochs (total, not additional)"),
    continue_from: str | None = typer.Option(
        None, help="Start from this run's last checkpoint (copied into run_id; source untouched)"
    ),
    adapter: str = typer.Option("adapter", help="--probe: adapter subdirectory, e.g. epoch-4"),
    skip_base: bool = typer.Option(False, help="--probe: skip the base-model pass"),
    probe_file: Annotated[
        Path | None,
        typer.Option(help="--probe: another probe file (default data/memo/probe.jsonl)"),
    ] = None,
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the training plan only"),
) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    lc = cfg.lora
    rows = load_rows(cfg)
    effective = lc.per_device_batch_size * lc.grad_accum_steps
    if probe_:
        probe(cfg, run_id, adapter, skip_base, probe_file)
        return
    if benchmark_:
        benchmark(cfg, rows, micro or [4, lc.per_device_batch_size], steps, effective)
        return

    models = cfg.paths.resolve("models")
    out = models / run_id
    total_epochs = epochs or lc.epochs
    steps_per_epoch = math.ceil(len(rows) / effective)
    source = latest_checkpoint(models / continue_from) if continue_from else None
    if continue_from and source is None:
        raise typer.BadParameter(f"no checkpoint under {models / continue_from}")
    existing = latest_checkpoint(out)
    start = existing or source
    start_step = int(start.name.split("-")[-1]) if start else 0
    remaining = total_epochs * steps_per_epoch - start_step
    if remaining <= 0:
        raise typer.BadParameter(f"{start} is already at step {start_step}; raise --epochs")
    s_per_step = 3.33  # benchmark 2026-12-02, micro 8 x accum 2
    prev = models / (continue_from or run_id) / "train_summary.json"
    if prev.exists():
        p = json.loads(prev.read_text())
        s_per_step = p["wall_s"] / (p["global_steps"] - p.get("start_step", 0))
    tokens_at_start = (
        json.loads((start / "trainer_state.json").read_text()).get("num_input_tokens_seen", 0)
        if start
        else 0
    )
    print(f"plan: {len(rows):,} examples, {steps_per_epoch} steps/epoch, {total_epochs} epochs "
          f"-> {out}\n  start: {start or 'fresh adapter'} (step {start_step}); "
          f"{remaining:,} steps to go, about {remaining * s_per_step / 3600:.1f} h at "
          f"{s_per_step:.2f} s/step; adapter exported at the end of every epoch")  # fmt: skip
    if dry_run:
        return

    import shutil

    from datasets import Dataset

    out.mkdir(parents=True, exist_ok=True)
    if source is not None and existing is None:
        shutil.copytree(source, out / source.name)
        print(f"copied {source} -> {out / source.name}")
    data_sha = hashlib.sha256(
        (cfg.paths.resolve("memo_data") / "train.jsonl").read_bytes()
    ).hexdigest()
    tel = Telemetry(new_run_id("memo-train"))
    cap = gpu.apply_vram_cap()
    gpu.reset_peak()
    model, tok = build_model(cfg)
    trainer = make_trainer(cfg, model, tok, Dataset.from_list(rows), out,
                           lc.per_device_batch_size, lc.grad_accum_steps,
                           callbacks=[TelemetryCallback(tel, run_id),
                                      EpochExport(out, tok, tel, run_id)],
                           epochs=total_epochs)  # fmt: skip
    resume = latest_checkpoint(out) is not None
    print(f"training {len(rows):,} examples, micro {lc.per_device_batch_size} x accum "
          f"{lc.grad_accum_steps}, {total_epochs} epochs -> {out}"
          f"{' (resuming from the last checkpoint)' if resume else ''}")  # fmt: skip
    with (
        gpu.PowerSampler(cfg.gpu.device) as power,
        tel.timed(system="memo", stage="train", step="train", gpu=True, run_id_train=run_id) as ev,
    ):
        result = trainer.train(resume_from_checkpoint=resume or None)
        trainer.save_model(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        ev.update(train_loss=result.training_loss, global_step=result.global_step)
    pricing = load_pricing().local_compute
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    summary = {
        "run_id": run_id,
        "base_model": cfg.models.memory_base,
        "train_file_sha256": data_sha,
        "examples": len(rows),
        "lora": {**lc.model_dump(), "epochs": total_epochs},
        "continued_from": str(source) if source else None,
        "start_step": start_step,
        "global_steps": result.global_step,
        "train_loss": result.training_loss,
        "loss_first": losses[:3],
        "loss_last": losses[-3:],
        "wall_s": round(ev["wall_s"], 1),
        "tokens_seen": trainer.state.num_input_tokens_seen,
        "tokens_per_s": round(
            (trainer.state.num_input_tokens_seen - tokens_at_start) / max(ev["wall_s"], 1), 1
        ),
        "peak_vram_mb": ev["peak_vram_mb"],
        "peak_reserved_mb": ev["peak_reserved_mb"],
        "vram_cap_gib": cap["cap_gib"],
        "power_mean_w": power.mean_w,
        "energy_kwh": power.kwh,
        "energy_cost_usd": power.kwh * pricing.electricity_usd_per_kwh if power.kwh else None,
        "cloud_equivalent_usd": ev["wall_s"] / 3600 * pricing.cloud_gpu_usd_per_hour,
        "resumed": resume,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("train_loss", "loss_first", "loss_last", "wall_s",
                                               "tokens_per_s", "peak_reserved_mb",
                                               "energy_kwh")}, indent=2))  # fmt: skip
    print(f"adapter: {out / 'adapter'}; telemetry: {tel.path}")


if __name__ == "__main__":
    typer.run(main)
