"""Phase 1 GPU gate.

Checks, in order:
  1. CUDA is visible and torch is the CUDA build.
  2. The per-process VRAM cap is applied, and an allocation past it raises instead of spilling.
  3. The memory model loads in 4-bit NF4 (double quantisation, bf16 compute) and generates text.
  4. One LoRA forward + backward pass at the training shape (batch x max_seq_len from config),
     with gradient checkpointing, produces non-zero adapter gradients.
  5. Peak VRAM for each step is printed and logged to telemetry.

The first run downloads the base model (about 6 GB) into the Hugging Face cache.

    uv run python scripts/smoke_gpu.py
"""

from __future__ import annotations

import sys
import time

import torch
import typer

from memo_rag_lab import gpu
from memo_rag_lab.config import load_config
from memo_rag_lab.telemetry import Telemetry, new_run_id

CEILING_MIB = 14 * 1024  # project hard ceiling (CLAUDE.md)


def _mib(nbytes: float) -> str:
    return f"{nbytes / 1024**2:,.0f} MiB"


def _section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def main(
    seq_len: int | None = typer.Option(None, help="Sequence length; default lora.max_seq_len"),
    batch: int | None = typer.Option(None, help="Batch size; default lora.per_device_batch_size"),
) -> None:
    cfg = load_config()
    seq_len = seq_len or cfg.lora.max_seq_len
    batch = batch or cfg.lora.per_device_batch_size
    tel = Telemetry(new_run_id("smoke-gpu"))
    results: list[tuple[str, bool, str]] = []

    # 1. CUDA ---------------------------------------------------------------
    _section("1. CUDA")
    print(f"torch {torch.__version__}  (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        print(
            "FAIL: torch.cuda.is_available() is False. A CPU-only torch build is likely installed."
        )
        sys.exit(1)
    dev = cfg.gpu.device
    props = torch.cuda.get_device_properties(dev)
    print(
        f"device {dev}: {props.name}, {props.total_memory / 1024**3:.2f} GiB, "
        f"compute capability {props.major}.{props.minor}, bf16={torch.cuda.is_bf16_supported()}"
    )
    results.append(("CUDA visible", True, props.name))

    # 2. VRAM cap -----------------------------------------------------------
    _section("2. VRAM cap")
    cap = gpu.apply_vram_cap()
    print(f"cap {cap['cap_gib']} GiB = {cap['fraction']:.1%} of {cap['total_gib']} GiB")
    over = int((cap["cap_gib"] + 0.25) * 1024**3)
    try:
        t = torch.empty(over, dtype=torch.uint8, device=f"cuda:{dev}")
        del t
        cap_ok = False
        print("FAIL: an allocation past the cap succeeded. The cap is not enforced.")
    except torch.OutOfMemoryError:
        cap_ok = True
        print(f"ok: allocating {_mib(over)} raised OutOfMemoryError as intended")
    gpu.free_gpu()
    results.append(("VRAM cap enforced", cap_ok, f"{cap['cap_gib']} GiB"))
    if not cap_ok:
        sys.exit(1)

    # Heavy imports after the cap, so nothing allocates before it.
    import bitsandbytes
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(
        f"transformers {transformers.__version__}, peft {peft.__version__}, "
        f"bitsandbytes {bitsandbytes.__version__}"
    )

    # 3. 4-bit load + generation -------------------------------------------
    name = cfg.models.memory_base
    _section(f"3. 4-bit NF4 load: {name}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    with tel.timed(system="memo", stage="smoke", step="load_4bit", gpu=True, model=name) as ev:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=bnb,
            device_map={"": dev},
            dtype=torch.bfloat16,
            use_kernels=False,
        )
        ev["footprint_mb"] = round(model.get_memory_footprint() / 1024**2, 1)
    print(
        f"loaded; weights footprint {ev['footprint_mb']:,.0f} MiB, "
        f"peak allocated {ev['peak_vram_mb']:,.0f} MiB"
    )

    messages = [{"role": "user", "content": "In one short sentence, what is a 10-K filing?"}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(f"cuda:{dev}")
    with tel.timed(system="memo", stage="smoke", step="generate", gpu=True, model=name) as ev:
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**prompt, max_new_tokens=48, do_sample=False)
        n_new = out.shape[1] - prompt["input_ids"].shape[1]
        ev["new_tokens"] = int(n_new)
        ev["tokens_per_s"] = round(n_new / (time.perf_counter() - t0), 1)
    answer = tokenizer.decode(out[0, prompt["input_ids"].shape[1] :], skip_special_tokens=True)
    print(f"generated {n_new} tokens at {ev['tokens_per_s']} tok/s: {answer.strip()!r}")
    results.append(
        ("4-bit load + generate", bool(answer.strip()), f"{ev['peak_vram_mb']:,.0f} MiB peak")
    )

    # 4. LoRA forward + backward -------------------------------------------
    _section(f"4. LoRA forward+backward (batch {batch} x {seq_len} tokens)")
    lc = cfg.lora
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc.r,
            lora_alpha=lc.alpha,
            lora_dropout=lc.dropout,
            target_modules=lc.target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params {trainable:,} of {total:,} ({trainable / total:.2%})")

    gen = torch.Generator().manual_seed(lc.seed)
    ids = torch.randint(0, tokenizer.vocab_size, (batch, seq_len), generator=gen).to(f"cuda:{dev}")
    mask = torch.ones_like(ids)
    model.train()
    with tel.timed(
        system="memo",
        stage="smoke",
        step="lora_fwd_bwd",
        gpu=True,
        model=name,
        batch=batch,
        seq_len=seq_len,
    ) as ev:
        loss = model(input_ids=ids, attention_mask=mask, labels=ids).loss
        loss.backward()
        torch.cuda.synchronize(dev)
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        nonzero = sum(1 for g in grads if g is not None and torch.count_nonzero(g) > 0)
        ev["loss"] = round(loss.item(), 4)
        ev["params_with_grad"] = nonzero
    # LoRA B starts at zero, so A gets zero grads on step one; B must have non-zero grads.
    bwd_ok = torch.isfinite(loss).item() and nonzero > 0
    print(
        f"loss {ev['loss']}, {nonzero}/{len(grads)} adapter tensors with non-zero grads, "
        f"{ev['wall_s']:.2f}s, peak allocated {ev['peak_vram_mb']:,.0f} MiB, "
        f"peak reserved {ev['peak_reserved_mb']:,.0f} MiB"
    )
    results.append(("LoRA forward+backward", bwd_ok, f"{ev['peak_reserved_mb']:,.0f} MiB reserved"))

    # 5. Summary ------------------------------------------------------------
    _section("5. Peak VRAM")
    peak_alloc = torch.cuda.max_memory_allocated(dev)
    peak_res = torch.cuda.max_memory_reserved(dev)
    free, total_b = torch.cuda.mem_get_info(dev)
    print(
        f"process peak allocated {_mib(peak_alloc)}, peak reserved {_mib(peak_res)} "
        f"(cap {cap['cap_gib'] * 1024:,.0f} MiB, ceiling {CEILING_MIB:,} MiB)"
    )
    print(f"device in use now, all processes incl. CUDA context: {_mib(total_b - free)}")
    under = peak_res / 1024**2 < CEILING_MIB
    results.append(("Peak under 14 GiB ceiling", under, _mib(peak_res)))
    tel.log(
        system="memo",
        stage="smoke",
        step="summary",
        model=name,
        peak_vram_mb=round(peak_alloc / 1024**2, 1),
        peak_reserved_mb=round(peak_res / 1024**2, 1),
    )

    print()
    for label, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<28} {detail}")
    print(f"\ntelemetry: {tel.path}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    typer.run(main)
