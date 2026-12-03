"""QLoRA training pieces shared by ``2_train_lora.py`` (the main run) and ``memo/update.py``
(continued training on the fresh document): data loading, the 4-bit model with a new or an existing
LoRA adapter, the TRL trainer, and callbacks for telemetry and per-epoch adapter exports.
"""

from __future__ import annotations

import json
from pathlib import Path

from memo_rag_lab import gpu
from memo_rag_lab.telemetry import Telemetry


def load_chat_rows(path: Path) -> list[dict]:
    """Chat-format records (``messages`` plus ``meta``) as written by ``memo.assemble``."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_prompt_completion(rows: list[dict]) -> list[dict]:
    """TRL prompt/completion rows: the question is the prompt, the answer carries the loss."""
    return [{"prompt": r["messages"][:1], "completion": r["messages"][1:]} for r in rows]


def load_rows(cfg, path: Path | None = None) -> list[dict]:
    path = path or cfg.paths.resolve("memo_data") / "train.jsonl"
    return to_prompt_completion(load_chat_rows(path))


def build_model(cfg, init_adapter: Path | None = None):
    """4-bit base model with a LoRA adapter, ready for k-bit training.

    The adapter is new, or with ``init_adapter`` an existing one loaded as trainable (continued
    training on new data, as in the update experiment).
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    name, lc = cfg.models.memory_base, cfg.lora
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": cfg.gpu.device},
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )
    if init_adapter is not None:
        return PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True), tok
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
    return model, tok


def make_trainer(cfg, model, tok, dataset, out_dir: Path, micro: int, accum: int,
                 max_steps: int = -1, callbacks=None, epochs: int | None = None):  # fmt: skip
    from trl import SFTConfig, SFTTrainer

    lc = cfg.lora
    args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=lc.learning_rate,
        lr_scheduler_type=lc.lr_scheduler,
        warmup_steps=lc.warmup_ratio,  # transformers 5: a float in [0, 1) is a ratio
        weight_decay=lc.weight_decay,
        num_train_epochs=epochs or lc.epochs,
        max_steps=max_steps,
        bf16=True,
        activation_checkpointing=True,  # transformers 5 name for gradient checkpointing
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=lc.max_seq_len,
        completion_only_loss=True,  # loss on answer tokens only, as in the paper
        packing=False,
        train_sampling_strategy="group_by_length",
        logging_steps=10,
        logging_first_step=True,
        save_strategy="steps" if max_steps < 0 else "no",
        save_steps=lc.save_steps,
        save_total_limit=3,
        seed=lc.seed,
        data_seed=lc.seed,
        report_to="none",
        dataloader_num_workers=0,  # Windows: no fork
        include_num_input_tokens_seen=True,
        dataset_num_proc=1,
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tok,
        callbacks=callbacks or [],
    )


def supervised_preview(trainer, tok) -> tuple[str, str]:
    """Decode one collated example: the full text and the tokens that carry loss."""
    batch = next(iter(trainer.get_train_dataloader()))
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    mask = (labels != -100) & (batch["attention_mask"][0] == 1)
    full = tok.decode(ids[batch["attention_mask"][0] == 1])
    return full, tok.decode(ids[mask])


class TelemetryCallback:
    """Forward the trainer's logs to telemetry (built lazily to import transformers late)."""

    def __new__(cls, tel: Telemetry, run_id: str):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs and "loss" in logs:
                    tel.log(system="memo", stage="train", step="log", run_id_train=run_id,
                            global_step=state.global_step, epoch=round(state.epoch or 0, 3),
                            loss=logs.get("loss"), lr=logs.get("learning_rate"),
                            grad_norm=logs.get("grad_norm"),
                            tokens_seen=state.num_input_tokens_seen,
                            peak_vram_mb=round(gpu.peak_vram_mb(), 1))  # fmt: skip

        return _CB()


class EpochExport:
    """Save the adapter (and tokenizer) at the end of every epoch, so each epoch can be probed."""

    def __new__(cls, out_dir: Path, tok, tel: Telemetry, run_id: str):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            def on_epoch_end(self, args, state, control, model=None, **kw):
                path = out_dir / f"epoch-{round(state.epoch)}"
                model.save_pretrained(str(path))
                tok.save_pretrained(str(path))
                tel.log(system="memo", stage="train", step="epoch_export", run_id_train=run_id,
                        global_step=state.global_step, epoch=round(state.epoch),
                        path=str(path))  # fmt: skip

        return _CB()


def latest_checkpoint(run_dir: Path) -> Path | None:
    ckpts = [p for p in run_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1]), default=None)
