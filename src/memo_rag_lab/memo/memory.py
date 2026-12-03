"""The MeMo memory model: Qwen2.5 base plus the trained LoRA adapter, in-process.

vLLM does not run on native Windows, so the memory model is served through transformers with
batched generation. Prompts use the model's chat template exactly as in training (a single user
turn, Qwen2.5's default system prompt).

Two ways to load the adapter:
- unmerged (default): the 4-bit NF4 base with the LoRA layers on top, exactly as trained. Needed
  for ``base_only()`` (the same model without memory), but slow to generate: every projection runs
  a 4-bit dequantising matmul plus two LoRA matmuls.
- ``merge=True``: the 4-bit base is dequantised to bf16 (``model.dequantize``; these are exactly
  the weights the adapter was trained against), then the LoRA is merged in. One bf16 matmul per
  projection, about 6 GiB of VRAM. Merging into the 4-bit weights instead would re-quantise the
  sum and round most of the small LoRA update away.

``memory_prompt`` decides how a sub-question is put to the model: ``plain`` sends the bare
question, as in training; ``official`` wraps it in the official MeMo evaluation prompt
(``prepare_prompt_for_checking_mem_knowledge`` in github.com/arunv3rma/MeMo, MIT), which asks for
JSON and for "I don't know" when unsure. The Executive protocol relies on those "I don't know"s
for dead ends and filtering.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from memo_rag_lab import gpu
from memo_rag_lab.config import Config, load_config

IDK = "i don't know"
_IDK_PHRASE = re.compile(r"\bi (?:don't|do not) know\b", re.IGNORECASE)
IDK_MAX_REMAINDER_WORDS = 5


def is_idk(answer: str) -> bool:
    """A reply that is essentially just "I don't know".

    The fine-tuned memory model often opens with "I don't know." and then answers anyway (seen on
    probe questions under the official wrapper, sometimes with correct figures), so the phrase alone
    is not a signal: only a reply with little left once it is removed counts as one. Hedged answers
    reach the Executive verbatim, and it judges them.
    """
    text = answer.replace("\u2019", "'").strip()  # typographic apostrophe
    if not text:
        return True
    if not _IDK_PHRASE.search(text):
        return False
    rest = _IDK_PHRASE.sub(" ", text)
    return len(re.findall(r"\w+", rest)) <= IDK_MAX_REMAINDER_WORDS


# Adapted from the official repo (data_synthesis_pipeline/model_utils.py), indentation removed.
OFFICIAL_TEMPLATE = """Answer this question: {question}

IMPORTANT: Only provide an answer if you are highly confident. If you have any doubt, it's better \
to say "I don't know" than to guess incorrectly.

Return Strict JSON:
{{
    "answer": "<your answer or 'I don't know'>",
    "reasoning": "<your thought process>"
}}"""

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


@dataclass
class MemoryReply:
    question: str
    answer: str  # what the Executive sees: the JSON "answer" field, or the whole reply
    idk: bool
    raw: str = ""
    tokens: int = 0


def memory_prompt(question: str, style: str) -> str:
    if style == "plain":
        return question
    if style == "official":
        return OFFICIAL_TEMPLATE.format(question=question)
    raise ValueError(f"unknown memory_prompt style {style!r}")


def parse_reply(question: str, raw: str, style: str, tokens: int = 0) -> MemoryReply:
    """Extract the answer from a memory reply and flag "I don't know"."""
    text = raw.strip()
    answer = text
    if style == "official":
        body = _FENCE.sub("", text).strip()
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                answer = obj["answer"].strip()
        except json.JSONDecodeError:
            m = _ANSWER_FIELD.search(body)  # truncated or slightly malformed JSON
            if m:
                answer = m.group(1).replace('\\"', '"').strip()
    idk = is_idk(answer)
    return MemoryReply(question=question, answer=answer, idk=idk, raw=raw, tokens=tokens)


class MemoryModel:
    def __init__(
        self, cfg: Config | None = None, adapter_dir: Path | None = None, merge: bool = False
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.cfg = cfg or load_config()
        name = self.cfg.models.memory_base
        self.tok = AutoTokenizer.from_pretrained(str(adapter_dir) if adapter_dir else name)
        self.tok.padding_side = "left"  # decoder-only batched generation
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            device_map={"": self.cfg.gpu.device},
            dtype=torch.bfloat16,
            use_kernels=False,
        )
        self.merged = False
        if adapter_dir is not None:
            from peft import PeftModel

            if merge:
                model = model.dequantize(dtype=torch.bfloat16)
                model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
                self.merged = True
            else:
                model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        self.model = model
        self.has_adapter = adapter_dir is not None
        self.load_s = round(time.perf_counter() - t0, 2)

    @contextlib.contextmanager
    def base_only(self):
        """Generate with the adapter disabled (the same base model, without memory)."""
        if self.merged:
            raise RuntimeError("base_only() needs an unmerged adapter; load with merge=False")
        if self.has_adapter:
            with self.model.disable_adapter():
                yield
        else:
            yield

    def answer(
        self,
        questions: list[str],
        temperature: float = 0.0,
        max_new_tokens: int | None = None,
        batch_size: int | None = None,
        style: str = "plain",
    ) -> tuple[list[str], dict]:
        """Answer each question independently. Returns raw replies and timing stats."""
        import torch

        max_new = max_new_tokens or self.cfg.memo_protocol.memory_max_new_tokens
        batch_size = batch_size or self.cfg.memo_protocol.memory_batch_size
        out: list[str] = []
        lengths: list[int] = []
        gpu.reset_peak()
        t0 = time.perf_counter()
        for i in range(0, len(questions), batch_size):
            batch = questions[i : i + batch_size]
            texts = [
                self.tok.apply_chat_template(
                    [{"role": "user", "content": memory_prompt(q, style)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in batch
            ]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.model.device
            )
            kwargs = {"max_new_tokens": max_new, "pad_token_id": self.tok.pad_token_id}
            if temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature)
            else:
                kwargs.update(do_sample=False)
            with torch.no_grad():
                gen = self.model.generate(**enc, **kwargs)
            completions = gen[:, enc["input_ids"].shape[1] :]
            for row in completions:
                ids = row[row != self.tok.pad_token_id]
                lengths.append(len(ids))
                out.append(self.tok.decode(ids, skip_special_tokens=True).strip())
        wall = time.perf_counter() - t0
        new_tokens = sum(lengths)
        stats = {
            "questions": len(questions),
            "wall_s": round(wall, 2),
            "new_tokens": new_tokens,
            "tokens_per_s": round(new_tokens / max(wall, 1e-9), 1),
            # answers that ran into max_new_tokens (usually a repetition loop, not a long fact)
            "hit_max_new_tokens": sum(n >= max_new for n in lengths),
            "lengths": lengths,
            "peak_vram_mb": round(gpu.peak_vram_mb(), 1),
        }
        return out, stats

    def ask(self, questions: list[str], temperature: float) -> tuple[list[MemoryReply], dict]:
        """The protocol's interface: answer sub-questions in the configured prompt style."""
        style = self.cfg.memo_protocol.memory_prompt
        raws, stats = self.answer(questions, temperature=temperature, style=style)
        lengths = stats.pop("lengths")
        replies = [
            parse_reply(q, r, style, n) for q, r, n in zip(questions, raws, lengths, strict=True)
        ]
        stats["idk"] = sum(r.idk for r in replies)
        return replies, stats
