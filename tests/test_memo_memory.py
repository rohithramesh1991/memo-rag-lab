"""Memory-model prompt and reply parsing (offline), plus a GPU check that merging is faithful."""

import pytest

from memo_rag_lab.config import load_config
from memo_rag_lab.memo.memory import is_idk, memory_prompt, parse_reply

Q = "What was NVIDIA Corporation's product warranty liability in fiscal year 2026?"


def test_prompt_styles():
    assert memory_prompt(Q, "plain") == Q
    p = memory_prompt(Q, "official")
    assert p.startswith(f"Answer this question: {Q}") and "I don't know" in p and '"answer"' in p
    with pytest.raises(ValueError):
        memory_prompt(Q, "other")


TRUNCATED = '{"answer": "It said \\"about $2.8 billion\\"", "reasoning": "trunc'
PROSE = "NVIDIA's warranty liability was $2,807 million."
FENCED = '```json\n{"answer": "I don\'t know", "reasoning": "unsure"}\n```'


@pytest.mark.parametrize(
    ("raw", "answer", "idk"),
    [
        ('{"answer": "$2,807 million", "reasoning": "from the note"}', "$2,807 million", False),
        (FENCED, "I don't know", True),
        (TRUNCATED, 'It said "about $2.8 billion"', False),
        (PROSE, PROSE, False),
        ('{"answer": "", "reasoning": "x"}', "", True),
    ],
)
def test_official_reply_parsing(raw, answer, idk):
    r = parse_reply(Q, raw, "official", tokens=7)
    assert (r.answer, r.idk, r.raw, r.tokens) == (answer, idk, raw, 7)


def test_plain_reply_keeps_text_and_detects_idk():
    assert parse_reply(Q, ' {"answer": "x"} ', "plain").answer == '{"answer": "x"}'
    assert parse_reply(Q, "I don't know.", "plain").idk


# Replies seen on probe questions (memory check 2026-12-03): the model often prefixes an answer
# with "I don't know." and answers anyway, so only a bare one counts.
HEDGED = (
    "I don't know. Advanced Micro Devices reported interest expense of $131 million and other "
    "income, net of $577 million in fiscal year 2025."
)


@pytest.mark.parametrize(
    ("answer", "idk"),
    [
        ("", True),
        ("I don't know.", True),
        ("I do not know", True),
        ("I don’t know the exact figure.", True),
        ("i don't know", True),
        (HEDGED, False),
        ("NVIDIA's warranty liability was $2,807 million.", False),
        ("Management states it does not know whether the rule will pass.", False),
    ],
)
def test_is_idk_needs_a_bare_i_dont_know(answer, idk):
    assert is_idk(answer) is idk


@pytest.mark.gpu
def test_merged_model_matches_unmerged_logits():
    """The merged bf16 model computes what the 4-bit base plus LoRA computes."""
    import torch

    from memo_rag_lab import gpu
    from memo_rag_lab.memo.memory import MemoryModel

    cfg = load_config()
    adapter = cfg.paths.resolve("models") / cfg.memo_protocol.adapter
    if not adapter.exists():
        pytest.skip(f"no adapter at {adapter}")
    gpu.apply_vram_cap()
    logits = {}
    for merge in (False, True):
        mem = MemoryModel(cfg, adapter, merge=merge)
        text = mem.tok.apply_chat_template([{"role": "user", "content": Q}], tokenize=False,
                                           add_generation_prompt=True)  # fmt: skip
        enc = mem.tok(text, return_tensors="pt", add_special_tokens=False).to(mem.model.device)
        with torch.no_grad():
            logits[merge] = mem.model(**enc).logits[0, -1].float().cpu()
        del mem
        gpu.free_gpu()
    a, b = logits[False], logits[True]
    assert a.argmax() == b.argmax()
    assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.999
