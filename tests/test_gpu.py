import pytest
import torch

from memo_rag_lab import gpu

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def test_cap_blocks_allocation_past_limit():
    info = gpu.apply_vram_cap()
    assert 0 < info["fraction"] < 1
    over = int((info["cap_gib"] + 0.25) * 1024**3)
    with pytest.raises(torch.OutOfMemoryError):
        torch.empty(over, dtype=torch.uint8, device="cuda")
    gpu.free_gpu()


def test_peak_tracking():
    gpu.apply_vram_cap()
    gpu.reset_peak()
    x = torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda")  # 64 MiB
    assert gpu.peak_vram_mb() >= 64
    del x
    gpu.free_gpu()
