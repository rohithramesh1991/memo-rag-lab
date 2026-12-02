"""VRAM cap and accounting.

Call ``apply_vram_cap()`` at process start, before anything is allocated on the GPU. The cap
is enforced by PyTorch's caching allocator: an allocation that would push the process past it
raises ``torch.OutOfMemoryError`` instead of letting Windows run out of video memory.

Units are GiB / MiB (powers of 1024), matching nvidia-smi. The cap covers tensors PyTorch
allocates; the CUDA context adds a few hundred MiB on top, which is why the cap sits below the
14 GiB project ceiling.
"""

from __future__ import annotations

import gc

import torch

from memo_rag_lab.config import load_config

_MIB = 1024**2
_GIB = 1024**3
_applied: dict | None = None


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check that torch is the CUDA build "
            f"(torch.__version__={torch.__version__}, torch.version.cuda={torch.version.cuda})."
        )


def apply_vram_cap(cap_gib: float | None = None, device: int | None = None) -> dict:
    """Cap this process's GPU memory. Idempotent; returns a description of the cap."""
    global _applied
    cfg = load_config().gpu
    cap_gib = cfg.vram_cap_gb if cap_gib is None else cap_gib
    device = cfg.device if device is None else device
    require_cuda()

    props = torch.cuda.get_device_properties(device)
    total = props.total_memory
    cap_bytes = int(cap_gib * _GIB)
    if cap_bytes >= total:
        raise ValueError(
            f"VRAM cap {cap_gib} GiB is not below the device total {total / _GIB:.2f} GiB"
        )
    fraction = cap_bytes / total
    torch.cuda.set_per_process_memory_fraction(fraction, device)

    _applied = {
        "device": device,
        "name": props.name,
        "total_gib": round(total / _GIB, 2),
        "cap_gib": cap_gib,
        "fraction": round(fraction, 4),
    }
    return _applied


def cap_info() -> dict | None:
    """The cap applied in this process, or None if apply_vram_cap() has not run."""
    return _applied


def reset_peak(device: int | None = None) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_mb(device: int | None = None) -> float:
    """Peak memory allocated by tensors since the last reset, in MiB."""
    return torch.cuda.max_memory_allocated(device) / _MIB if torch.cuda.is_available() else 0.0


def peak_reserved_mb(device: int | None = None) -> float:
    """Peak memory held by the caching allocator since the last reset, in MiB."""
    return torch.cuda.max_memory_reserved(device) / _MIB if torch.cuda.is_available() else 0.0


def free_gpu() -> None:
    """Release cached blocks between stages. Drop your own references to models first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
