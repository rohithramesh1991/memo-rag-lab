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


class PowerSampler:
    """Samples board power with ``nvidia-smi`` on a background thread, for energy accounting.

    Use as a context manager; afterwards ``mean_w``, ``max_w``, ``seconds`` and ``kwh`` describe
    the period. If nvidia-smi is unavailable, the sampler records nothing and ``kwh`` is None.
    """

    def __init__(self, device: int = 0, interval_s: float = 5.0):
        self.device, self.interval_s = device, interval_s
        self.samples: list[float] = []
        self.seconds = 0.0
        self._stop = None
        self._thread = None
        self._t0 = 0.0

    def _read(self) -> float | None:
        import subprocess

        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.device}", "--query-gpu=power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            )  # fmt: skip
            return float(out.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            w = self._read()
            if w is not None:
                self.samples.append(w)

    def __enter__(self) -> PowerSampler:
        import threading
        import time

        self._t0 = time.perf_counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        import time

        self._stop.set()
        self._thread.join(timeout=10)
        self.seconds = time.perf_counter() - self._t0

    @property
    def mean_w(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None

    @property
    def max_w(self) -> float | None:
        return max(self.samples) if self.samples else None

    @property
    def kwh(self) -> float | None:
        return self.mean_w * self.seconds / 3_600_000 if self.samples else None
