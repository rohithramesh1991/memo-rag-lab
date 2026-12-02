"""JSONL telemetry: one event per stage or API call, in results/runs/<run_id>/events.jsonl."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memo_rag_lab.config import load_config

SYSTEMS = {"rag", "memo", "closed_book", "judge", "shared"}
STAGES = {"ingest", "train", "query", "update", "judge", "smoke", "corpus", "eval_set"}

# Every event carries these keys, in this order, so the JSONL loads cleanly into a DataFrame.
_EVENT_TEMPLATE: dict[str, Any] = {
    "ts": None,
    "run_id": None,
    "system": None,
    "stage": None,
    "step": None,
    "question_id": None,
    "wall_s": None,
    "peak_vram_mb": None,
    "model": None,
    "served_model": None,
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "cost_usd": 0.0,
}


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}"


class Telemetry:
    """Appends events to a run's events.jsonl. Safe to share across threads."""

    def __init__(self, run_id: str, runs_dir: Path | None = None):
        self.run_id = run_id
        base = runs_dir if runs_dir is not None else load_config().paths.resolve("runs")
        self.run_dir = Path(base) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "events.jsonl"
        self._lock = threading.Lock()

    def log(self, *, system: str, stage: str, step: str | None = None, **fields: Any) -> dict:
        if system not in SYSTEMS:
            raise ValueError(f"system must be one of {sorted(SYSTEMS)}, got {system!r}")
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {sorted(STAGES)}, got {stage!r}")
        event = dict(_EVENT_TEMPLATE)
        event.update(
            ts=datetime.now(UTC).isoformat(timespec="milliseconds"),
            run_id=self.run_id,
            system=system,
            stage=stage,
            step=step,
        )
        event.update(fields)
        line = json.dumps(event, default=str, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return event

    @contextmanager
    def timed(
        self, *, system: str, stage: str, step: str | None = None, gpu: bool = False, **fields: Any
    ) -> Iterator[dict]:
        """Time a block and log one event for it.

        The block can add fields to the yielded dict. With gpu=True the CUDA peak-memory
        counter is reset on entry and the block's peak allocation is recorded. An exception
        is logged in the event's ``error`` field and re-raised.
        """
        extra: dict[str, Any] = {}
        if gpu:
            from memo_rag_lab import gpu as gpu_mod

            gpu_mod.reset_peak()
        t0 = time.perf_counter()
        try:
            yield extra
        except BaseException as exc:
            extra["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # Measured values go into `extra` so the caller can read them after the block.
            extra["wall_s"] = round(time.perf_counter() - t0, 3)
            if gpu:
                extra.setdefault("peak_vram_mb", round(gpu_mod.peak_vram_mb(), 1))
                extra.setdefault("peak_reserved_mb", round(gpu_mod.peak_reserved_mb(), 1))
            self.log(system=system, stage=stage, step=step, **{**fields, **extra})


def read_events(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
