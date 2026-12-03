"""The systems under test behind one interface: load once (timed), answer questions, free.

Each answer record carries the shared fields the judge and report read (``system``,
``question_id``, ``answer``, ``abstained``, ``ok``, ``error``, ``latency_s``, ``cost_usd``,
``served_model``, ``fallback_used``) plus the system's own detail (RAG: retrieved chunk ids and
citations; MeMo: turns, memory sub-questions and the full trace).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from memo_rag_lab import gpu
from memo_rag_lab.config import Config
from memo_rag_lab.llm import LLM
from memo_rag_lab.schemas import Question
from memo_rag_lab.telemetry import Telemetry

SYSTEM_NAMES = ("rag", "memo", "closed_book")
WARMUP_QUESTION = "What was NVIDIA Corporation's total revenue in fiscal year 2026?"


class System:
    name: str

    def __init__(self, cfg: Config, llm: LLM, tel: Telemetry):
        self.cfg, self.llm, self.tel = cfg, llm, tel

    def describe(self) -> dict[str, Any]:
        return {}

    def load(self) -> dict[str, Any]:
        return {"wall_s": 0.0}

    def _answer(self, q: Question) -> dict[str, Any]:
        raise NotImplementedError

    def answer(self, q: Question) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            rec = self._answer(q)
        except Exception as exc:  # an API error after retries: record it and keep going
            rec = {
                "ok": False,
                "answer": None,
                "abstained": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rec.setdefault("error", None)
        rec.update(
            system=self.name,
            question_id=q.id,
            question=q.question,
            category=q.category,
            latency_s=round(time.perf_counter() - t0, 3),
        )
        return rec

    def close(self) -> None:
        gpu.free_gpu()


class RagSystem(System):
    name = "rag"

    def __init__(self, cfg: Config, llm: LLM, tel: Telemetry, table: str):
        super().__init__(cfg, llm, tel)
        self.table = table
        self.retriever = None

    def describe(self) -> dict[str, Any]:
        r = self.cfg.retrieval
        return {
            "table": self.table,
            "fusion_top_k": r.fusion_top_k,
            "rerank_top_k": r.rerank_top_k,
            "route": self.cfg.route("rag_answer").model_dump(),
        }

    def load(self) -> dict[str, Any]:
        from memo_rag_lab.rag.retrieve import Retriever

        gpu.apply_vram_cap()
        with self.tel.timed(
            system="rag", stage="query", step="load", gpu=True, table=self.table
        ) as ev:
            self.retriever = Retriever(self.cfg, self.table)
            self.retriever.retrieve(WARMUP_QUESTION)  # first CUDA calls are slow
        return ev

    def _answer(self, q: Question) -> dict[str, Any]:
        from memo_rag_lab.rag.answer import answer_question

        retrieval = self.retriever.retrieve(q.question)
        return answer_question(self.llm, q.question, retrieval, q.id)

    def close(self) -> None:
        self.retriever = None
        super().close()


class MemoSystem(System):
    name = "memo"

    def __init__(self, cfg: Config, llm: LLM, tel: Telemetry, adapter_dir: Path):
        super().__init__(cfg, llm, tel)
        self.adapter_dir = adapter_dir
        self.memory = self.executive = None

    def describe(self) -> dict[str, Any]:
        from memo_rag_lab.memo.executive import FINAL_ROUTE, PHASE_ROUTE

        return {
            "adapter": str(self.adapter_dir),
            "memo_protocol": self.cfg.memo_protocol.model_dump(),
            "routes": {r: self.cfg.route(r).model_dump() for r in (PHASE_ROUTE, FINAL_ROUTE)},
        }

    def load(self) -> dict[str, Any]:
        from memo_rag_lab.memo.executive import Executive
        from memo_rag_lab.memo.memory import MemoryModel

        if not self.adapter_dir.exists():
            raise FileNotFoundError(f"no adapter at {self.adapter_dir}")
        pc = self.cfg.memo_protocol
        gpu.apply_vram_cap()
        with self.tel.timed(
            system="memo",
            stage="query",
            step="load",
            gpu=True,
            adapter=str(self.adapter_dir),
            merge=pc.merge_adapter,
        ) as ev:
            self.memory = MemoryModel(self.cfg, self.adapter_dir, merge=pc.merge_adapter)
            self.memory.ask([WARMUP_QUESTION], pc.memory_temperature_grounding)
        self.executive = Executive(self.llm, self.cfg)
        return ev

    def _answer(self, q: Question) -> dict[str, Any]:
        from memo_rag_lab.memo.executive import run_protocol

        return run_protocol(q.question, self.executive, self.memory, self.cfg, q.id, self.tel)

    def close(self) -> None:
        self.memory = self.executive = None
        super().close()


class ClosedBookSystem(System):
    name = "closed_book"

    def describe(self) -> dict[str, Any]:
        return {"route": self.cfg.route("closed_book").model_dump()}

    def _answer(self, q: Question) -> dict[str, Any]:
        from memo_rag_lab.evaluation.baselines import closed_book_answer

        return closed_book_answer(self.llm, q.question, q.id)


def build_system(
    name: str, cfg: Config, llm: LLM, tel: Telemetry, *, rag_table: str, memo_adapter: Path
) -> System:
    if name == "rag":
        return RagSystem(cfg, llm, tel, rag_table)
    if name == "memo":
        return MemoSystem(cfg, llm, tel, memo_adapter)
    if name == "closed_book":
        return ClosedBookSystem(cfg, llm, tel)
    raise ValueError(f"unknown system {name!r}; choose from {SYSTEM_NAMES}")
