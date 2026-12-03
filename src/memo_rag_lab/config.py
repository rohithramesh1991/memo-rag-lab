"""Typed access to configs/default.yaml and configs/pricing.yaml.

Every script gets model IDs, paths and hyperparameters from here, never from literals.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelsCfg(_Strict):
    reasoning: str
    bulk: str
    memory_base: str
    embedding: str
    reranker: str


class PathsCfg(_Strict):
    raw_pdfs: Path
    fresh_pdfs: Path
    parsed: Path
    memo_data: Path
    manifest: Path
    eval_questions: Path
    dev_questions: Path
    eval_drafts: Path
    eval_selection: Path
    models: Path
    index: Path
    runs: Path
    pricing: Path

    def resolve(self, name: str) -> Path:
        """Absolute path for a configured entry, anchored at the repo root."""
        p = getattr(self, name)
        return p if p.is_absolute() else REPO_ROOT / p


class RouteCfg(_Strict):
    model: str
    effort: Effort
    max_tokens: int | None = None


class FallbackCfg(_Strict):
    beta: str
    mode: Literal["default"] = "default"
    models: list[str]


class LLMCfg(_Strict):
    default_max_tokens: int = 16000
    timeout_s: float = 600
    max_retries: int = 4
    server_side_fallback: FallbackCfg
    routes: dict[str, RouteCfg]


class GPUCfg(_Strict):
    vram_cap_gb: float = Field(gt=0)
    device: int = 0


class ChunkingCfg(_Strict):
    target_tokens: int
    min_tokens: int
    max_tokens: int
    overlap_tokens: int


class RetrievalCfg(_Strict):
    fusion_top_k: int
    rerank_top_k: int
    rrf_k: int
    table: str
    raw_table: str
    embed_batch_size: int
    rerank_max_length: int
    rerank_window_overlap: float
    rerank_batch_size: int


class LoraCfg(_Strict):
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]
    per_device_batch_size: int
    grad_accum_steps: int
    learning_rate: float
    lr_scheduler: str
    warmup_ratio: float
    weight_decay: float
    epochs: int
    max_seq_len: int
    seed: int
    save_steps: int


class MemoProtocolCfg(_Strict):
    grounding_turns: int
    entity_turns: int
    answer_turns: int
    dead_end_threshold: int
    max_sub_questions: int
    memory_temperature_grounding: float
    memory_temperature_entity: float
    memory_temperature_answer: float
    memory_max_new_tokens: int
    memory_batch_size: int
    memory_prompt: Literal["official", "plain"]
    adapter: str
    merge_adapter: bool


class MemoDatagenCfg(_Strict):
    pilot_doc: str
    consolidation_max_pairs: int
    check_max_pairs: int
    entity_max_pairs: int
    crossdoc_anchors_per_doc: int
    crossdoc_candidates: int
    near_duplicate_cosine: float
    probe_size: int
    workers: int
    seed: int


class MemoUpdateCfg(_Strict):
    doc_id: str
    run_id: str
    epochs: int = Field(gt=0)
    replay_ratio: float = Field(ge=0)
    crossdoc_anchors: int = Field(ge=0)
    probe_size: int = Field(ge=0)
    serve_adapter: str


class EvaluationCfg(_Strict):
    rag_table_updated: str
    judge_workers: int = Field(gt=0)
    correct_threshold: float = Field(gt=0, le=1)
    bootstrap_samples: int = Field(gt=0)
    confidence: float = Field(gt=0, lt=1)
    seed: int


class ReportCfg(_Strict):
    """Run ids behind every reported number (Phase 5)."""

    eval_pre: str
    eval_post: str
    parse: str
    eval_set: str
    rag_ingest: str
    memo_datagen: list[str]
    memo_train: list[str]
    memo_train_models: list[str]
    rag_update: str
    memo_update: str
    memo_update_model: str
    probes: list[str]


class Config(_Strict):
    models: ModelsCfg
    paths: PathsCfg
    llm: LLMCfg
    gpu: GPUCfg
    chunking: ChunkingCfg
    retrieval: RetrievalCfg
    lora: LoraCfg
    memo_protocol: MemoProtocolCfg
    memo_datagen: MemoDatagenCfg
    memo_update: MemoUpdateCfg
    evaluation: EvaluationCfg
    report: ReportCfg

    def route(self, name: str) -> RouteCfg:
        try:
            return self.llm.routes[name]
        except KeyError:
            known = ", ".join(sorted(self.llm.routes))
            raise KeyError(f"Unknown LLM route {name!r}. Known routes: {known}") from None


# --- pricing ---------------------------------------------------------------


class PriceTier(_Strict):
    max_prompt_tokens: int | None  # None = no upper bound
    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float


class ModelPricing(_Strict):
    tiers: list[PriceTier]

    def tier_for(self, prompt_tokens: int) -> PriceTier:
        for tier in self.tiers:
            if tier.max_prompt_tokens is None or prompt_tokens <= tier.max_prompt_tokens:
                return tier
        return self.tiers[-1]


class LocalComputeCfg(_Strict):
    confirmed: bool
    gpu_board_power_w: float
    electricity_usd_per_kwh: float
    cloud_gpu_usd_per_hour: float
    cloud_gpu_reference: str


class Pricing(_Strict):
    as_of: str
    source: str
    anthropic: dict[str, ModelPricing]
    local_compute: LocalComputeCfg


# --- loading ---------------------------------------------------------------


def load_env() -> None:
    """Load .env without overriding variables already set in the shell.

    An empty ANTHROPIC_API_KEY (the .env.example default) is removed so it cannot shadow
    an `ant auth login` profile in the SDK's credential resolution.
    """
    load_dotenv(REPO_ROOT / ".env", override=False)
    if os.environ.get("ANTHROPIC_API_KEY", None) == "":
        del os.environ["ANTHROPIC_API_KEY"]


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=4)
def load_config(path: Path | str | None = None) -> Config:
    load_env()
    return Config.model_validate(_read_yaml(Path(path) if path else DEFAULT_CONFIG))


@lru_cache(maxsize=4)
def load_pricing(path: Path | str | None = None) -> Pricing:
    if path is None:
        path = load_config().paths.resolve("pricing")
    return Pricing.model_validate(_read_yaml(Path(path)))
