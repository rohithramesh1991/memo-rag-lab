"""The only module that calls the Anthropic API.

Every request goes through ``LLM.call``, which:
  * takes model, effort and max_tokens from a named route in configs/default.yaml;
  * never sends sampling parameters (temperature / top_p / top_k are a 400 on these models);
  * opts models listed under ``llm.server_side_fallback`` into the server-side refusal fallback;
  * checks ``stop_reason`` before reading content, recording ``refusal`` and ``max_tokens`` as
    outcomes rather than raising;
  * records the model that actually served the response, token usage and USD cost (summed over
    every attempt when a fallback ran) to telemetry and to an in-process ledger.

Structured output: pass a Pydantic model as ``output_format``. The request carries
``output_config.format`` built with ``anthropic.transform_schema``, and the reply is validated
only after ``stop_reason`` is known, so a truncated reply never loses its usage record.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError

from memo_rag_lab.config import Config, Pricing, load_config, load_pricing
from memo_rag_lab.telemetry import Telemetry

log = logging.getLogger(__name__)

FORBIDDEN_PARAMS = frozenset({"temperature", "top_p", "top_k"})
_OK_STOPS = frozenset({"end_turn", "stop_sequence"})


# --- usage and cost --------------------------------------------------------


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0

    @property
    def cache_write_tokens(self) -> int:
        return self.cache_write_5m_tokens + self.cache_write_1h_tokens

    @property
    def prompt_tokens(self) -> int:
        """Prompt length as the pricing page defines it: all input incl. cache reads and writes."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __iadd__(self, other: Usage) -> Usage:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_5m_tokens += other.cache_write_5m_tokens
        self.cache_write_1h_tokens += other.cache_write_1h_tokens
        return self


def cost_usd(model: str, usage: Usage, pricing: Pricing | None = None) -> float | None:
    """USD cost of one request on one model, or None if the model has no price entry."""
    pricing = pricing or load_pricing()
    entry = pricing.anthropic.get(model)
    if entry is None:
        return None
    t = entry.tier_for(usage.prompt_tokens)
    return (
        usage.input_tokens * t.input
        + usage.output_tokens * t.output
        + usage.cache_read_tokens * t.cache_read
        + usage.cache_write_5m_tokens * t.cache_write_5m
        + usage.cache_write_1h_tokens * t.cache_write_1h
    ) / 1_000_000


def _usage_from(obj: Any) -> Usage:
    """Usage from a top-level usage object or one usage.iterations entry."""
    write_5m = write_1h = 0
    breakdown = getattr(obj, "cache_creation", None)
    total_write = getattr(obj, "cache_creation_input_tokens", None) or 0
    if breakdown is not None:
        write_5m = breakdown.ephemeral_5m_input_tokens or 0
        write_1h = breakdown.ephemeral_1h_input_tokens or 0
    if write_5m + write_1h != total_write:  # no breakdown: treat all writes as 5-minute
        write_5m, write_1h = total_write, 0
    return Usage(
        input_tokens=getattr(obj, "input_tokens", 0) or 0,
        output_tokens=getattr(obj, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(obj, "cache_read_input_tokens", None) or 0,
        cache_write_5m_tokens=write_5m,
        cache_write_1h_tokens=write_1h,
    )


def account(message: Any, requested_model: str, pricing: Pricing | None = None):
    """Total usage, cost and fallback flag for a response, across every attempt.

    Top-level ``usage`` covers only the attempt that produced the message; when a server-side
    fallback ran, ``usage.iterations`` is the per-attempt source of truth, each billed at the
    rates of the model that ran it.
    """
    total = Usage()
    cost: float | None = 0.0
    fallback_used = False
    iterations = getattr(message.usage, "iterations", None) or []
    attempts = [(it, getattr(it, "model", None)) for it in iterations] or [
        (message.usage, message.model)
    ]
    for item, model in attempts:
        if getattr(item, "type", None) == "fallback_message":
            fallback_used = True
        u = _usage_from(item)
        total += u
        c = cost_usd(model or requested_model, u, pricing)
        cost = None if cost is None or c is None else cost + c
    return total, cost, fallback_used


# --- results ---------------------------------------------------------------


@dataclass
class LLMResult:
    route: str
    model: str  # requested
    served_model: str  # what actually produced the response (differs after a fallback)
    effort: str
    stop_reason: str | None
    text: str | None  # concatenated text blocks; None on refusal
    parsed: BaseModel | None = None
    parse_error: str | None = None
    refusal_category: str | None = None
    fallback_used: bool = False
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    wall_s: float = 0.0
    request_id: str | None = None
    message: Any = field(default=None, repr=False)  # raw BetaMessage

    @property
    def ok(self) -> bool:
        """True when the model finished normally and, if requested, the output parsed."""
        return self.stop_reason in _OK_STOPS and self.parse_error is None

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


# --- client ----------------------------------------------------------------


class LLM:
    def __init__(
        self,
        config: Config | None = None,
        telemetry: Telemetry | None = None,
        client: Any = None,
        pricing: Pricing | None = None,
    ):
        self.cfg = config or load_config()
        self.pricing = pricing or load_pricing()
        self.telemetry = telemetry
        self.client = client or anthropic.Anthropic(
            timeout=self.cfg.llm.timeout_s, max_retries=self.cfg.llm.max_retries
        )
        self.ledger: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for model in {r.model for r in self.cfg.llm.routes.values()}:
            if model not in self.pricing.anthropic:
                log.warning("No price entry for %s in pricing.yaml; its cost will be null", model)

    def _request(
        self, route: str, messages: list, system: Any, output_format: type[BaseModel] | None, extra
    ) -> dict:
        bad = FORBIDDEN_PARAMS & set(extra)
        if bad:
            raise ValueError(f"Sampling parameters are rejected by these models: {sorted(bad)}")
        r = self.cfg.route(route)
        output_config: dict[str, Any] = {"effort": r.effort}
        if output_format is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(output_format),
            }
        req: dict[str, Any] = {
            "model": r.model,
            "max_tokens": r.max_tokens or self.cfg.llm.default_max_tokens,
            "messages": messages,
            "output_config": output_config,
            **extra,
        }
        if system is not None:
            req["system"] = system
        fb = self.cfg.llm.server_side_fallback
        if r.model in fb.models:
            req["betas"] = [fb.beta]
            req["fallbacks"] = fb.mode
        return req

    def call(
        self,
        route: str,
        messages: list,
        *,
        system: Any = None,
        output_format: type[BaseModel] | None = None,
        run_system: str = "shared",
        stage: str = "query",
        step: str | None = None,
        question_id: str | None = None,
        log_fields: dict[str, Any] | None = None,
        **extra: Any,
    ) -> LLMResult:
        """Send one request on a named route.

        ``run_system``, ``stage``, ``step``, ``question_id`` and ``log_fields`` tag the
        telemetry event only; they are never sent to the API. ``extra`` passes other Messages
        API fields through (``cache_control``, ``stop_sequences``, ``metadata``...). API errors
        propagate after the SDK's retries and are logged to telemetry first.
        """
        req = self._request(route, messages, system, output_format, extra)
        tags = {
            "system": run_system,
            "stage": stage,
            "step": step or route,
            "question_id": question_id,
            **(log_fields or {}),
        }
        t0 = time.perf_counter()
        try:
            msg = self.client.beta.messages.create(**req)
        except anthropic.APIError as exc:
            self._log(
                {
                    **tags,
                    "wall_s": round(time.perf_counter() - t0, 3),
                    "model": req["model"],
                    "route": route,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        wall = time.perf_counter() - t0

        usage, cost, fallback_used = account(msg, req["model"], self.pricing)
        result = LLMResult(
            route=route,
            model=req["model"],
            served_model=msg.model,
            effort=req["output_config"]["effort"],
            stop_reason=msg.stop_reason,
            text=None,
            fallback_used=fallback_used,
            usage=usage,
            cost_usd=cost,
            wall_s=wall,
            request_id=getattr(msg, "_request_id", None),
            message=msg,
        )

        # stop_reason first, content second.
        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            result.refusal_category = getattr(details, "category", None) if details else None
            log.warning(
                "Route %s refused (category=%s, served by %s)",
                route,
                result.refusal_category,
                msg.model,
            )
        else:
            result.text = "".join(b.text for b in msg.content if b.type == "text")
            if msg.stop_reason == "max_tokens":
                log.warning("Route %s hit max_tokens=%s", route, req["max_tokens"])
                if output_format is not None:
                    result.parse_error = "truncated at max_tokens"
            elif output_format is not None:
                try:
                    result.parsed = output_format.model_validate_json(result.text)
                except ValidationError as exc:
                    result.parse_error = str(exc)

        self._record(result, tags)
        return result

    # --- ledger / telemetry ---------------------------------------------------

    def _record(self, r: LLMResult, tags: dict) -> None:
        row = self.ledger[(r.route, r.served_model)]
        row["calls"] += 1
        row["input_tokens"] += r.usage.input_tokens
        row["output_tokens"] += r.usage.output_tokens
        row["cache_read_tokens"] += r.usage.cache_read_tokens
        row["cache_write_tokens"] += r.usage.cache_write_tokens
        row["cost_usd"] += r.cost_usd or 0.0
        row["refusals"] += r.refused
        row["truncated"] += r.truncated
        row["fallbacks"] += r.fallback_used
        self._log(
            {
                **tags,
                "wall_s": round(r.wall_s, 3),
                "model": r.model,
                "served_model": r.served_model,
                "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens,
                "cache_read_tokens": r.usage.cache_read_tokens,
                "cache_write_tokens": r.usage.cache_write_tokens,
                "cost_usd": r.cost_usd,
                "route": r.route,
                "effort": r.effort,
                "stop_reason": r.stop_reason,
                "refusal_category": r.refusal_category,
                "fallback_used": r.fallback_used,
                "parse_error": r.parse_error,
                "request_id": r.request_id,
            }
        )

    def _log(self, event: dict) -> None:
        if self.telemetry is not None:
            self.telemetry.log(**event)

    @property
    def total_cost_usd(self) -> float:
        return sum(row["cost_usd"] for row in self.ledger.values())

    def ledger_rows(self) -> list[dict]:
        return [
            {"route": route, "served_model": model, **{k: v for k, v in row.items()}}
            for (route, model), row in sorted(self.ledger.items())
        ]
