"""Phase 1 API gate: both Claude models answer through llm.py, with cost recorded.

Checks, per model (reasoning and bulk routes from configs/default.yaml):
  1. a plain text reply;
  2. a structured-output reply validated against a Pydantic schema.
With --cache-check, also sends the same ~3K-token prefix twice on the bulk route and confirms
the second request reads it from the prompt cache.

Total spend is well under one cent.

    uv run python scripts/smoke_api.py [--cache-check]
"""

from __future__ import annotations

import sys

import anthropic
import typer
from pydantic import BaseModel

from memo_rag_lab.config import load_config
from memo_rag_lab.llm import LLM, LLMResult
from memo_rag_lab.telemetry import Telemetry, new_run_id


class FilingFacts(BaseModel):
    company: str
    fiscal_year: int
    revenue_usd_millions: float


FACT_SENTENCE = (
    "Acme Semiconductor reported revenue of $4,812 million for fiscal year 2025, "
    "up 12% from the prior year."
)

CREDENTIAL_HELP = """
No usable Anthropic credentials. Either:
  * put ANTHROPIC_API_KEY=sk-ant-... in .env (copied from .env.example), or
  * run `ant auth login` and leave ANTHROPIC_API_KEY blank.
A Claude Max subscription does not authenticate API calls by itself; API usage is billed to a
Claude Console account (Max plans include monthly API credits you claim in the Console).
""".strip()


def _show(label: str, r: LLMResult) -> None:
    served = r.served_model + (" (FALLBACK)" if r.fallback_used else "")
    cost = f"${r.cost_usd:.6f}" if r.cost_usd is not None else "n/a"
    print(f"  {label}: stop={r.stop_reason} served_by={served} effort={r.effort}")
    print(
        f"    tokens in={r.usage.input_tokens} out={r.usage.output_tokens} "
        f"cache_read={r.usage.cache_read_tokens} cache_write={r.usage.cache_write_tokens} "
        f"cost={cost} wall={r.wall_s:.2f}s"
    )
    if r.refused:
        print(f"    refusal category: {r.refusal_category}")
    elif r.parsed is not None:
        print(f"    parsed: {r.parsed.model_dump()}")
    else:
        print(f"    text: {(r.text or '').strip()[:200]!r}")
    if r.parse_error:
        print(f"    parse error: {r.parse_error[:300]}")


def _cache_document() -> str:
    # Deterministic filler, ~3K tokens: well above the 512-token minimum cacheable prefix.
    rows = [
        f"Segment {i:03d}: revenue ${1000 + 37 * i:,} million; operating margin {10 + i % 17}%; "
        f"headcount {2000 + 11 * i:,}; region {['Americas', 'EMEA', 'APAC'][i % 3]}."
        for i in range(120)
    ]
    return "SYNTHETIC SEGMENT TABLE (smoke test)\n" + "\n".join(rows)


def main(cache_check: bool = typer.Option(False, help="Also verify prompt-cache reads")) -> None:
    cfg = load_config()
    tel = Telemetry(new_run_id("smoke-api"))
    checks: list[tuple[str, bool]] = []

    try:
        llm = LLM(cfg, telemetry=tel)
        for role, route in (("reasoning", "smoke_reasoning"), ("bulk", "smoke_bulk")):
            model = cfg.route(route).model
            print(f"\n== {role}: {model} (route {route})")

            r = llm.call(
                route,
                [{"role": "user", "content": "Reply with exactly one word: pong"}],
                stage="smoke",
                step=f"{route}:text",
            )
            _show("text", r)
            checks.append((f"{model} text reply", r.ok and "pong" in (r.text or "").lower()))

            r = llm.call(
                route,
                [
                    {
                        "role": "user",
                        "content": f"Extract the facts from this sentence.\n\n{FACT_SENTENCE}",
                    }
                ],
                output_format=FilingFacts,
                stage="smoke",
                step=f"{route}:structured",
            )
            _show("structured", r)
            p = r.parsed
            checks.append(
                (
                    f"{model} structured output",
                    r.ok
                    and p is not None
                    and p.fiscal_year == 2025
                    and abs(p.revenue_usd_millions - 4812) < 0.5,
                )
            )

        if cache_check:
            route = "smoke_bulk"
            print(f"\n== prompt cache: {cfg.route(route).model}")
            doc = _cache_document()
            content = [
                {"type": "text", "text": doc, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "How many segments are listed? Answer with a number."},
            ]
            first = llm.call(
                route, [{"role": "user", "content": content}], stage="smoke", step="cache:first"
            )
            _show("first", first)
            second = llm.call(
                route, [{"role": "user", "content": content}], stage="smoke", step="cache:second"
            )
            _show("second", second)
            checks.append(("prompt cache read on 2nd request", second.usage.cache_read_tokens > 0))

    except anthropic.AuthenticationError as exc:
        print(f"\nFAIL: authentication rejected ({exc.status_code}).\n{CREDENTIAL_HELP}")
        sys.exit(1)
    except anthropic.PermissionDeniedError as exc:
        print(
            f"\nFAIL: permission denied ({exc.status_code}): {exc.message}\n"
            "The key is valid but this account cannot use the model or the beta feature."
        )
        sys.exit(1)
    except anthropic.NotFoundError as exc:
        print(
            f"\nFAIL: not found ({exc.status_code}): {exc.message}\n"
            "Check the model IDs in configs/default.yaml."
        )
        sys.exit(1)
    except anthropic.BadRequestError as exc:
        print(f"\nFAIL: bad request ({exc.status_code}): {exc.message}")
        if "credit balance" in str(exc.message).lower():
            print(
                "The account has no API credits. Add credits or claim plan credits in the Console."
            )
        sys.exit(1)
    except anthropic.APIConnectionError as exc:
        print(f"\nFAIL: could not reach the API: {exc}")
        sys.exit(1)
    except anthropic.AnthropicError as exc:  # e.g. no credentials resolvable at all
        print(f"\nFAIL: {type(exc).__name__}: {exc}\n{CREDENTIAL_HELP}")
        sys.exit(1)

    print("\n== ledger")
    for row in llm.ledger_rows():
        print(
            f"  {row['route']:<16} {row['served_model']:<20} calls={int(row['calls'])} "
            f"cost=${row['cost_usd']:.6f}"
        )
    print(f"  total ${llm.total_cost_usd:.6f}")

    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    print(f"\ntelemetry: {tel.path}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    typer.run(main)
