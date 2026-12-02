"""Contextual retrieval: Haiku writes a short context for every chunk.

Each request sends the whole document as a cached prefix (system prompt, then the page-tagged
document with ``cache_control``) and the chunk as the varying suffix. A document's first chunk
is sent alone so it writes the cache; the second must show a cache read before the rest go out
in parallel, otherwise the document is stopped rather than paid for at the uncached price.

Results are appended per chunk to ``contexts.jsonl`` in the document's parsed directory, keyed by
chunk id and text hash, so an interrupted run resumes and a re-chunked document is redone.
A refused or truncated chunk is recorded with an empty context; the index then falls back to the
chunk text alone for it and flags it.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from memo_rag_lab.chunking import Chunk
from memo_rag_lab.config import Config, load_config, load_pricing
from memo_rag_lab.corpus import Doc
from memo_rag_lab.llm import LLM, Usage, cost_usd
from memo_rag_lab.parsing import parsed_dir, render_tagged

ROUTE = "contextualize"
CONTEXT_VERSION = 1

SYSTEM = (
    "You help a search system index excerpts of SEC filings. You are given a whole document and "
    "one chunk of it, and you write a short context that situates the chunk within the document "
    "so that the chunk can be found by search."
)

INSTRUCTION = """\
Here is the chunk we want to situate within the whole document above:
<chunk>
{chunk}
</chunk>
Write a short, succinct context of 50 to 100 tokens that situates this chunk within the overall \
document, to improve search retrieval of the chunk. Name the company, the fiscal period and the \
section the chunk comes from. If the chunk contains a table, say what the table measures and its \
units. Answer only with the context and nothing else."""

# Dry-run estimates. 3.1 chars/token was measured on this corpus (Sonnet 5.5, same tokenizer
# family); 2.35 is the dense-table worst case measured in the smoke test.
CHARS_PER_TOKEN = 3.1
CHARS_PER_TOKEN_HIGH = 2.35
OUTPUT_TOKENS_EST = 150  # ~100-token context plus light thinking at effort low


class CacheNotHitError(RuntimeError):
    pass


def contexts_path(doc: Doc, cfg: Config | None = None):
    return parsed_dir(doc, cfg) / "contexts.jsonl"


def load_contexts(doc: Doc, cfg: Config | None = None) -> dict[str, dict]:
    """Latest record per chunk id (later lines win)."""
    path = contexts_path(doc, cfg)
    out: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["chunk_id"]] = rec
    return out


def is_done(rec: dict | None, chunk: Chunk) -> bool:
    return bool(
        rec
        and rec.get("ok")
        and rec.get("text_sha") == chunk.text_sha
        and rec.get("context_version") == CONTEXT_VERSION
    )


def build_messages(doc_text: str, chunk: Chunk) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": doc_text, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": INSTRUCTION.format(chunk=chunk.text)},
            ],
        }
    ]


@dataclass
class DocEstimate:
    doc_id: str
    n_chunks: int
    doc_tokens: int
    suffix_tokens: int
    cost_cached: float
    cost_uncached: float
    cost_ceiling: float
    tokens_input: int = 0
    tokens_cache_read: int = 0
    tokens_cache_write: int = 0
    tokens_output: int = 0


def estimate_doc(
    doc: Doc, chunks: list[Chunk], cfg: Config, chars_per_token: float = CHARS_PER_TOKEN
) -> DocEstimate:
    """Token and cost estimate for contextualizing the chunks still to do, without API calls."""
    pricing = load_pricing()
    route = cfg.route(ROUTE)
    max_tokens = route.max_tokens or cfg.llm.default_max_tokens
    done = load_contexts(doc, cfg)
    todo = [c for c in chunks if not is_done(done.get(c.chunk_id), c)]
    doc_tok = round((len(SYSTEM) + len(render_tagged(doc, cfg))) / chars_per_token)
    suffixes = [round(len(INSTRUCTION.format(chunk=c.text)) / chars_per_token) for c in todo]

    def price(u: Usage) -> float:
        return cost_usd(route.model, u, pricing) or 0.0

    cached = uncached = ceiling = 0.0
    est = DocEstimate(doc.doc_id, len(todo), doc_tok, sum(suffixes), 0, 0, 0)
    for i, sfx in enumerate(suffixes):
        first = i == 0
        u = Usage(
            input_tokens=sfx,
            output_tokens=OUTPUT_TOKENS_EST,
            cache_write_5m_tokens=doc_tok if first else 0,
            cache_read_tokens=0 if first else doc_tok,
        )
        cached += price(u)
        uncached += price(Usage(input_tokens=doc_tok + sfx, output_tokens=OUTPUT_TOKENS_EST))
        ceiling += price(
            Usage(
                input_tokens=sfx,
                output_tokens=max_tokens,
                cache_write_5m_tokens=doc_tok if first else 0,
                cache_read_tokens=0 if first else doc_tok,
            )
        )
        est.tokens_input += sfx
        est.tokens_output += OUTPUT_TOKENS_EST
        est.tokens_cache_write += u.cache_write_5m_tokens
        est.tokens_cache_read += u.cache_read_tokens
    est.cost_cached, est.cost_uncached, est.cost_ceiling = cached, uncached, ceiling
    return est


@dataclass
class DocResult:
    doc_id: str
    done: int = 0
    failed: list[str] = field(default_factory=list)
    skipped: int = 0
    cost_usd: float = 0.0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def contextualize_doc(
    llm: LLM, doc: Doc, chunks: list[Chunk], cfg: Config | None = None, workers: int = 8
) -> DocResult:
    cfg = cfg or load_config()
    path = contexts_path(doc, cfg)
    existing = load_contexts(doc, cfg)
    todo = [c for c in chunks if not is_done(existing.get(c.chunk_id), c)]
    result = DocResult(doc.doc_id, skipped=len(chunks) - len(todo))
    if not todo:
        return result
    doc_text = render_tagged(doc, cfg)
    lock = threading.Lock()

    def one(chunk: Chunk) -> dict:
        r = llm.call(
            ROUTE,
            build_messages(doc_text, chunk),
            system=SYSTEM,
            run_system="rag",
            stage="ingest",
            step="contextualize",
            log_fields={"doc_id": doc.doc_id, "chunk_id": chunk.chunk_id},
        )
        context = " ".join((r.text or "").split()) if r.ok else ""
        rec = {
            "chunk_id": chunk.chunk_id,
            "text_sha": chunk.text_sha,
            "context_version": CONTEXT_VERSION,
            "ok": bool(r.ok and context),
            "context": context,
            "stop_reason": r.stop_reason,
            "refusal_category": r.refusal_category,
            "model": r.model,
            "served_model": r.served_model,
            "input_tokens": r.usage.input_tokens,
            "cache_read_tokens": r.usage.cache_read_tokens,
            "cache_write_tokens": r.usage.cache_write_tokens,
            "output_tokens": r.usage.output_tokens,
            "cost_usd": r.cost_usd,
        }
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            result.cost_usd += r.cost_usd or 0.0
            result.cache_read_tokens += r.usage.cache_read_tokens
            result.cache_write_tokens += r.usage.cache_write_tokens
            if rec["ok"]:
                result.done += 1
            else:
                result.failed.append(chunk.chunk_id)
        return rec

    # First request writes the cache; the second must read it before going parallel.
    head = [one(c) for c in todo[:2]]
    if len(head) == 2 and head[1]["cache_read_tokens"] == 0:
        raise CacheNotHitError(
            f"{doc.doc_id}: second request read nothing from the prompt cache "
            f"(first wrote {head[0]['cache_write_tokens']} tokens); stopping this document"
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo[2:]))
    return result


def contextualized_text(context: str, text: str) -> str:
    return f"{context}\n\n{text}" if context else text
