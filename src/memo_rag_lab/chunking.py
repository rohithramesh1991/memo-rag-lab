"""Structure-aware chunking of parsed excerpts, shared by System A (RAG) and System B (MeMo).

Input is the saved DoclingDocument (``docling.json``) and the excerpt's page map. Rules:

- Chunks follow the heading structure. Docling marks every heading level 1, so the hierarchy is
  inferred from the heading text: Item headings (and Intel's MD&A / Risk Factors) are major,
  notes and risk categories are sub-sections, everything else is minor. A major or sub heading
  always starts a new chunk; a minor heading does once the current chunk reaches ``min_tokens``.
- Prose is packed to about ``target_tokens`` (never more than ``max_tokens``); when a chunk is
  cut for size, the next one repeats about ``overlap_tokens`` of its tail, sentence-aligned.
- A table is never separated from its title: trailing headings and a short lead-in sentence
  ending in ":" travel with the table. A table over ``max_tokens`` is split into row groups,
  each repeating the lead-in and the header rows.
- Excerpts can be non-contiguous, so text is never merged across a page-range gap.

Token counts use the embedding model's tokenizer (bge-m3), the budget that matters for
embedding and reranking. Output per document: ``chunks.jsonl`` and ``chunks_meta.json`` in the
document's parsed directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

from pydantic import BaseModel

from memo_rag_lab.config import ChunkingCfg, Config, load_config
from memo_rag_lab.corpus import Doc
from memo_rag_lab.parsing import MARKDOWN_OPTIONS, cache_state, parsed_dir, read_meta

CHUNK_VERSION = 2  # 2: page_spans metadata (chunk text unchanged, so contexts stay valid)

TokenCounter = Callable[[str], int]

_MAJOR = re.compile(
    r"^(item\s+\d+[a-c]?\b|management['’]s discussion and analysis\b|risk factors$"
    r"|notes to (the )?(condensed )?consolidated financial statements|other key information$"
    r"|financial statements and supplemental details$)",
    re.IGNORECASE,
)
_SUB = re.compile(
    r"^(note\s+\d+\b|\d{1,2}\.\s+[A-Z]|risks related to\b|(condensed )?consolidated "
    r"(statements?|balance sheets?)\b)",
    re.IGNORECASE,
)
_PART = re.compile(r"^part\s+[ivx]+\b", re.IGNORECASE)
# Running page headers Docling sometimes reports as headings.
_NOISE = re.compile(
    r"^(table of contents|.*\b(corporation|inc\.?) and subsidiaries|broadcom inc\.?)$",
    re.IGNORECASE,
)
# Statement and note headings often carry the company name: "NVIDIA Corporation and Subsidiaries
# Consolidated Balance Sheets (In millions)". Classify and compare them without it.
_COMPANY_PREFIX = re.compile(r"^.*?\b(corporation|inc\.?)( and subsidiaries)?\s+", re.IGNORECASE)
_CONTINUED = re.compile(r"\s*\(continued\)\s*$", re.IGNORECASE)

# Sections and text smaller than this are merged rather than given a chunk of their own.
SMALL_TOKENS = 200
FOOTNOTE_TOKENS = 150
_TABLE_SEP = re.compile(r"^\|(\s*:?-+:?\s*\|)+\s*$")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(“\"$•-])")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    filing_id: str
    company: str
    ticker: str
    form: str
    fiscal_year: int
    fiscal_period: str
    split: str
    section_path: str
    page_start: int
    page_end: int
    pages: list[int]
    is_table: bool
    n_tokens: int
    text: str
    text_sha: str
    page_spans: list[tuple[int, int]] = []  # (char offset in text, source page) per page start


@dataclass
class Block:
    kind: str  # "heading", "text" or "table"
    text: str
    pages: tuple[int, ...]
    path: tuple[str, str, str]
    tokens: int
    level: int = 3  # headings: 0 part, 1 major, 2 sub, 3 minor
    header: list[str] = field(default_factory=list)  # tables: header rows + separator
    rows: list[str] = field(default_factory=list)  # tables: body rows


@lru_cache(maxsize=2)
def _tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def default_token_counter(cfg: Config | None = None) -> TokenCounter:
    tok = _tokenizer((cfg or load_config()).models.embedding)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def _canon(text: str) -> str:
    """A heading without a leading company name or a trailing "(Continued)"."""
    stripped = _COMPANY_PREFIX.sub("", text) if _COMPANY_PREFIX.match(text) else text
    return _CONTINUED.sub("", stripped).strip()


def _heading_level(text: str) -> int:
    text = _canon(text)
    if _PART.match(text):
        return 0
    if _MAJOR.match(text):
        return 1
    if _SUB.match(text):
        return 2
    return 3


def _next_path(path: tuple[str, str, str], heading: str, level: int) -> tuple[str, str, str]:
    major, sub, _ = path
    if level == 0:
        return path
    if level == 1:
        return (heading, "", "")
    if level == 2:
        return (major, heading, "")
    return (major, sub, heading)


def extract_blocks(dl_doc, doc: Doc, count: TokenCounter) -> list[Block]:
    """The document's body items in reading order, with source pages and section paths."""
    from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams
    from docling_core.types.doc import (
        ContentLayer,
        ListItem,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
        TitleItem,
    )

    serializer = MarkdownDocSerializer(doc=dl_doc, params=MarkdownParams(**MARKDOWN_OPTIONS))
    path: tuple[str, str, str] = ("", "", "")
    last_page = doc.page_map[0]
    blocks: list[Block] = []
    for item, _ in dl_doc.iterate_items(included_content_layers={ContentLayer.BODY}):
        if isinstance(item, PictureItem):
            continue
        pages = tuple(sorted({doc.source_page(p.page_no) for p in item.prov})) or (last_page,)
        if pages[0] > last_page + 1:
            path = ("", "", "")  # page-range gap: the section we were in was cut
        last_page = pages[-1]
        if isinstance(item, SectionHeaderItem | TitleItem):
            text = " ".join(item.text.split())
            if not text or _NOISE.match(text):
                continue
            text = _canon(text) or text
            level = _heading_level(text)
            if level in (1, 2) and _canon(text).lower() == _canon(path[level - 1]).lower():
                continue  # a running header repeated on every page: not a new section
            path = _next_path(path, text, level)
            blocks.append(Block("heading", f"## {text}", pages, path, count(text) + 2, level))
        elif isinstance(item, TableItem):
            md = serializer.serialize(item=item).text.strip()
            lines = [ln for ln in md.splitlines() if ln.strip()]
            sep = next((i for i, ln in enumerate(lines) if _TABLE_SEP.match(ln)), None)
            header, rows = (lines[: sep + 1], lines[sep + 1 :]) if sep is not None else ([], lines)
            if rows or header:
                blocks.append(Block("table", md, pages, path, count(md), header=header, rows=rows))
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if not text:
                continue
            if isinstance(item, ListItem):
                text = f"- {text}"
            blocks.append(Block("text", text, pages, path, count(text)))
    return blocks


def _split_long_text(block: Block, limit: int, count: TokenCounter) -> list[Block]:
    """Split a text block over ``limit`` tokens at sentence (or, failing that, word) bounds."""
    pieces = _SENTENCE.split(block.text)
    if len(pieces) == 1:
        words = block.text.split()
        step = max(1, len(words) * limit // max(block.tokens, 1))
        pieces = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
    out: list[Block] = []
    buf: list[str] = []
    for piece in pieces:
        candidate = " ".join([*buf, piece])
        if buf and count(candidate) > limit:
            text = " ".join(buf)
            out.append(Block("text", text, block.pages, block.path, count(text)))
            buf = [piece]
        else:
            buf.append(piece)
    if buf:
        text = " ".join(buf)
        out.append(Block("text", text, block.pages, block.path, count(text)))
    return out


def _tail(text: str, limit: int, count: TokenCounter) -> str:
    """The last whole sentences of ``text`` that fit in ``limit`` tokens ('' if none fit)."""
    sentences = _SENTENCE.split(text)
    tail: list[str] = []
    for sentence in reversed(sentences):
        if count(" ".join([sentence, *tail])) > limit:
            break
        tail.insert(0, sentence)
    return " ".join(tail) if len(tail) < len(sentences) else ""


def pack_blocks(blocks: list[Block], params: ChunkingCfg, count: TokenCounter) -> list[list[Block]]:
    """Group blocks into chunks (each a list of blocks) following the module's rules."""
    chunks: list[list[Block]] = []
    cur: list[Block] = []

    def size(bs: list[Block]) -> int:
        return sum(b.tokens for b in bs) + 2 * max(len(bs) - 1, 0)  # "\n\n" joins

    def has_content(bs: list[Block]) -> bool:
        return any(b.kind != "heading" for b in bs)

    def flush(overlap: bool = False) -> None:
        nonlocal cur
        if not has_content(cur):
            return  # headings alone wait for their content
        chunks.append(cur)
        carry: list[Block] = []
        if overlap and cur[-1].kind == "text":
            tail = _tail(cur[-1].text, params.overlap_tokens, count)
            if tail:
                last = cur[-1]
                carry = [Block("text", tail, last.pages[-1:], last.path, count(tail))]
        cur = carry

    after_table = False  # the last chunk is a table that can still take its footnotes
    for b in blocks:
        if cur and b.pages[0] > max(p for x in cur for p in x.pages) + 1:
            flush()  # page-range gap: never merge across it
            cur = []  # headings stranded before the gap belong to text that was cut
        if after_table and chunks and not cur:
            # Short text right after a table ("(1) ...", "See accompanying notes") is its
            # footnote: keep it with the table while it fits.
            fits = size(chunks[-1]) + b.tokens + 2 <= params.max_tokens
            if b.kind == "text" and b.tokens <= FOOTNOTE_TOKENS and fits:
                chunks[-1].append(b)
                continue
            after_table = False
        if b.kind == "heading":
            # Major and sub headings start a chunk, unless what precedes is a tiny section
            # ("Item 4. Not applicable."), which merges into the next one instead.
            threshold = SMALL_TOKENS if b.level <= 2 else params.min_tokens
            if has_content(cur) and size(cur) >= threshold:
                flush()
            cur.append(b)
        elif b.kind == "table":
            intro: list[Block] = []
            if has_content(cur) and size(cur) <= SMALL_TOKENS:
                intro, cur = cur, []  # a short lead-in travels with the table
            else:
                while cur and cur[-1].kind == "heading":
                    intro.insert(0, cur.pop())
                last = cur[-1] if cur else None
                if (
                    last is not None
                    and last.kind == "text"
                    and last.tokens <= 120
                    and (last.text.rstrip().endswith(":") or not intro)
                ):
                    intro.insert(0, cur.pop())
                    while cur and cur[-1].kind == "heading":
                        intro.insert(0, cur.pop())
            flush()
            cur = []
            chunks.extend(_table_chunks(b, intro, params, count))
            after_table = True
        else:
            parts = (
                [b]
                if b.tokens <= params.max_tokens
                else _split_long_text(b, params.target_tokens, count)
            )
            for part in parts:
                too_big = size(cur) + part.tokens + 2 > params.max_tokens
                if has_content(cur) and (too_big or size(cur) >= params.target_tokens):
                    flush(overlap=True)
                cur.append(part)
    flush()
    return chunks


def _table_chunks(
    table: Block, intro: list[Block], params: ChunkingCfg, count: TokenCounter
) -> list[list[Block]]:
    lead = size_of(intro) + (2 if intro else 0)
    if lead + table.tokens <= params.max_tokens or not table.rows:
        return [[*intro, table]]
    header = "\n".join(table.header)
    budget = params.max_tokens - lead - count(header) - 2
    groups: list[list[str]] = [[]]
    used = 0
    for row in table.rows:
        t = count(row) + 1
        if groups[-1] and used + t > budget:
            groups.append([])
            used = 0
        groups[-1].append(row)
        used += t
    out = []
    for rows in groups:
        text = "\n".join([*table.header, *rows])
        out.append([*intro, Block("table", text, table.pages, table.path, count(text))])
    return out


def size_of(blocks: list[Block]) -> int:
    return sum(b.tokens for b in blocks) + 2 * max(len(blocks) - 1, 0)


def build_chunks(dl_doc, doc: Doc, params: ChunkingCfg, count: TokenCounter) -> list[Chunk]:
    groups = pack_blocks(extract_blocks(dl_doc, doc, count), params, count)
    chunks = []
    for i, group in enumerate(groups):
        text = "\n\n".join(b.text for b in group)
        pages = sorted({p for b in group for p in b.pages})
        first = next((b for b in group if b.kind != "heading"), group[0])
        heading = next((b for b in group if b.kind == "heading"), None)
        path = (heading or first).path
        # Where each source page starts in the text, so answers can cite the exact page.
        offsets, spans = 0, []
        for b in group:
            if not spans or spans[-1][1] != b.pages[0]:
                spans.append((offsets, b.pages[0]))
            offsets += len(b.text) + 2
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-c{i:04d}",
                doc_id=doc.doc_id,
                filing_id=doc.filing_id,
                company=doc.company,
                ticker=doc.ticker,
                form=doc.form,
                fiscal_year=doc.fiscal_year,
                fiscal_period=doc.fiscal_period,
                split=doc.split,
                section_path=" > ".join(p for p in path if p),
                page_start=pages[0],
                page_end=pages[-1],
                pages=pages,
                is_table=any(b.kind == "table" for b in group),
                n_tokens=count(text),
                text=text,
                text_sha=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                page_spans=spans,
            )
        )
    return chunks


def text_with_page_markers(text: str, page_spans: list[tuple[int, int]]) -> str:
    """The chunk text with a ``[page N]`` line wherever a new source page begins."""
    if not page_spans:
        return text
    parts = []
    for i, (start, page) in enumerate(page_spans):
        end = page_spans[i + 1][0] if i + 1 < len(page_spans) else len(text)
        parts.append(f"[page {page}]\n{text[start:end].strip()}")
    return "\n\n".join(parts)


def _params_key(params: ChunkingCfg, cfg: Config) -> dict:
    return {
        "chunk_version": CHUNK_VERSION,
        "tokenizer": cfg.models.embedding,
        **params.model_dump(),
    }


def chunks_current(doc: Doc, cfg: Config | None = None) -> bool:
    cfg = cfg or load_config()
    path = parsed_dir(doc, cfg) / "chunks_meta.json"
    if not path.exists() or cache_state(doc, cfg) != "current":
        return False
    meta = json.loads(path.read_text(encoding="utf-8"))
    parse_meta = read_meta(doc, cfg) or {}
    return (
        meta.get("params") == _params_key(cfg.chunking, cfg)
        and meta.get("excerpt_sha256") == doc.sha256
        and meta.get("export_version") == parse_meta.get("export_version")
    )


def chunk_doc(doc: Doc, cfg: Config | None = None, count: TokenCounter | None = None) -> dict:
    """Chunk one parsed document and write chunks.jsonl and chunks_meta.json. Returns the meta."""
    from docling_core.types.doc import DoclingDocument

    cfg = cfg or load_config()
    if cache_state(doc, cfg) != "current":
        raise FileNotFoundError(f"{doc.doc_id} has no current parse; run scripts/parse_corpus.py")
    count = count or default_token_counter(cfg)
    out = parsed_dir(doc, cfg)
    dl_doc = DoclingDocument.load_from_json(out / "docling.json")
    chunks = build_chunks(dl_doc, doc, cfg.chunking, count)
    (out / "chunks_meta.json").unlink(missing_ok=True)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    sizes = sorted(c.n_tokens for c in chunks)
    meta = {
        "doc_id": doc.doc_id,
        "excerpt_sha256": doc.sha256,
        "export_version": (read_meta(doc, cfg) or {}).get("export_version"),
        "params": _params_key(cfg.chunking, cfg),
        "n_chunks": len(chunks),
        "n_table_chunks": sum(c.is_table for c in chunks),
        "tokens_total": sum(sizes),
        "tokens_median": sizes[len(sizes) // 2] if sizes else 0,
        "tokens_max": sizes[-1] if sizes else 0,
        "over_max": sum(1 for s in sizes if s > cfg.chunking.max_tokens),
    }
    (out / "chunks_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_chunks(doc: Doc, cfg: Config | None = None) -> list[Chunk]:
    cfg = cfg or load_config()
    if not chunks_current(doc, cfg):
        raise FileNotFoundError(f"{doc.doc_id} has no current chunks; run the RAG ingest")
    with (parsed_dir(doc, cfg) / "chunks.jsonl").open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
