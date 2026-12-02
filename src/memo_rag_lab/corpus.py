"""Corpus manifest: the filings, the excerpts sliced from them, and each excerpt's page map.

Page numbers throughout the project are 1-indexed pages of the downloaded filing PDF
(``source_file``), never printed page labels, which drift within a filing (Broadcom's skip an
unnumbered auditor's-report page). An excerpt's ``page_map`` turns its own page index back into
source pages, so a citation ``[doc_id p.N]`` can be checked by opening the download at page N.

Base excerpts are the indexed and trained corpus. The fresh filing is held out until the update
experiment: use ``Manifest.docs("base")`` everywhere else.
"""

from __future__ import annotations

import hashlib
import io
import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pypdf import PdfReader, PdfWriter

from memo_rag_lab.config import REPO_ROOT, Config, load_config

Split = Literal["base", "fresh"]
EXCERPT_SUBDIR = "excerpts"

MANIFEST_HEADER = """\
# Corpus manifest for memo-rag-lab.
#
# Edit filings and excerpt page ranges here, then run
#     uv run python scripts/prepare_corpus.py
# to slice each excerpt from its downloaded filing and fill in n_pages, source_n_pages and the
# SHA-256 fields. That script rewrites this file: keep remarks in `notes`, not in comments.
#
# Page numbers are 1-indexed pages of the downloaded PDF (source_file), not printed page labels.
# split: base = the corpus both systems index and train on. fresh = held out until the update
# experiment; it must stay out of every index, training file and prompt before then.
"""

_RANGE = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+))?\s*$")
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def parse_pages(spec: str) -> list[tuple[int, int]]:
    """``"4-31, 51-55, 61"`` -> ``[(4, 31), (51, 55), (61, 61)]``.

    Ranges are 1-indexed and inclusive, and must be ascending and non-overlapping.
    """
    ranges: list[tuple[int, int]] = []
    for part in str(spec).split(","):
        m = _RANGE.match(part)
        if not m:
            raise ValueError(f"bad page range {part.strip()!r} in {spec!r}")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if a < 1 or b < a:
            raise ValueError(f"bad page range {part.strip()!r} in {spec!r}")
        if ranges and a <= ranges[-1][1]:
            raise ValueError(f"page ranges must be ascending and disjoint: {spec!r}")
        ranges.append((a, b))
    return ranges


def format_pages(ranges: list[tuple[int, int]]) -> str:
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in ranges)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Excerpt(_Model):
    doc_id: str
    title: str
    sections: list[str]
    pages: str
    n_pages: int | None = None
    sha256: str | None = None

    @field_validator("doc_id")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not _SLUG.match(v):
            raise ValueError(f"doc_id must be a lowercase slug, got {v!r}")
        return v

    @field_validator("pages")
    @classmethod
    def _normalise(cls, v: str) -> str:
        return format_pages(parse_pages(v))

    @property
    def ranges(self) -> list[tuple[int, int]]:
        return parse_pages(self.pages)

    @property
    def page_map(self) -> list[int]:
        """Source page for each excerpt page: ``page_map[i]`` is excerpt page ``i + 1``."""
        return [p for a, b in self.ranges for p in range(a, b + 1)]


class Filing(_Model):
    filing_id: str
    company: str
    ticker: str
    form: Literal["10-K", "10-Q", "8-K"]
    fiscal_year: int
    fiscal_period: str
    period_end: date
    filed: date
    split: Split
    source_file: str
    source_url: str | None = None
    accession: str | None = None
    notes: str | None = None
    source_n_pages: int | None = None
    source_sha256: str | None = None
    excerpts: list[Excerpt]

    @model_validator(mode="after")
    def _excerpts_disjoint(self) -> Filing:
        seen: dict[int, str] = {}
        for ex in self.excerpts:
            for p in ex.page_map:
                if p in seen:
                    raise ValueError(
                        f"{self.filing_id}: page {p} is in both {seen[p]} and {ex.doc_id}"
                    )
                seen[p] = ex.doc_id
        return self

    @property
    def source_path(self) -> Path:
        return REPO_ROOT / self.source_file


class Doc(BaseModel):
    """One corpus document (an excerpt) with its filing's metadata, as downstream code sees it."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filing_id: str
    company: str
    ticker: str
    form: str
    fiscal_year: int
    fiscal_period: str
    period_end: date
    split: Split
    title: str
    sections: list[str]
    path: Path
    page_map: list[int]
    sha256: str | None

    def source_page(self, excerpt_page: int) -> int:
        """Source-PDF page number for a 1-indexed page of the excerpt."""
        return self.page_map[excerpt_page - 1]


def excerpt_path(split: Split, doc_id: str, cfg: Config | None = None) -> Path:
    cfg = cfg or load_config()
    root = cfg.paths.resolve("raw_pdfs" if split == "base" else "fresh_pdfs")
    return root / EXCERPT_SUBDIR / f"{doc_id}.pdf"


class Manifest(_Model):
    version: int = 1
    filings: list[Filing]

    @model_validator(mode="after")
    def _unique_ids(self) -> Manifest:
        # Filing ids and doc ids are separate namespaces: a one-excerpt filing may share its id.
        for kind, ids in (
            ("filing_id", [f.filing_id for f in self.filings]),
            ("doc_id", [e.doc_id for f in self.filings for e in f.excerpts]),
        ):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                raise ValueError(f"duplicate {kind}: {dupes}")
        return self

    def docs(self, split: Split | None = None, cfg: Config | None = None) -> list[Doc]:
        cfg = cfg or load_config()
        return [
            Doc(
                doc_id=e.doc_id,
                filing_id=f.filing_id,
                company=f.company,
                ticker=f.ticker,
                form=f.form,
                fiscal_year=f.fiscal_year,
                fiscal_period=f.fiscal_period,
                period_end=f.period_end,
                split=f.split,
                title=e.title,
                sections=e.sections,
                path=excerpt_path(f.split, e.doc_id, cfg),
                page_map=e.page_map,
                sha256=e.sha256,
            )
            for f in self.filings
            if split is None or f.split == split
            for e in f.excerpts
        ]

    def doc(self, doc_id: str) -> Doc:
        for d in self.docs():
            if d.doc_id == doc_id:
                return d
        raise KeyError(f"unknown doc_id {doc_id!r}")


def _manifest_path(path: Path | None) -> Path:
    return Path(path) if path is not None else load_config().paths.resolve("manifest")


def load_manifest(path: Path | None = None) -> Manifest:
    with _manifest_path(path).open(encoding="utf-8") as f:
        return Manifest.model_validate(yaml.safe_load(f))


def save_manifest(manifest: Manifest, path: Path | None = None) -> Path:
    out = _manifest_path(path)
    body = yaml.safe_dump(
        manifest.model_dump(mode="python"),
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )
    out.write_text(MANIFEST_HEADER + "\n" + body, encoding="utf-8")
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slice_pdf(
    reader: PdfReader, ranges: list[tuple[int, int]], *, title: str, subject: str
) -> bytes:
    """Copy the given 1-indexed page ranges into a new PDF and return its bytes.

    Link annotations are dropped (they point at pages that are no longer there). The output is
    deterministic: pypdf only adds a random file ID when encrypting, and no dates are written.
    """
    n = len(reader.pages)
    if ranges[-1][1] > n:
        raise ValueError(f"page range ends at {ranges[-1][1]} but the PDF has {n} pages")
    writer = PdfWriter()
    for a, b in ranges:
        for p in range(a, b + 1):
            writer.add_page(reader.pages[p - 1])
    writer.remove_links()
    writer.add_metadata(
        {"/Title": title, "/Subject": subject, "/Producer": "memo-rag-lab prepare_corpus"}
    )
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
