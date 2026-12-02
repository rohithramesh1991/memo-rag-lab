"""Slice the downloaded filings into the corpus excerpts listed in data/corpus_manifest.yaml.

For each filing: hash the download (refusing to go on if it no longer matches the pinned hash),
check the page ranges, write each excerpt PDF, and write page counts and SHA-256 hashes back to
the manifest. Base excerpts go to data/raw_pdfs/excerpts/, the held-out filing's to
data/fresh_pdfs/excerpts/. Reruns are safe and produce byte-identical excerpts.

    uv run python scripts/prepare_corpus.py            # slice, then pin hashes in the manifest
    uv run python scripts/prepare_corpus.py --check    # verify files against the manifest only
"""

from __future__ import annotations

import sys
from contextlib import nullcontext

import typer
from pypdf import PdfReader

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import (
    excerpt_path,
    load_manifest,
    save_manifest,
    sha256_bytes,
    sha256_file,
    slice_pdf,
)
from memo_rag_lab.telemetry import Telemetry, new_run_id


def main(
    check: bool = typer.Option(False, help="Verify sources and excerpts; write nothing"),
    repin_sources: bool = typer.Option(
        False, help="Accept downloads whose hash differs from the pinned source_sha256"
    ),
) -> None:
    cfg = load_config()
    manifest = load_manifest()
    tel = None if check else Telemetry(new_run_id("corpus"))
    problems: list[str] = []
    rows: list[tuple[str, str, str, int, float, str, str]] = []

    for filing in manifest.filings:
        src = filing.source_path
        if not src.exists():
            problems.append(f"{filing.filing_id}: source file missing: {filing.source_file}")
            continue
        src_sha = sha256_file(src)
        if filing.source_sha256 and filing.source_sha256 != src_sha and not repin_sources:
            problems.append(
                f"{filing.filing_id}: {filing.source_file} differs from the pinned source_sha256. "
                "If the new download is intended, rerun with --repin-sources."
            )
            continue
        reader = PdfReader(src)
        n_src = len(reader.pages)
        too_long = [e.doc_id for e in filing.excerpts if e.ranges[-1][1] > n_src]
        if too_long:
            problems.append(f"{filing.filing_id}: {too_long} run past the last page ({n_src})")
            continue
        if not check:
            filing.source_sha256, filing.source_n_pages = src_sha, n_src

        for ex in filing.excerpts:
            out = excerpt_path(filing.split, ex.doc_id, cfg)
            subject = (
                f"{filing.company} {filing.form} {filing.fiscal_period}, "
                f"pages {ex.pages} of {filing.source_file}"
            )
            timer = (
                tel.timed(system="shared", stage="corpus", step="slice", doc_id=ex.doc_id)
                if tel
                else nullcontext({})
            )
            with timer as ev:
                data = slice_pdf(reader, ex.ranges, title=ex.doc_id, subject=subject)
                ev.update(n_pages=len(ex.page_map), bytes=len(data))
            sha = sha256_bytes(data)

            if check:
                if not out.exists():
                    status = "MISSING"
                elif ex.sha256 is None:
                    status = "UNPINNED"
                elif sha256_file(out) != ex.sha256:
                    status = "CHANGED"
                elif sha != ex.sha256:
                    status = "NONDETERMINISTIC"
                else:
                    status = "ok"
                if status != "ok":
                    problems.append(f"{ex.doc_id}: {status} ({out})")
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                status = "new" if ex.sha256 is None else ("same" if ex.sha256 == sha else "UPDATED")
                ex.n_pages, ex.sha256 = len(ex.page_map), sha
            rows.append(
                (ex.doc_id, filing.split, ex.pages, len(ex.page_map), len(data) / 1e6, sha, status)
            )

    print(f"{'doc_id':<30} {'split':<6} {'pages':>5} {'MB':>6}  {'sha256':<12}  status  ranges")
    for doc_id, split, ranges, n, mb, sha, status in rows:
        print(f"{doc_id:<30} {split:<6} {n:>5} {mb:>6.2f}  {sha[:12]}  {status:<7} {ranges}")
    for split in ("base", "fresh"):
        docs = [r for r in rows if r[1] == split]
        print(f"{split}: {len(docs)} excerpts, {sum(r[3] for r in docs)} pages")

    if problems:
        print("\nProblems:")
        for p in problems:
            print(f"  - {p}")
        if not check:
            print("Manifest not updated.")
        sys.exit(1)
    if check:
        print("\nAll sources and excerpts match the manifest.")
    else:
        path = save_manifest(manifest)
        print(f"\nManifest updated: {path}")
        print(f"telemetry: {tel.path}")


if __name__ == "__main__":
    typer.run(main)
