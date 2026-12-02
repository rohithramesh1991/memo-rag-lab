"""Check drafted or final eval questions against the parsed corpus.

Every evidence quote must appear in the parsed text of the document it cites. Matching is tiered:
``exact`` (identical after collapsing whitespace), ``normalized`` (identical after also folding
curly quotes, dashes, case and markdown symbols), else the quote is ``missing``, or ``wrong_doc``
when it only appears in another document. The cited page must be within one page of where the
quote is found (Docling attributes a paragraph that crosses a page break to one page). A quote
found on a single other page gets its page corrected, and the correction is recorded.

Question-level checks: base questions cite only base documents and fresh questions cite the 10-Q
(and a base document exactly when requires_base_corpus is true); the question names the company
of every cited document and a fiscal period; single-hop questions use one fact and multi-hop
questions at least two; a single-hop number answer appears in its quote; no near-duplicates.

Writes <first input stem>.validation.json and <first input stem>.review.md into data/eval_drafts/
(git-ignored), so data/ holds only committed files.

    uv run python eval/validate_eval_set.py           # data/eval_drafts/candidates.json
    uv run python eval/validate_eval_set.py --strict \\
        data/eval_questions.json data/dev_questions.json
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Annotated

import typer

from memo_rag_lab.config import load_config
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.parsing import load_pages

PAGE_TOLERANCE = 1
MAX_QUOTE_WORDS = 60  # the drafting prompt asks for 5-40; table rows can run longer
DUPLICATE_JACCARD = 0.7

_WS = re.compile(r"\s+")
_FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                       "—": "-", "−": "-", " ": " "})  # fmt: skip
_MD = re.compile(r"[*#_`|]")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PERIOD = re.compile(r"\bfiscal\b|\bFY\s?\d{2,4}\b|\bquarter\b|\b20\d\d\b", re.IGNORECASE)


def ws(s: str) -> str:
    return _WS.sub(" ", s).strip()


def loose(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_FOLD).lower()
    return _WS.sub("", _MD.sub("", s))


def numbers(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(s)}


class Corpus:
    def __init__(self) -> None:
        self.docs = {d.doc_id: d for d in load_manifest().docs()}
        self.pages: dict[str, dict[int, tuple[str, str]]] = {}
        for doc_id, d in self.docs.items():
            self.pages[doc_id] = {
                p.source_page: (ws(p.markdown), loose(p.markdown)) for p in load_pages(d)
            }
        self.aliases = {}
        for d in self.docs.values():
            names = {
                d.ticker,
                d.company.split(",")[0].replace(" Inc.", "").replace(" Corporation", ""),
            }
            names.add(d.company.split()[0])
            self.aliases[d.company] = {n for n in names if len(n) >= 3}

    def find(self, doc_id: str, quote: str) -> tuple[str, list[int]]:
        q_ws, q_loose = ws(quote), loose(quote)
        pages = self.pages.get(doc_id, {})
        hits = [p for p, (t, _) in pages.items() if q_ws and q_ws in t]
        if hits:
            return "exact", hits
        hits = [p for p, (_, t) in pages.items() if q_loose and q_loose in t]
        if hits:
            return "normalized", hits
        for other, opages in self.pages.items():
            if other != doc_id and any(q_loose and q_loose in t for _, t in opages.values()):
                return "wrong_doc", []
        return "missing", []


def check_question(q: dict, corpus: Corpus) -> dict:
    fails: list[str] = []
    warns: list[str] = []
    fixes: list[str] = []
    evidence = []
    for i, rf in enumerate(q.get("required_facts", []), start=1):
        ev = rf["evidence"]
        doc = corpus.docs.get(ev["doc_id"])
        if doc is None:
            fails.append(f"fact {i}: unknown doc_id {ev['doc_id']}")
            evidence.append({"fact": i, "match": "unknown_doc"})
            continue
        match, hits = corpus.find(ev["doc_id"], ev["quote"])
        rec = {"fact": i, "doc_id": ev["doc_id"], "page": ev["page"], "match": match, "found": hits}
        if match in ("missing", "wrong_doc"):
            fails.append(f"fact {i}: quote {match.replace('_', ' ')} in {ev['doc_id']}")
        else:
            if match == "normalized":
                warns.append(f"fact {i}: quote matches only after normalising")
            if not any(abs(p - ev["page"]) <= PAGE_TOLERANCE for p in hits):
                if len(hits) == 1:
                    fixes.append(f"fact {i}: page {ev['page']} -> {hits[0]}")
                    rec["page"] = hits[0]
                else:
                    fails.append(f"fact {i}: quote not on page {ev['page']} (found on {hits})")
        n_words = len(ev["quote"].split())
        if n_words < 4 or n_words > MAX_QUOTE_WORDS:
            warns.append(f"fact {i}: quote has {n_words} words")
        evidence.append(rec)

    docs = [corpus.docs[e["doc_id"]] for e in evidence if e.get("doc_id") in corpus.docs]
    splits = {d.split for d in docs}
    cat = q["category"]
    if cat == "fresh":
        if "fresh" not in splits:
            fails.append("fresh question cites no fresh document")
        if q.get("requires_base_corpus") and "base" not in splits:
            fails.append("requires_base_corpus but cites no base document")
        if not q.get("requires_base_corpus") and "base" in splits:
            warns.append("cites a base document but requires_base_corpus is false")
    elif "fresh" in splits:
        fails.append("base question cites the held-out fresh document")

    n_facts = len(q.get("required_facts", []))
    if n_facts == 0:
        fails.append("no required facts")
    elif cat == "single_hop" and n_facts > 1:
        warns.append(f"single-hop question uses {n_facts} facts")
    elif cat == "multi_hop" and n_facts < 2:
        fails.append("multi-hop question uses only one fact")

    text = q["question"]
    for company in {d.company for d in docs}:
        if not any(a.lower() in text.lower() for a in corpus.aliases[company]):
            warns.append(f"question does not name {company}")
    if not _PERIOD.search(text):
        warns.append("question names no fiscal period")
    if not q.get("gold_answer", "").strip():
        fails.append("empty gold answer")
    if cat == "single_hop" and q.get("answer_type") == "number":
        quoted = set().union(*(numbers(rf["evidence"]["quote"]) for rf in q["required_facts"]))
        if numbers(q["gold_answer"]) and not numbers(q["gold_answer"]) & quoted:
            warns.append("single-hop number answer does not appear in its quote")

    status = "fail" if fails else ("warn" if warns else "pass")
    return {"status": status, "fails": fails, "warns": warns, "fixes": fixes, "evidence": evidence}


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def flag_duplicates(questions: list[dict], results: dict[str, dict]) -> None:
    seen: list[tuple[str, set[str]]] = []
    for q in questions:
        toks = _tokens(q["question"])
        for other_id, other in seen:
            jac = len(toks & other) / max(len(toks | other), 1)
            if jac >= DUPLICATE_JACCARD:
                r = results[q["_id"]]
                r["warns"].append(f"near-duplicate of {other_id} (Jaccard {jac:.2f})")
                if r["status"] == "pass":
                    r["status"] = "warn"
        seen.append((q["_id"], toks))


def render_review(questions: list[dict], results: dict[str, dict]) -> str:
    out = ["# Eval question review", ""]
    counts = {
        s: sum(1 for r in results.values() if r["status"] == s) for s in ("pass", "warn", "fail")
    }
    out.append(f"{len(questions)} questions: {counts['pass']} pass, {counts['warn']} warn, "
               f"{counts['fail']} fail.")  # fmt: skip
    for cat in ("single_hop", "multi_hop", "fresh"):
        qs = [q for q in questions if q["category"] == cat]
        out += ["", f"## {cat} ({len(qs)})"]
        for q in qs:
            r = results[q["_id"]]
            out += [
                "",
                f"### {q['_id']} [{r['status'].upper()}]",
                "",
                f"**Q:** {q['question']}",
                "",
            ]
            out.append(f"**A:** {q['gold_answer']}  _({q['answer_type']})_")
            out.append("")
            for rf, ev in zip(q["required_facts"], r["evidence"], strict=False):
                e = rf["evidence"]
                page = ev.get("page", e["page"])
                out.append(f"- {rf['fact']}  \n  `{e['doc_id']}` p.{page} ({ev['match']}): "
                           f"\"{e['quote']}\"")  # fmt: skip
            for label, items in (("FAIL", r["fails"]), ("warn", r["warns"]), ("fixed", r["fixes"])):
                for item in items:
                    out.append(f"- _{label}: {item}_")
    return "\n".join(out) + "\n"


def main(
    files: Annotated[list[Path] | None, typer.Argument(help="Question files (JSON lists)")] = None,
    strict: bool = typer.Option(False, help="Exit 1 if any question fails"),
) -> None:
    cfg = load_config()
    files = files or [cfg.paths.resolve("eval_drafts") / "candidates.json"]
    questions = []
    for f in files:
        for q in json.loads(Path(f).read_text(encoding="utf-8")):
            q["_id"] = q.get("id") or q.get("draft_id")
            questions.append(q)
    ids = [q["_id"] for q in questions]
    if len(set(ids)) != len(ids):
        print("Duplicate question ids across the input files.")
        sys.exit(1)

    corpus = Corpus()
    results = {q["_id"]: check_question(q, corpus) for q in questions}
    flag_duplicates(questions, results)

    out_dir = cfg.paths.resolve("eval_drafts")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(files[0]).stem
    report_path = out_dir / f"{stem}.validation.json"
    review_path = out_dir / f"{stem}.review.md"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    review_path.write_text(render_review(questions, results), encoding="utf-8")

    print(f"{'category':<11} {'total':>5} {'pass':>5} {'warn':>5} {'fail':>5}")
    for cat in ("single_hop", "multi_hop", "fresh"):
        rs = [results[q["_id"]] for q in questions if q["category"] == cat]
        c = {s: sum(1 for r in rs if r["status"] == s) for s in ("pass", "warn", "fail")}
        print(f"{cat:<11} {len(rs):>5} {c['pass']:>5} {c['warn']:>5} {c['fail']:>5}")
    matches: dict[str, int] = {}
    for r in results.values():
        for e in r["evidence"]:
            matches[e["match"]] = matches.get(e["match"], 0) + 1
    n_fixes = sum(len(r["fixes"]) for r in results.values())
    print(f"evidence quotes: {matches}; pages corrected: {n_fixes}")
    print(f"report: {report_path}\nreview: {review_path}")
    if strict and any(r["status"] == "fail" for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    typer.run(main)
