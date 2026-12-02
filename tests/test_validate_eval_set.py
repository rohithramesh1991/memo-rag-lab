"""The quote validator must catch planted errors (needs the parsed corpus; skipped without it)."""

import importlib.util
import sys

import pytest

from memo_rag_lab.config import REPO_ROOT
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.parsing import cache_state, load_pages


def _module():
    path = REPO_ROOT / "eval" / "validate_eval_set.py"
    spec = importlib.util.spec_from_file_location("validate_eval_set", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def setup():
    docs = load_manifest().docs()
    if any(cache_state(d) != "current" for d in docs):
        pytest.skip("corpus not parsed")
    mod = _module()
    return mod, mod.Corpus(), docs


def _real_sentence(doc):
    """A prose line from the middle of a page, plus its page number."""
    for p in load_pages(doc)[3:]:
        for line in p.markdown.splitlines():
            if not line.startswith(("|", "#", "-")) and 15 <= len(line.split()) <= 60:
                return " ".join(line.split()[:20]), p.source_page
    raise AssertionError("no prose line found")


def _q(category, doc, quote, page, question=None, base_needed=False):
    return {
        "category": category,
        "question": question or f"What did {doc.company} report for fiscal {doc.fiscal_year}?",
        "gold_answer": "x",
        "answer_type": "text",
        "required_facts": [
            {"fact": "f", "evidence": {"doc_id": doc.doc_id, "page": page, "quote": quote}}
        ],
        "requires_base_corpus": base_needed,
    }


def test_real_quote_passes_and_wrong_page_is_corrected(setup):
    mod, corpus, docs = setup
    doc = next(d for d in docs if d.split == "base")
    quote, page = _real_sentence(doc)
    assert mod.check_question(_q("single_hop", doc, quote, page), corpus)["status"] == "pass"
    far = _q("single_hop", doc, quote, page + 10)
    r = mod.check_question(far, corpus)
    assert r["fixes"] and r["evidence"][0]["page"] == page


def test_fabricated_or_altered_quotes_fail(setup):
    mod, corpus, docs = setup
    doc = next(d for d in docs if d.split == "base")
    quote, page = _real_sentence(doc)
    altered = quote.replace(quote.split()[5], "zzzz", 1)
    for bad in (altered, "This sentence appears nowhere in any of the filings at all."):
        r = mod.check_question(_q("single_hop", doc, bad, page), corpus)
        assert r["status"] == "fail" and "missing" in r["fails"][0]


def test_split_rules(setup):
    mod, corpus, docs = setup
    fresh = next(d for d in docs if d.split == "fresh")
    quote, page = _real_sentence(fresh)
    r = mod.check_question(_q("single_hop", fresh, quote, page), corpus)
    assert any("held-out" in f for f in r["fails"])
    r = mod.check_question(_q("fresh", fresh, quote, page, base_needed=True), corpus)
    assert any("no base document" in f for f in r["fails"])
    assert mod.check_question(_q("fresh", fresh, quote, page), corpus)["status"] == "pass"


def test_question_must_name_company_and_period(setup):
    mod, corpus, docs = setup
    doc = next(d for d in docs if d.split == "base")
    quote, page = _real_sentence(doc)
    vague = _q("single_hop", doc, quote, page, question="What did the company report?")
    warns = mod.check_question(vague, corpus)["warns"]
    assert any("does not name" in w for w in warns)
    assert any("fiscal period" in w for w in warns)
