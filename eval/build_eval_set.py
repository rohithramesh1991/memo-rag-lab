"""Draft candidate evaluation questions with Sonnet from the parsed corpus.

Sixteen drafting jobs, each sending whole documents (page-tagged markdown) plus a task, and each
returning a structured batch of questions with gold answers and verbatim evidence:

  single-hop      one job per base excerpt (8)
  multi-hop       one job per company (both excerpts), plus two cross-company jobs
  fresh           questions on the held-out 10-Q, alone and combined with NVIDIA's 10-K

The output is a pool of candidates, deliberately larger than the 50 eval + 12 dev questions
needed, written to data/eval_drafts/candidates.json. It is not the eval set:
eval/validate_eval_set.py checks every quote against the parsed text, and the user reviews and
signs off before questions are numbered and split into eval and dev.

Each job's response is saved as data/eval_drafts/<job>.json, so a rerun only retries jobs that
have not succeeded. --dry-run assembles the exact prompts and prints call count, token and cost
estimates without contacting the API.

After review, data/eval_selection.yaml lists which candidates become eval and dev questions, and
--finalize writes data/eval_questions.json and data/dev_questions.json from it (no API calls).

    uv run python eval/build_eval_set.py --dry-run
    uv run python eval/build_eval_set.py
    uv run python eval/build_eval_set.py --finalize
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import anthropic
import typer
import yaml

from memo_rag_lab.config import load_config, load_pricing
from memo_rag_lab.corpus import Doc, load_manifest
from memo_rag_lab.llm import LLM, Usage, cost_usd
from memo_rag_lab.parsing import load_pages
from memo_rag_lab.schemas import DraftBatch, Question, QuestionDraft
from memo_rag_lab.telemetry import Telemetry, new_run_id

ROUTE = "eval_draft"

# Final set sizes (CLAUDE.md): 20 / 20 / 10 eval questions plus about 12 dev questions.
NEEDED = {"single_hop": 20 + 4, "multi_hop": 20 + 5, "fresh": 10 + 3}

# Token estimates for --dry-run. HIGH is measured: the smoke test's number-dense table text
# tokenized at 2.35 chars/token. LOW assumes 3.5 chars/token for prose (not measured).
CHARS_PER_TOKEN_HIGH = 2.35
CHARS_PER_TOKEN_LOW = 3.5
# Output per call: adaptive thinking at medium effort (assumed ~4K tokens) plus ~350 tokens of
# JSON per question (question, answer, 1-3 facts with quotes).
THINKING_TOKENS_EST = 4000
TOKENS_PER_QUESTION_EST = 350

SYSTEM = """\
You write questions for a benchmark that compares question-answering systems over excerpts of SEC \
filings (10-K and 10-Q). Every question must be answerable from the documents provided, and you \
supply the gold answer and the exact evidence for it.

Rules for every question:
1. Self-contained. Name the company and the fiscal period in the question itself, for example \
"NVIDIA's fiscal year 2026" or "Intel's fiscal 2025". Never rely on "the company", "this year" or \
"the filing". NVIDIA's fiscal years end in late January, so its fiscal 2026 covers mostly calendar \
2025; always use each company's own fiscal period as its document states it.
2. One unambiguous answer, fully determined by the documents. No opinions, predictions, or \
questions that need information from outside the documents.
3. Prefer specific details a reader would need the filing to know: figures in notes and tables, \
explanations in MD&A, specific clauses in risk factors or business descriptions. Avoid headline \
facts that are widely reported, such as total annual revenue on its own.
4. gold_answer is concise: a number with its unit and the scale the filing uses (for example \
"$4,812 million" or "75.0%"), a date, a short phrase, or a short list. For a calculated answer, \
give the result, rounded sensibly, with its unit.
5. answer_type is "number" for amounts, percentages and counts; "date" for dates and periods; \
"list" when the answer names several items; otherwise "text".
6. required_facts lists every atomic fact needed to reach the answer, one entry per fact. Each \
fact's evidence gives the doc_id, the page number from the enclosing <page number="..."> tag, and \
a quote copied exactly from that page, character for character, including numbers, punctuation \
and capitalisation. A quote is one sentence or clause of 5 to 40 words, or one complete row of a \
markdown table copied exactly as it appears, including the | separators. Do not paraphrase, \
abbreviate, join text from different places, or add ellipses.
7. The questions in one response must not overlap: each tests different facts, and together they \
cover different sections of the documents."""

TASK_SINGLE = """\
Write {n} single-hop questions about the document above. Each is answered by one fact found in \
one place, with one quote: an exact figure, a date, a name, or a specific clause. Include at least \
two questions answered from a table and at least one answered from prose. Set category to \
"single_hop" and requires_base_corpus to false."""

TASK_MULTI_WITHIN = """\
Write {n} multi-hop questions about {company} using the documents above. Each needs at least two \
facts from different sections or pages (for example, a figure in MD&A combined with a figure in a \
note, or a statement in the business description combined with a financial figure), and may need \
a simple calculation such as a sum, difference, ratio or percentage change. Give each fact its own \
evidence. Set category to "multi_hop" and requires_base_corpus to false."""

TASK_MULTI_CROSS_FIN = """\
Write {n} multi-hop questions that each combine financial facts from at least two different \
companies' documents above: which company had the larger or smaller figure, the difference \
between them, or a ratio of one to the other. Compare like with like (the same line item or a \
comparably defined metric) and name each company's own fiscal period. Spread the questions across \
different pairs of companies. Give each fact its own evidence. Set category to "multi_hop" and \
requires_base_corpus to false."""

TASK_MULTI_CROSS_BIZ = """\
Write {n} multi-hop questions that each combine facts from at least two different companies' \
documents above, about their businesses and risk disclosures rather than their financial \
statements: for example, which of two companies discloses a specific dependency, customer \
concentration, manufacturing arrangement, headcount or regulatory exposure, or how their \
disclosures on the same topic differ in a way the documents settle. Name each company's fiscal \
period. Spread the questions across different pairs of companies. Give each fact its own \
evidence. Set category to "multi_hop" and requires_base_corpus to false."""

TASK_FRESH_ONLY = """\
Write {n} questions answerable from the {form} for {company}'s {fiscal_period} (period ended \
{period_end}) alone. Mix single facts and simple calculations within that filing, and prefer \
figures specific to this quarter. Set category to "fresh" and requires_base_corpus to false."""

TASK_FRESH_COMBINED = """\
Write {n} questions that each need at least one fact from {company}'s {fresh_form} for \
{fresh_period} and at least one fact from its {base_form} for {base_period}, both above: for \
example, comparing a quarterly figure with the prior fiscal year's annual figure, or a balance at \
the quarter's end with the balance at the fiscal year's end. Name both periods explicitly. Give \
each fact its own evidence. Set category to "fresh" and requires_base_corpus to true."""


@dataclass(frozen=True)
class Job:
    name: str
    category: str
    docs: tuple[Doc, ...]
    n: int
    task: str


def build_jobs() -> list[Job]:
    m = load_manifest()
    base = m.docs("base")
    (fresh,) = m.docs("fresh")
    by_filing: dict[str, list[Doc]] = {}
    for d in base:
        by_filing.setdefault(d.filing_id, []).append(d)
    business = [d for d in base if d.doc_id.endswith("-business")]
    financials = [d for d in base if d.doc_id.endswith("-financials")]
    assert len(business) == len(financials) == len(by_filing), "expected one of each per filing"

    jobs = [Job(f"single-{d.doc_id}", "single_hop", (d,), 5, TASK_SINGLE) for d in base]
    jobs += [
        Job(f"multi-within-{fid}", "multi_hop", tuple(docs), 6, TASK_MULTI_WITHIN)
        for fid, docs in by_filing.items()
    ]
    jobs.append(
        Job("multi-cross-financials", "multi_hop", tuple(financials), 10, TASK_MULTI_CROSS_FIN)
    )
    jobs.append(Job("multi-cross-business", "multi_hop", tuple(business), 6, TASK_MULTI_CROSS_BIZ))
    jobs.append(Job("fresh-only", "fresh", (fresh,), 12, TASK_FRESH_ONLY))
    (same_co,) = [d for d in financials if d.company == fresh.company]
    jobs.append(Job("fresh-combined", "fresh", (same_co, fresh), 8, TASK_FRESH_COMBINED))
    return jobs


def render_doc(doc: Doc) -> str:
    head = (
        f'<document doc_id="{doc.doc_id}" company="{doc.company}" form="{doc.form}" '
        f'fiscal_period="{doc.fiscal_period}" period_end="{doc.period_end}" title="{doc.title}">'
    )
    body = "\n".join(
        f'<page number="{p.source_page}">\n{p.markdown}\n</page>' for p in load_pages(doc)
    )
    return f"{head}\n{body}\n</document>"


def build_messages(job: Job) -> list[dict]:
    first, last = job.docs[0], job.docs[-1]
    task = job.task.format(
        n=job.n,
        company=first.company,
        form=last.form,
        fiscal_period=last.fiscal_period,
        period_end=last.period_end,
        fresh_form=last.form,
        fresh_period=last.fiscal_period,
        base_form=first.form,
        base_period=first.fiscal_period,
    )
    blocks = [{"type": "text", "text": render_doc(d)} for d in job.docs]
    blocks.append({"type": "text", "text": task})
    return [{"role": "user", "content": blocks}]


def _prompt_chars(job: Job) -> int:
    msgs = build_messages(job)
    return len(SYSTEM) + sum(len(b["text"]) for b in msgs[0]["content"])


def dry_run(jobs: list[Job]) -> None:
    cfg, pricing = load_config(), load_pricing()
    route = cfg.route(ROUTE)
    max_tokens = route.max_tokens or cfg.llm.default_max_tokens
    schema_chars = len(json.dumps(anthropic.transform_schema(DraftBatch)))
    overhead = 400 + schema_chars / CHARS_PER_TOKEN_HIGH  # structured-output schema + framing

    print(
        f"Plan: {len(jobs)} calls to {route.model} (route {ROUTE}, effort {route.effort}, "
        f"max_tokens {max_tokens:,}), no prompt caching\n"
    )
    print(
        f"{'job':<38} {'category':<10} {'docs':>4} {'pages':>5} {'qs':>3} "
        f"{'input tokens (low-high)':>24} {'output (exp)':>12}"
    )
    tot_lo = tot_hi = tot_out = 0
    per_cat: dict[str, int] = {}
    for job in jobs:
        chars = _prompt_chars(job)
        lo = round(chars / CHARS_PER_TOKEN_LOW + overhead)
        hi = round(chars / CHARS_PER_TOKEN_HIGH + overhead)
        out = THINKING_TOKENS_EST + TOKENS_PER_QUESTION_EST * job.n
        pages = sum(len(d.page_map) for d in job.docs)
        tot_lo, tot_hi, tot_out = tot_lo + lo, tot_hi + hi, tot_out + out
        per_cat[job.category] = per_cat.get(job.category, 0) + job.n
        print(
            f"{job.name:<38} {job.category:<10} {len(job.docs):>4} {pages:>5} {job.n:>3} "
            f"{lo:>11,} - {hi:>10,} {out:>12,}"
        )

    worst_out = max_tokens * len(jobs)

    def usd(inp: int, out: int) -> float:
        return cost_usd(route.model, Usage(input_tokens=inp, output_tokens=out), pricing) or 0.0

    print("\nCandidates requested vs needed (eval + dev):")
    for cat, need in NEEDED.items():
        print(f"  {cat:<10} {per_cat.get(cat, 0):>3} requested, {need} needed")
    print("\nEstimated tokens and cost (pricing.yaml):")
    print(
        f"  input            {tot_lo:>9,} - {tot_hi:>9,} tokens   "
        f"${usd(tot_lo, 0):.2f} - ${usd(tot_hi, 0):.2f}"
    )
    print(f"  output expected  {tot_out:>9,} tokens               ${usd(0, tot_out):.2f}")
    print(f"  output ceiling   {worst_out:>9,} tokens               ${usd(0, worst_out):.2f}")
    print(
        f"  total expected   ${usd(tot_lo, tot_out):.2f} - ${usd(tot_hi, tot_out):.2f}; "
        f"ceiling ${usd(tot_hi, worst_out):.2f} (every call at max_tokens, high input estimate)"
    )
    print(
        "\nAssumptions: input 2.35 chars/token (measured on table text) to 3.5 (prose, assumed);"
        f" output ~{THINKING_TOKENS_EST:,} thinking tokens per call plus"
        f" ~{TOKENS_PER_QUESTION_EST} per question. A call served by the claude-sonnet-5"
        " fallback costs the same. No API calls were made."
    )


def run(jobs: list[Job], workers: int) -> None:
    cfg = load_config()
    out_dir = cfg.paths.resolve("eval_drafts")
    out_dir.mkdir(parents=True, exist_ok=True)
    tel = Telemetry(new_run_id("evalset"))
    llm = LLM(cfg, telemetry=tel)

    def done(job: Job) -> bool:
        path = out_dir / f"{job.name}.json"
        return path.exists() and json.loads(path.read_text(encoding="utf-8"))["ok"]

    todo = [j for j in jobs if not done(j)]
    print(f"{len(jobs) - len(todo)} jobs already done, {len(todo)} to run")

    def work(job: Job) -> tuple[str, bool, str]:
        r = llm.call(
            ROUTE,
            build_messages(job),
            system=SYSTEM,
            output_format=DraftBatch,
            stage="eval_set",
            step=job.name,
        )
        record = {
            "job": job.name,
            "category": job.category,
            "doc_ids": [d.doc_id for d in job.docs],
            "ok": bool(r.ok and r.parsed is not None),
            "stop_reason": r.stop_reason,
            "served_model": r.served_model,
            "fallback_used": r.fallback_used,
            "refusal_category": r.refusal_category,
            "parse_error": r.parse_error,
            "input_tokens": r.usage.input_tokens,
            "output_tokens": r.usage.output_tokens,
            "cost_usd": r.cost_usd,
            "wall_s": round(r.wall_s, 1),
            "questions": r.parsed.model_dump()["questions"] if r.parsed is not None else None,
        }
        (out_dir / f"{job.name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        n = len(record["questions"] or [])
        return job.name, record["ok"], f"{r.stop_reason}, {n} questions, ${r.cost_usd or 0:.3f}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, ok, detail in pool.map(work, todo):
            print(f"  [{'ok' if ok else 'FAILED'}] {name}: {detail}", flush=True)

    candidates, failed = [], []
    for job in jobs:
        path = out_dir / f"{job.name}.json"
        rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"ok": False}
        if not rec["ok"]:
            failed.append(job.name)
            continue
        for i, q in enumerate(rec["questions"], start=1):
            q["category"] = job.category  # the job decides the category, not the model
            if job.category != "fresh":
                q["requires_base_corpus"] = False
            candidates.append({"draft_id": f"{job.name}-{i:02d}", "job": job.name, **q})
    (out_dir / "candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    counts = {c: sum(1 for q in candidates if q["category"] == c) for c in NEEDED}
    print(f"\n{len(candidates)} candidates -> {out_dir / 'candidates.json'}  {counts}")
    print(f"spend this run ${llm.total_cost_usd:.3f}; telemetry {tel.path}")
    if failed:
        print(f"Failed jobs (rerun to retry): {failed}")
        sys.exit(1)


ID_PREFIX = {"single_hop": "sh", "multi_hop": "mh", "fresh": "fr"}
EVAL_SIZES = {"single_hop": 20, "multi_hop": 20, "fresh": 10}


def finalize() -> None:
    """Build eval_questions.json and dev_questions.json from data/eval_selection.yaml."""
    cfg = load_config()
    selection = yaml.safe_load(cfg.paths.resolve("eval_selection").read_text(encoding="utf-8"))
    cands_path = cfg.paths.resolve("eval_drafts") / "candidates.json"
    cands = {c["draft_id"]: c for c in json.loads(cands_path.read_text(encoding="utf-8"))}
    dropped = selection.get("dropped") or {}
    used: set[str] = set()
    problems: list[str] = []
    outputs: dict[str, list[dict]] = {}

    for split, id_prefix, width in (("eval", "", 3), ("dev", "dev-", 2)):
        questions = []
        for cat in ID_PREFIX:
            ids = selection[split].get(cat) or []
            if split == "eval" and len(ids) != EVAL_SIZES[cat]:
                problems.append(f"eval {cat} has {len(ids)} questions, expected {EVAL_SIZES[cat]}")
            for i, draft_id in enumerate(ids, start=1):
                c = cands.get(draft_id)
                if c is None:
                    problems.append(f"unknown draft id {draft_id}")
                    continue
                if draft_id in used:
                    problems.append(f"{draft_id} is selected twice")
                if draft_id in dropped:
                    problems.append(f"{draft_id} is selected but also listed as dropped")
                if c["category"] != cat:
                    problems.append(f"{draft_id} is {c['category']} but listed under {cat}")
                used.add(draft_id)
                q = Question(
                    id=f"{id_prefix}{ID_PREFIX[cat]}-{i:0{width}d}",
                    draft_id=draft_id,
                    **{k: c[k] for k in QuestionDraft.model_fields},
                )
                questions.append(q.model_dump())
        outputs[split] = questions

    if problems:
        print("Selection problems; nothing written:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    for split, key in (("eval", "eval_questions"), ("dev", "dev_questions")):
        path = cfg.paths.resolve(key)
        path.write_text(json.dumps(outputs[split], indent=2, ensure_ascii=False) + "\n", "utf-8")
        counts = {c: sum(1 for q in outputs[split] if q["category"] == c) for c in ID_PREFIX}
        print(f"{split}: {len(outputs[split])} questions {counts} -> {path}")
    spares = len(cands) - len(used) - len(dropped)
    print(f"{len(dropped)} dropped, {spares} valid spares not selected")
    print("Next: uv run python eval/validate_eval_set.py --strict "
          "data/eval_questions.json data/dev_questions.json")  # fmt: skip


def main(
    dry_run_: bool = typer.Option(False, "--dry-run", help="Print the plan and cost; no API calls"),
    finalize_: bool = typer.Option(
        False, "--finalize", help="Write eval/dev question files from data/eval_selection.yaml"
    ),
    workers: int = typer.Option(4, help="Parallel API calls"),
) -> None:
    if finalize_:
        finalize()
        return
    jobs = build_jobs()
    if dry_run_:
        dry_run(jobs)
    else:
        run(jobs, workers)


if __name__ == "__main__":
    typer.run(main)
