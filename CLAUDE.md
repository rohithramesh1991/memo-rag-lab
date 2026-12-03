# memo-rag-lab

A portfolio benchmark that compares a production-grade Hybrid RAG pipeline (System A) with MeMo, "Memory as a Model" (System B, arXiv:2605.15156), on real SEC 10-K PDFs. The question it answers for a practising engineer: **is RAG obsolete, or where does each architecture win?** The deliverables are measured numbers (accuracy, hallucination, cost, latency, update agility), clean charts, and an honest README.

This file is the handoff brief. The repo starts empty; build it phase by phase (see Roadmap), and keep the status checklist at the bottom current.

## Hard constraints

- **Machine:** Alienware x17 R2, NVIDIA RTX 3080 Ti Laptop GPU, 16 GB VRAM, Windows 11. Run natively in PowerShell, not WSL2.
- **VRAM ceiling: 14 GB peak**, so Windows stays stable. Enforce it in code (see GPU discipline), don't just hope.
- **Python 3.12 managed by uv.** Every command goes through `uv run`. The system `python` is 3.11.5 and is not used.
- **No Unsloth.** Training uses Hugging Face TRL + PEFT + bitsandbytes, which have official Windows wheels. Unsloth on native Windows needs a third-party Triton build and caps torch and transformers at older versions.
- **Never commit** secrets, `.env`, PDFs, parsed text, indexes, adapters, or `train.jsonl`. Commit code, configs, the corpus manifest, the eval questions, and `results/` summaries and charts.
- **Runs that cost money or hours need a go-ahead.** Bulk API stages, training, and full eval runs take a `--dry-run` flag that prints the planned call count, estimated tokens and cost (from `configs/pricing.yaml`) or estimated duration. Show that to the user and wait before launching the real run.
- Commit or push only when asked. The repo is not yet a git repository; `git init` is part of Phase 1.

## Confirmed decisions

| Topic | Decision | Why |
|---|---|---|
| Reasoning / judge model | `claude-sonnet-5-5` | RAG answerer, MeMo Executive, judge, cross-document QA synthesis |
| High-volume model | `claude-haiku-5-5` | Chunk contexts and bulk QA generation; about a tenth the cost of Haiku 4.5 |
| Memory model | `Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA | Same model family as the paper; fits the VRAM ceiling |
| Embeddings | `BAAI/bge-m3`, local, dense only | Free, long inputs, keeps embedding cost at zero |
| Reranker | `BAAI/bge-reranker-large`, local | As specified; run through sentence-transformers `CrossEncoder` in fp16 |
| Vector store | LanceDB | Embedded (no Docker), built-in BM25 full-text index and RRF hybrid search |
| PDF parsing | Docling | MIT licence and a dedicated table-structure model; PyMuPDF is AGPL |
| Judge framework | DeepEval | Native Anthropic judge class, built-in faithfulness and hallucination, G-Eval for custom metrics |
| Corpus | SEC 10-K excerpts | Table-heavy, numeric, public, natural cross-company multi-hop questions |

Model IDs, paths and hyperparameters live in `configs/default.yaml`. Never hard-code a model ID in a script.

## Repository map

```
memo-rag-lab/
├── CLAUDE.md  README.md  pyproject.toml  uv.lock  requirements.txt (exported from uv)
├── .python-version (3.12)  .env.example  .gitignore
├── configs/
│   ├── default.yaml        # model IDs, paths, chunking, k values, LoRA hparams, turn budgets, effort per route
│   └── pricing.yaml        # $/MTok per model, GPU wattage, electricity rate, cloud GPU $/hr
├── data/
│   ├── corpus_manifest.yaml  # doc id, company, fiscal year, source URL, page range, SHA-256
│   ├── raw_pdfs/             # full 10-K downloads; excerpts/ = the sliced base corpus (git-ignored)
│   ├── fresh_pdfs/           # full 10-Q download; excerpts/ = the held-out addendum (git-ignored)
│   ├── parsed/               # Docling output per doc: parsed/base/<doc_id>/, parsed/fresh/<doc_id>/ (git-ignored)
│   ├── eval_drafts/          # Sonnet question drafts per job + candidates.json (git-ignored)
│   ├── eval_questions.json   # the 50 reported questions
│   ├── dev_questions.json    # ~12 tuning questions, never reported
│   └── memo/                 # train.jsonl, probe set, generation stats (git-ignored)
├── src/memo_rag_lab/         # shared library, installed editable
│   ├── config.py  schemas.py  parsing.py
│   ├── corpus.py             # manifest models, page maps, base/fresh split, PDF slicing
│   ├── chunking.py           # structure-aware chunks (shared by RAG and MeMo)
│   ├── textmatch.py          # quote normalisation for validators and hit rates
│   ├── rag/                  # contextualize.py  index.py  retrieve.py  answer.py (System A library)
│   ├── evaluation/           # systems.py  baselines.py  runner.py  judge.py  numeric.py  stats.py
│   ├── report/               # data.py (every reported number)  charts.py  summary.py  dashboard.py + dashboard_template.html
│   ├── llm.py                # the only place that calls the Anthropic SDK
│   ├── telemetry.py          # timed stages, peak VRAM, JSONL events
│   └── gpu.py                # VRAM cap and guard
├── pipelines/
│   ├── rag/   ingest.py (chunk → contextualize → index)  retrieve.py  answer.py  update.py
│   └── memo/  1_generate_qa.py  2_train_lora.py  3_serve_eval.py  update.py
│                (synthesis prompts, units and estimates, the memory model and the Executive
│                 protocol live in src/memo_rag_lab/memo/: memory.py  executive.py  executive_prompts.py;
│                 training.py holds the QLoRA pieces shared with update.py; memo/update.py its data)
├── eval/      build_eval_set.py  validate_eval_set.py  run_eval.py  judge.py  baselines.py  spotcheck.py  report.py
├── scripts/   smoke_gpu.py  smoke_api.py  prepare_corpus.py  parse_corpus.py
├── tests/
├── models/    # LoRA adapters (git-ignored)
├── index/     # LanceDB tables (git-ignored)
└── results/   runs/<run_id>/  summary.md  charts/  dashboard.html  report_data.json  training_summaries.json  judge_spotcheck/
```

`pipelines/`, `eval/` and `scripts/` hold entry-point scripts run by path, not importable packages (the numbered MeMo files cannot be imported anyway). Anything two scripts share moves into `src/memo_rag_lab/`.

## Commands

These are the target interface. Create each as its phase lands and keep this section in sync.

```powershell
# one-time
uv self update
uv python install 3.12
uv sync

# smoke tests (Phase 1 gate)
uv run python scripts/smoke_gpu.py
uv run python scripts/smoke_api.py

# corpus and eval set
uv run python scripts/prepare_corpus.py           # slice excerpts, pin SHA-256s in the manifest
uv run python scripts/prepare_corpus.py --check   # verify downloads and excerpts, write nothing
uv run python scripts/parse_corpus.py             # Docling on CUDA, cached; --reexport re-renders markdown only
uv run python eval/build_eval_set.py --dry-run    # plan, token and cost estimate, no API calls
uv run python eval/build_eval_set.py              # draft ~100 candidates (about $2.50)
uv run python eval/validate_eval_set.py           # check candidates; review file in data/eval_drafts/
uv run python eval/build_eval_set.py --finalize   # data/eval_selection.yaml -> eval/dev question files
uv run python eval/validate_eval_set.py --strict data/eval_questions.json data/dev_questions.json

# System A
uv run python pipelines/rag/ingest.py --dry-run     # chunk (local) + contextualization cost estimate
uv run python pipelines/rag/ingest.py               # chunk → Haiku contexts → LanceDB index
uv run python pipelines/rag/ingest.py --raw-only    # no-context ablation table, no API calls
uv run python pipelines/rag/retrieve.py --questions data/dev_questions.json [--raw]   # hit rates @25/@5
uv run python pipelines/rag/answer.py --dry-run --questions data/dev_questions.json --questions data/eval_questions.json
uv run python pipelines/rag/answer.py --questions data/dev_questions.json --show   # --show on dev only
uv run python pipelines/rag/update.py --doc-id nvda-10q-fy2027q2                   # the update experiment
uv run python pipelines/rag/update.py --pdf X.pdf --doc-id scratch-x <metadata> --table T --copy-from chunks   # test on a scratch table

# System B
uv run python pipelines/memo/1_generate_qa.py --pilot --dry-run   # steps 1-4 on one document + full projection
uv run python pipelines/memo/1_generate_qa.py --pilot             # run the pilot
uv run python pipelines/memo/1_generate_qa.py --dry-run
uv run python pipelines/memo/2_train_lora.py --benchmark   # time a few steps at micro-batch 4 and 8, estimate the run
uv run python pipelines/memo/2_train_lora.py               # full run -> models/memo-lora-v1/ (resumes from checkpoints)
uv run python pipelines/memo/2_train_lora.py --probe       # sanity gate: adapter vs base on the probe set (local, ~25 min)
uv run python pipelines/memo/2_train_lora.py --continue-from memo-lora-v1 --epochs 6 --run-id memo-lora-v2 --dry-run
uv run python pipelines/memo/2_train_lora.py --probe --run-id memo-lora-v2 --adapter epoch-4 --skip-base
uv run python pipelines/memo/3_serve_eval.py --dry-run --questions data/dev_questions.json --questions data/eval_questions.json
uv run python pipelines/memo/3_serve_eval.py --check-memory 60    # merged vs unmerged, official vs plain prompt (local, no API)
uv run python pipelines/memo/3_serve_eval.py --questions data/dev_questions.json --show
uv run python pipelines/memo/update.py --dry-run   # chunk the addendum locally; API cost and training hours
uv run python pipelines/memo/update.py             # the update experiment -> models/memo-lora-v2-update/
uv run python pipelines/memo/2_train_lora.py --probe --run-id memo-lora-v2-update --skip-base --probe-file data/memo/update/nvda-10q-fy2027q2/probe.jsonl

# evaluation and report (the update experiment: pre run, both updates, post run, judge each run)
uv run python eval/run_eval.py --dry-run                                  # pre-update: rag, memo, closed_book x 50
uv run python eval/run_eval.py --systems rag memo closed_book             # -> results/runs/eval-pre-<time>/
uv run python pipelines/rag/update.py --doc-id nvda-10q-fy2027q2 --table chunks_updated --copy-from chunks
uv run python eval/run_eval.py --phase post --systems rag memo            # updated index copy + adapter
uv run python eval/run_eval.py --run-id <run_id>                          # resume an interrupted run
uv run python eval/judge.py --run <run_id> --dry-run
uv run python eval/judge.py --run <run_id>                                # judgments.jsonl + scores.json
uv run python eval/baselines.py --dry-run                                 # closed-book alone (= --systems closed_book)
uv run python eval/spotcheck.py                                          # blind 10-answer sheet -> results/judge_spotcheck/
uv run python eval/spotcheck.py --score                                  # after hand grading: agreement with the judge
uv run python eval/report.py                                             # summary.md, charts, report_data.json, dashboard.html (no API); --pre/--post override
uv run python eval/report.py --dashboard-only                            # rebuild dashboard.html from the existing report_data.json

# quality
uv run pytest
uv run ruff check .
```

## Environment and dependencies

- **PyTorch must come from the CUDA index.** PyPI's Windows wheels are CPU-only, and packages such as sentence-transformers or docling will silently pull one in unless torch is pinned to an explicit index:

  ```toml
  [[tool.uv.index]]
  name = "pytorch-cu132"
  url = "https://download.pytorch.org/whl/cu132"
  explicit = true

  [tool.uv.sources]
  torch = { index = "pytorch-cu132" }
  ```

  Start with `torch 2.15.0` on `cu132` (the installed driver is 610.60). If `smoke_gpu.py` fails, fall back to `torch 2.14.1` on the `cu130` index.
- **Version floors** as reported on 2026-12-02; let `uv lock` resolve and treat `uv.lock` as the source of truth: transformers 5.25, peft 0.22, trl 1.19, accelerate 1.16, datasets 5.2, bitsandbytes 0.50.2, docling 2.155, lancedb 0.42, sentence-transformers 6.3, deepeval 4.3, plus anthropic (current major), pydantic, pandas, scipy, matplotlib, seaborn, typer, pyyaml, python-dotenv, tqdm, pytest, ruff.
- **Resolved 2026-12-02:** torch 2.15.0+cu132, torchvision 0.29.2+cu132, transformers 5.25.0, anthropic 2.16.0 (sends API version `2026-10-21`), deepeval 4.3.7.
- **`click` override:** every deepeval >= 4.3 caps `click<8.4`, while huggingface-hub >= 2.4 (needed by transformers 5.25) needs `click>=8.4.2`. `pyproject.toml` overrides `click` to `>=8.4.2,<9`. deepeval is used only as a library; its metrics import fine. Recheck if the deepeval CLI is ever needed.
- **Structured outputs in `llm.py`** use `create()` with `output_config.format` built by `anthropic.transform_schema`, not `messages.parse()`: `parse()` validates inside the SDK call, so a `max_tokens`-truncated reply would raise and lose its usage record.
- **Hugging Face downloads are flaky on this machine** (server disconnects mid-snapshot). huggingface-hub refuses an incomplete cached snapshot offline, so fetch any missing file with `hf_hub_download` and retry, then run with `HF_HUB_OFFLINE=1` once models are cached. The HF cache runs without symlinks on Windows (files live directly in `snapshots/`, `blobs/` looks empty); that is expected.
- `requirements.txt` is generated with `uv export` for pip users; don't hand-edit it. It has no index line, so pip needs `--extra-index-url https://download.pytorch.org/whl/cu132`.
- **One-time machine setup, done by the user** (these change system settings, so ask rather than doing them):
  - Windows long paths: enabled (verified 2026-12-02); Hugging Face cache paths exceed 260 characters.
  - In NVIDIA Control Panel, set "CUDA - Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" for the project's `python.exe`. Otherwise an out-of-memory silently spills into system RAM and training crawls with no error.

### GPU discipline

- `gpu.py` calls `torch.cuda.set_per_process_memory_fraction` for a cap of about 13.5 GB at process start, so a breach raises instead of destabilising Windows.
- Every GPU stage logs `torch.cuda.max_memory_allocated()` to telemetry.
- Never hold the training model and the RAG models in memory together. Free and `torch.cuda.empty_cache()` between stages.
- `smoke_gpu.py` checks: CUDA visible, GPU name, a 4-bit NF4 load of the base model, one forward and backward pass, and peak VRAM printed.

## Claude API rules

**Before writing or changing any Anthropic SDK call, load the `claude-api` skill and follow it over anything recalled from memory or written here.** Request shapes changed across model generations. The rules below are the ones that shape this project's design:

- All calls go through `src/memo_rag_lab/llm.py`, which records usage and cost for every request. No script constructs its own client.
- Credentials use the SDK's default resolution (`ANTHROPIC_API_KEY`, or an `ant auth login` profile). Whether the user's Max subscription covers direct API calls is unconfirmed; `smoke_api.py` settles it, and if it fails, tell the user rather than working around it.
- **No sampling parameters.** `temperature`, `top_p` and `top_k` return a 400 on both models. Do not add them, including through third-party wrappers.
- **No forced tool choice and no assistant prefill** on Sonnet 5.5. For JSON, use structured outputs (`client.messages.parse` with a Pydantic schema).
- **Set `output_config.effort` explicitly per route** in config. Starting points: Haiku bulk generation `low`; RAG answer `low`; Executive and judge `medium`. The RAG answerer and the MeMo Executive's final answer must use the same model and effort.
- **Check `stop_reason` before reading content.** Handle `"refusal"` and `"max_tokens"` as recorded outcomes, not crashes. Sonnet calls opt into the server-side refusal fallback the skill recommends; `llm.py` records the model that actually served each response so fallback-served answers can be flagged in results. Haiku 5.5 has no server-side fallback: log and skip the item.
- **Prompt caching for contextual retrieval:** the full document is the cached prefix, the chunk is the varying suffix. Confirm it works by checking `usage.cache_read_input_tokens` is non-zero on the second chunk of a document.
- Don't lowball `max_tokens` (about 16000 for non-streaming calls unless the output is deliberately tiny).
- Prices in `configs/pricing.yaml` start from Sonnet 5.5 at $2 / $10 per million tokens and Haiku 5.5 at $0.10 / $0.50 (prompts up to 100K tokens). Confirm them against the live pricing page when the file is created, and record the date.

## Corpus and evaluation set

- **Base corpus:** 3-4 companies in one sector, most recent fiscal year, two excerpts each (business and risk factors; MD&A plus selected financial notes), giving 6-8 PDFs and about 200-250 pages. Recent filings are preferred because Claude may already know older ones. The user picks the companies.
- **Sourcing:** 10-K PDFs come from company investor-relations sites (EDGAR serves HTML). Default to the user downloading them by hand. If a download script is written, it reads its User-Agent from `SEC_USER_AGENT` in `.env`; never hard-code contact details.
- `scripts/prepare_corpus.py` slices page ranges from the downloads according to `data/corpus_manifest.yaml` and writes the SHA-256 of each excerpt back to the manifest.
- **Chosen 2026-12-02:** NVIDIA 10-K FY2026 (ended 2026-01-25), AMD, Intel and Broadcom 10-Ks FY2025 (Broadcom's ended 2025-11-02). Fresh: NVIDIA 10-Q for Q2 FY2027 (ended 2026-07-26). 8 base excerpts, 231 pages; 1 fresh excerpt, 11 pages. Ranges end where a section ends, never mid-sentence.
- **Page numbers are source-PDF pages** (1-indexed pages of the download), never printed labels, which drift (Intel's are offset by 2; Broadcom's shift after an unnumbered page). `Doc.page_map` maps excerpt pages back. Code reads the corpus through `corpus.load_manifest().docs("base")`, which keeps the fresh filing out.
- NVIDIA's fiscal year label runs a year ahead of the others for mostly the same calendar period, so every question and QA pair names the company and the fiscal period.
- **Fresh addendum:** about 10 pages from a later 10-Q or 8-K of one of the companies, in `data/fresh_pdfs/`. It is not indexed or used for training until the update experiment. It is parsed early (into `data/parsed/fresh/`, user-approved 2026-12-02) only so Sonnet can draft the fresh eval questions; `update.py` must re-parse it from the PDF so the update timing stays honest.
- **Questions:** 20 single-hop (exact numbers, dates, clauses), 20 multi-hop (across sections or companies), 10 fresh-document (answerable only after the addendum; a few should combine it with the base corpus). Plus about 12 dev questions for tuning.
- Sonnet drafts candidates from the parsed text. `validate_eval_set.py` checks every evidence quote appears verbatim in the parsed corpus. **The user reviews and signs off the final set**; an LLM-judged benchmark is only as good as its gold answers.
- Pipeline: `build_eval_set.py` drafts about 100 candidates in 16 Sonnet calls → `validate_eval_set.py` checks quotes (tiered exact/normalized match, ±1 page with auto-correction), split rules, self-containment, fact counts and near-duplicates → `data/eval_selection.yaml` records which candidates become eval and dev and why others were dropped → `--finalize` writes the question files with ids and `draft_id` provenance. The validator does not check calculated answers; recompute those from the quoted figures before sign-off.
- A fresh question must not state the 10-Q figure it asks about (three drafts did), or the 10-K alone answers it and the update experiment measures nothing.
- Measured 2026-12-02 on this corpus with Sonnet 5.5: about 3.1 characters per input token; at effort `medium` the drafting calls produced only 1-4K output tokens each (thinking stayed small), so the run cost $2.45 against a $2.90-3.81 estimate. Use 3.1 chars/token for later dry runs.

Question schema:

```json
{
  "id": "mh-007",
  "category": "single_hop | multi_hop | fresh",
  "question": "…",
  "gold_answer": "…",
  "answer_type": "number | date | text | list",
  "required_facts": [
    {"fact": "…", "evidence": {"doc_id": "…", "page": 12, "quote": "verbatim text"}}
  ],
  "requires_base_corpus": false
}
```

## System A: Hybrid RAG (`pipelines/rag/`)

1. **Parse** with Docling on CUDA to markdown, tables kept as markdown tables, with a page map so every span resolves to a page. Done by `scripts/parse_corpus.py` through `memo_rag_lab.parsing`, cached under `data/parsed/<split>/<doc_id>/` (`docling.json`, `pages.jsonl`, `document.md`, `meta.json`). No OCR (every page has a text layer), TableFormer accurate, compact tables (a third fewer characters), no HTML or underscore escaping so quotes match verbatim. Two cache versions: `CONVERT_VERSION` (GPU re-parse) and `EXPORT_VERSION` (re-render from `docling.json` in seconds). Measured 2026-12-02: 242 pages in about 4 minutes, peak VRAM 0.9 GiB, text coverage 99-103% of the PDF text layer. Docling assigns a paragraph that crosses a page break to one page, so a quote's page can be one off from the PDF: validators allow ±1 page.
2. **Chunk** by heading structure, about 600-800 tokens with light overlap for prose. A table is never split from its caption or header row; oversized tables split by row groups with the header repeated. Excerpts can be non-contiguous, and a range often opens with the tail of an earlier note, so never merge text across a page-range gap (a jump in the excerpt's `page_map`). Metadata: `doc_id`, company, fiscal year, section path, page range, `is_table`.
   - Implemented in `chunking.py` over `docling.json`; token counts use the bge-m3 tokenizer. Docling marks every heading level 1, so the hierarchy is inferred from heading text (Item / MD&A / Risk Factors = major; Note N, "Risks Related to", statements = sub; else minor), with company prefixes and "(Continued)" running headers stripped. Sections under 200 tokens merge with the next; short text after a table (footnotes) stays with it; the section path resets at a page-range gap. Result 2026-12-02: 439 chunks (129 with tables), 236K tokens, prose median ~670 tokens.
3. **Contextualize** each chunk with Haiku: whole document as cached prefix, then a 50-100 token context naming the company, period, section, and what a table measures. Store `text` and `contextualized_text` separately.
   - `rag/contextualize.py`: route `contextualize` capped at `max_tokens: 1000`; each document's first call runs alone to write the cache, and the run stops that document if the second call reads nothing from it. Per-chunk results in `contexts.jsonl` (resumable, keyed by chunk text hash). Dry run 2026-12-02: 439 calls, about $0.29 expected, $0.56 ceiling.
   - Run 2026-12-02: 439/439 contexts, 0 refusals or fallbacks, **$0.286**, whole ingest 110 s. Cache confirmed: one write per document, every later call read the full document prefix (17.4M cache-read tokens). Contexts median 54 words, ~145 output tokens.
4. **Index** in LanceDB: bge-m3 vectors (normalised, fp16) and a BM25 full-text index, both over `contextualized_text`.
   - Tables: `chunks` (System A) and `chunks_raw` (ablation, no contexts). Exact vector search, BM25 with stemming and stop words. 439 rows embed in about 7 s, peak VRAM 1.4 GiB.
5. **Retrieve** hybrid with RRF fusion to the top 25, rerank with `bge-reranker-large`, keep the top 5. Run the cross-encoder in our own code so its latency is attributable.
   - **Decision:** `bge-reranker-large` reads at most 512 tokens per pair, less than a chunk (up to 800) plus its context. Instead of truncating (which hides the tail of long chunks, often the table rows asked about), each chunk is scored as overlapping windows that each carry the chunk's context, and the chunk keeps its best window's score (MaxP). The README must state this.
   - Dev set (9 base questions, 14 facts), 2026-12-02: no-context table fact recall 79% @25, 57% @5 (p50 436 ms); contextualized table **100% @25, 71% @5** (p50 570 ms; contexts lengthen every rerank window). Top-5 misses are all cross-company multi-hop questions, where two companies' facts compete for five slots. Dev-set numbers only; nine questions are a tuning signal, not a result.
6. **Answer** with Sonnet from the 5 chunks only, with `[doc_id p.N]` citations and an explicit "not found in the provided documents" when the chunks don't contain the answer.
   - `rag/answer.py`: structured `FinalAnswer` (`answer`, `abstained`), shared with the MeMo Executive's final answer. The prompt shows chunk text with a `[page N]` line wherever a source page begins (from `Chunk.page_spans`) plus doc_id, company, fiscal period and section; it does **not** show the Haiku contexts, so answers rest on filing text. Citations are checked against the pages shown; any outside them are recorded as invalid. Records go to `results/runs/rag-answer-*/answers.jsonl` with retrieval and generation timings.
   - Dry run 2026-12-02 (49 base questions: 9 dev + 40 eval): ~4,900 input tokens per question, about $0.62 expected, $8.32 ceiling (the shared route's 16,000 max_tokens).
   - Dev run 2026-12-02 (9 base questions, `rag-answer-20261202-150749`): $0.098, 0 failures or fallbacks, 14 citations all within the pages shown, end-to-end p50 2.8 s / p95 4.0 s. Informal read: 7 correct; 1 approximately correct (dev-mh-04: used AMD's rounded "$1.3 billion" from MD&A, total $3,750M vs gold $3,766M, and said it was approximate); 1 honest abstention (dev-mh-03: the AMD debt fact was in the top 25 but not the top 5 — the cross-company slot competition, producing an abstention rather than a guess).
   - **Facts repeat across sections of a 10-K** (MD&A, notes, statements). Only 8/14 gold evidence pages were cited, yet every one of the other 6 cited pages contains the cited figure. So: judge citation accuracy as "the cited page supports the claim", never "matches the gold page"; and treat the quote-based retrieval hit rates as lower bounds (a chunk stating the same fact elsewhere counts as a miss). The judge rubric must also decide how to treat answers built on a source's own rounded figure.
7. **Update** (`update.py`): parse, chunk, contextualize, embed and append one new PDF, refresh the full-text index, and time and cost the whole thing.
   - Always re-parses from the PDF; `append_docs` deletes the document's old rows first, so a rerun replaces rather than duplicates. Refuses base documents and ad-hoc ids that collide with the manifest. `--table/--copy-from` updates a scratch copy for testing.
   - Throwaway test 2026-12-02 (NVIDIA 10-K pp. 46-47, not in the corpus, on a scratch table since dropped): 2 pages → 5 chunks, 19.4 s total (parse 8.7 s incl. Docling model load, chunk 1.8 s, contextualize 3.4 s, index 5.6 s), $0.0011. A question on page 46 (Rule 10b5-1 plans) went from no relevant chunk to the new chunk at rank 1 (rerank 0.999). Rerun replaced 5 rows, reused contexts at $0.

## System B: MeMo (`pipelines/memo/`)

Official code: https://github.com/arunv3rma/MeMo (MIT). **Read its data-synthesis and evaluation prompts before writing ours**, adapt them with attribution, and check any protocol detail below against the repo, since this summary came from the paper text rather than the source.

**Official repo, read 2026-12-02 (commit a679d32):** five steps exactly as below (1a direct, 1b indirect, 2 consolidation, 3 self-containment check then fix with the source chunk, 4 entity surfacing, 5 cross-doc "converging clues" and "parallel property"). Generation at temperature 1.1 / top_p 0.95, the check at 0.0; "hedges" are only duplicate requests against flaky vLLM servers. Consolidation and entity surfacing run over all of a document's pairs in one call; step 5 compares every anchor pair with all other documents' pairs in batches of 20, within evidence groups built from the benchmark questions. Training uses every surviving pair (steps 1-5) as user=question, assistant=answer, no system prompt, deduplicated on (doc, question), loss on answer tokens; their LoRA defaults are lr 4e-5 and 1 epoch (ours start at 2e-4, 3 epochs; tune on the probe set).

**Our adaptation** (`src/memo_rag_lab/memo/`: `prompts.py` adapted with attribution, `datagen.py` units and resumable runner, `estimate.py` dry runs): chunks from `chunking.py` are the units; filing metadata replaces "document date"; prompts add company-and-period naming, "we/our" resolution and table-cell facts; instructions are cached system prompts and outputs are structured. Steps 2 and 4 run per section group (≤40 / ≤60 input pairs, ≤40 outputs), step 3 checks and fixes in one call per source chunk or group, and step 5 samples anchors per document with candidates chosen by bge-m3 similarity from other companies. Pilot document: `nvda-10k-fy2026-financials` (63 chunks, table-heavy). Step 5 and assembly (train.jsonl, probe set, near-duplicate filter against eval/dev questions) are built after the pilot.

**Pilot, 2026-12-02 (prompts v1, `memo-datagen-pilot-20261202-155820`):** 377 calls, all `end_turn`, $0.53 (estimate $0.36), 459 s. Step 1: 1,661 pairs (44.4 direct + 18.9 indirect per 1K chunk tokens); step 2: 520 consolidated; step 3: 1,750 pass, 251 fixed (12%), 14 dropped (1%), **166 unchecked** (the checker skipped verdicts in ~40-pair batches); step 4: 379 entity pairs. Questions name NVIDIA 99-100%, company and period together 90%; in 789/790 direct answers every figure appears in the source chunk. Problems found and fixed in prompts v2: pairs about the filing's own structure ("where is X disclosed", "what does this table measure"); the checker dropping correctly computed derived figures; entity surfacing of line items instead of named entities; one consolidation relating two different kinds of measure. Step 3 now batches ≤20 pairs per call (`check_max_pairs`) with a retry pass for any pair left without a verdict. Estimator defaults are now the pilot's measured rates; recalibrated, it reproduces the pilot ($0.53, 1,663 / 513 / 408 pairs). Full-run projection with v2: steps 1-4 about $4.73 (ceiling $29.78), step 5 about $3.70, about 23K training pairs. Yields were measured on a table-heavy document; prose documents may differ.

**Pilot rerun with prompts v2, 2026-12-02 (`memo-datagen-pilot-20261202-162935`):** $0.496, 424 calls all `end_turn`. Step 1: 1,606 pairs; step 2: 526; step 3: 1,884 pass, 204 fixed (10%), 44 dropped (2%: 22 navigation, 8 unsupported, 4 duplicates, 3 unrelated measures), **0 unchecked**; step 4: 212 entity pairs, now on named entities (products, segments, debt notes, lawsuits, laws, Groq) instead of line items. Step 5 (`memo/crossdoc.py`) and assembly (`memo/assemble.py`: exact dedup, bge-m3 near-duplicate filter at cosine 0.90 against eval and dev questions, stratified 200-pair paraphrased probe set, chat-format `train.jsonl`) are built and unit-tested; `--crossdoc` and `--assemble` each have a `--dry-run`.

**Steps 1-4, all 8 documents, 2026-12-02 (`memo-datagen-20261202-163715` + the v2 pilot):** $3.34 total (estimate $4.73), 0 failed units, 0 unchecked pairs (retries recovered 15). 12,844 verified pairs + 2,045 entity pairs = 14,889. Business excerpts yield fewer pairs per token than financials and get many more step-3 rewrites (43-52% vs 10-14%), almost all adding the full company name or the fiscal period, or resolving "it/its"; facts unchanged. Drop rates 2-7%. Phase 3 API spend so far: $3.87 (incl. the superseded v1 pilot).
**Step 5 dry run:** 160 Sonnet calls, $3.85 expected ($26.95 ceiling); nearest-neighbour candidates come from comparable items of other companies (segment costs, operating margins, cash flows).
**Assembly dry run (before step 5):** 200 exact duplicates and **155 near-duplicates of eval/dev questions** (cosine ≥ 0.90, some word-for-word: Haiku and the Sonnet eval drafter phrase the same fact the same way) dropped, touching 28 eval/dev questions; 14,534 training pairs. The figures of 128/148 dropped pairs survive in kept pairs; the rest are mostly pre-computed combinations that mirror eval multi-hop answers (e.g. the 20.3% escrow ratio), so MeMo must compose those answers as RAG does. The README must state this filter and its effect.
**Step 5, 2026-12-02 (`memo-crossdoc-20261202-173230`):** 160 anchors, 323 cross-document pairs (221 parallel-property comparisons, 102 converging clues; 2-4 documents each), all served by Sonnet 5.5, 0 failures, $2.18 (estimate $3.85). Known weakness: synthesising from pairs, not source text, inherits a candidate pair's rounding (e.g. AMD Data Center "$16.6 billion" instead of $16,635M).
**Assembly, 2026-12-02:** 15,212 collected, 200 exact duplicates and 157 eval/dev near-duplicates dropped, **14,855 training pairs** (step 1: 9,263; step 2: 3,226; step 4: 2,045; step 5: 321) in `data/memo/train.jsonl`; 200-pair stratified probe set with Haiku paraphrases ($0.01) in `probe.jsonl`; counts and every dropped near-duplicate in `stats.json`. Under Qwen2.5's chat template: median 113 tokens per example, p99 233, max 344, so `max_seq_len` 512 truncates nothing; 1.8M tokens per epoch, 855K of them answer tokens. **Phase 3 data synthesis total: $6.06** (incl. the superseded v1 pilot).
**Gotcha (transformers 5):** `apply_chat_template(..., tokenize=True)` returns a dict (`input_ids`, `attention_mask`), not a list; `len()` of it is 2. Render with `tokenize=False` and tokenize separately, or index `["input_ids"]`.

### `1_generate_qa.py`: five-step data pipeline

1. Fact extraction per chunk: direct facts, then inferred facts (Haiku).
2. Consolidation of related pairs into multi-fact questions (Haiku).
3. Self-containment check: rewrite or drop any pair that needs the source text to make sense (Haiku). For 10-Ks this means **every question names the company and fiscal period**; "What was total revenue?" collides across companies.
4. Entity surfacing: questions that describe an entity, answers that name it, to counter the reversal curse (Haiku).
5. Cross-document synthesis over groups of related chunks (Sonnet). Cost grows quadratically with group size, so cap it.

Output is chat-format JSONL in `data/memo/train.jsonl` with `meta` (step, doc_id, chunk_id) kept outside the trained text. Hold out a paraphrased **probe set** that is not trained on. Drop near-duplicates of eval and dev questions (embedding similarity) and report how many were dropped. The stage is resumable: per-chunk outputs on disk, completed chunks skipped on rerun. Expect tens of thousands of pairs for this corpus; pilot on one document first to size the run.

### `2_train_lora.py`: QLoRA on the 3080 Ti

- 4-bit NF4 with double quantisation, bf16 compute, gradient checkpointing.
- LoRA `r=16`, `lora_alpha=32`, dropout 0.05, targets `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` (the paper's LoRA runs adapt all attention and MLP projections).
- Batch size 2 with gradient accumulation for an effective batch of 16-32; LR 2e-4, constant schedule with 5% warmup, weight decay 0.01, 3 epochs to start.
  - User decision 2026-12-02: micro-batch 8 x accumulation 2 (effective 16), since sequences are short (max 344 tokens) and VRAM has headroom; `--benchmark` compares micro-batch 4 and 8 first.
  - Implementation (`2_train_lora.py`): TRL `SFTTrainer` on prompt/completion rows (`completion_only_loss=True` masks the prompt), length-grouped batches, PEFT model built explicitly (`prepare_model_for_kbit_training` + `get_peft_model`), `adamw_torch` default, checkpoints every `save_steps` (keep 3), automatic resume, `PowerSampler` (nvidia-smi) for energy. transformers 5 renames: `warmup_ratio` is gone (`warmup_steps` takes a float ratio) and `group_by_length` is `train_sampling_strategy="group_by_length"`. Qwen2.5's chat template adds its default system prompt when none is given; serving must use the same template.
  - Benchmark 2026-12-02 (25 steps each, effective batch 16): micro 4 x accum 4 = 6.26 s/step, 436 tokens/s, 4.9 GiB peak reserved, 128 W, ≈4.8 h for 3 epochs; **micro 8 x accum 2 = 3.33 s/step, 704 tokens/s, 7.0 GiB, 148 W, ≈2.6 h (2,787 steps), ≈0.38 kWh**. Verified on a collated batch that only the answer and `<|im_end|>` carry loss. Early loss ~1.2, token accuracy ~0.70.
  - Full run 2026-12-02 (`memo-lora-v1`, telemetry `results/runs/memo-train-20261202-180702`): 2,787 steps, 2.44 h wall, 619 tokens/s, peak 6.2 GiB allocated / 6.9 GiB reserved, mean 131 W, 0.32 kWh. Mean logged loss per epoch 0.995 / 0.598 / 0.331, token accuracy 0.745 / 0.829 / 0.900 (training data; the steady drop each epoch is memorisation, which is the goal, but the probe set decides whether it generalises to paraphrases). Adapter in `models/memo-lora-v1/adapter/`.
  - Probe gate, v1 (200 probes, greedy, `models/memo-lora-v1/probe_results.json` holds every answer): the headline figure recall (adapter 56.4%, base 30.8%) is misleading, because most gold figures are stated in the question and any answer can echo them. **Recall of figures not in the question:** base 0.3%, adapter 28.9% on paraphrases and only 28.6% on the exact trained questions. Token F1 0.23 / 0.59 / 0.72. So the gate passes (the adapter clearly beats the base model, which mostly says it has no access), but v1 has learned the form of each answer (company, period, phrasing) far better than its figures: it answers with plausible wrong numbers (Intel FY2025 comprehensive income "-$2,503M" vs +$850M), even on trained questions. Unstated-figure recall by origin (paraphrase): step 1 20%, step 2 17%, step 4 69%, step 5 33%. Adapter generation is slow (23-28 new tok/s at batch 16 vs ~105 for the bare base): unmerged LoRA on a 4-bit base. Only 1/200 adapter answers hit `max_new_tokens`.
  - `--continue-from memo-lora-v1 --epochs 6 --run-id memo-lora-v2` resumes v1's last checkpoint into a new run (transformers resets `max_steps`/`num_train_epochs` from the new args after loading the state; the constant LR schedule makes continuing clean) and exports `epoch-N/` adapters; `--probe --run-id X --adapter epoch-N --skip-base` probes one of them.
  - Continuation 2026-12-02/03 (`memo-lora-v2`, epochs 4-6, telemetry `results/runs/memo-train-20261202-213650`): 2,787 more steps, 2.50 h, 605 tokens/s, peak 6.4 GiB allocated / 7.1 GiB reserved, 130 W, 0.32 kWh. Mean logged loss per epoch 0.20 / 0.14 / 0.11.
  - **Probe by epoch** (paraphrases, recall of figures not stated in the question; `probe_results-epoch-N.json`): v1 (3 epochs) 28.9%, epoch 4 28.1%, epoch 5 39.5%, **epoch 6 43.6%** (all unstated figures right 28.2%, token F1 0.64; on the exact trained questions 60.5%). By origin at epoch 6: step 1 57%, step 2 39%, step 4 75%, step 5 27% (cross-document pairs did not improve past v1's 33%). Still rising at epoch 6, so more epochs might help further; not tried. **Chosen: `memo-lora-v2/epoch-6`** (`memo_protocol.adapter`). Even so, more than half of unstated figures are wrong on paraphrases: the Executive's corroboration rule matters.
- **Loss on answer tokens only**, as in the paper.
- Short max sequence length (QA pairs are short; start at 512), fixed seed, periodic checkpoints so a sleep or crash loses little.
- Save to `models/<run_id>/`. Log loss, tokens per second, wall time and peak VRAM to telemetry.
- Sanity gate: probe-set recall with the adapter against the same base model without it. If the adapter barely beats the base model, fix training before running the Executive protocol. Tune epochs or rank on the probe and dev sets only.

### `3_serve_eval.py`: three-stage Executive-Memory protocol

The Memory model runs in-process through transformers (4-bit base plus adapter, batched generation); vLLM does not run on native Windows. Sonnet is the Executive and only ever sees the Memory model's text answers, never documents.

| Stage | Budget | What happens |
|---|---|---|
| 1. Grounding | 1 turn | Executive splits the query into small sub-questions; Memory answers each independently (batch them). |
| 2. Entity identification | up to 7 turns | Follow-up questions narrow candidate entities. Out of budget: take the top-ranked candidate. No candidates: skip Stage 3. |
| 3. Answer seeking | up to 8 turns | Executive gathers supporting facts, may switch entity if Stage 2 was wrong, stops when evidence suffices, writes the final answer. |

Memory temperatures follow the paper: 0.1 in Stages 1-2, 0.3 in Stage 3. Log every turn (sub-question, Memory answer, tokens, latency) so the report can show turns per question.

**Official protocol, read 2026-12-02** (`evaluation_pipeline/structured_multi_turn/eval_msq_trng_structured_multi_step.py` and `general_eval_prompt_utils.py`, commit a679d32): budgets 7 entity / 8 answer turns, **dead-end threshold 3** (a sub-question with 3 "I don't know"s is listed as a dead end; per-candidate IDK counts drive rank decay and elimination), memory temperatures 0.1 / 0.1 / 0.3. Every sub-question goes to the memory model wrapped in `prepare_prompt_for_checking_mem_knowledge` ("Answer this question: ... only if highly confident, else say 'I don't know' ... strict JSON {answer, reasoning}"), although the memory model was trained on bare questions; the "I don't know"s feed dead ends and are filtered out before the final synthesis. The Executive's prompts request 3 paraphrases per sub-question, but the code queries only the canonical one. An unparsable Executive output is noted in the history and consumes its turn. The official final prompt allows general knowledge "clearly separated".

**Implementation** (`src/memo_rag_lab/memo/executive.py`, `executive_prompts.py`, `memory.py`; `pipelines/memo/3_serve_eval.py`): the official control flow, with structured outputs (Pydantic schemas per phase) and the static instructions as cached system prompts. Adaptations: paraphrase fields dropped; prompts rewritten for 10-K questions (sub-questions name the company in full and the fiscal period, as the training questions do; calculations ask for each input and the derived figure; an entity already named in the question is confirmed on the first entity turn with no sub-questions); the Executive is told the memory can be confidently wrong and to corroborate a single-source figure; the final answer uses `executive_final` (same model and effort as `rag_answer`), the shared `FinalAnswer` schema, no outside knowledge and the same abstention text. Sub-questions are deduplicated and capped at `max_sub_questions` (12) per turn. `memory_prompt` (config) chooses `official` or `plain` (default); `--check-memory N` compares them on probe questions (recall, IDK rate) before any API run. A reply counts as "I don't know" only when little is left once the phrase is removed (`memory.is_idk`): the model often opens with "I don't know." and answers anyway. **Serving merges the adapter**: the 4-bit base is dequantised to bf16 (`model.dequantize`, exactly the weights the adapter was trained against) and the LoRA merged in (`merge_and_unload`); merging into the 4-bit weights would re-quantise the sum and round the small LoRA update away. `--check-memory` also measures merged-vs-unmerged agreement and speed; `tests/test_memo_memory.py` has a GPU test that the last-token logits match.
**Memory check, 2026-12-03** (`memo-lora-v2/epoch-6`, all 200 probe paraphrases, greedy, 71 with figures the question does not state; `results/runs/memo-memcheck-20261203-012132`):

| | unstated-figure recall | all unstated right | token F1 | tok/s | peak VRAM |
|---|---|---|---|---|---|
| unmerged, plain | 43.6% | 28.2% | 0.636 | 25 | 2.4 GiB |
| unmerged, official | 40.0% | 22.5% | 0.572 | 26 | 2.6 GiB |
| merged, plain | 45.8% | 29.6% | 0.640 | 62 | 7.5 GiB |
| merged, official | 40.1% | 22.5% | 0.568 | 56 | 7.6 GiB |

Decisions: **serve merged** (same accuracy, 2.5x faster, load 12 s vs 23 s; greedy outputs are identical on 56% of probes and token F1 0.89 against unmerged, because bf16 rounding of the merged weights flips near-tied tokens, which then compound; last-token logits match, GPU test passes); **plain prompt** (bare questions, as trained). The 3B memory model never follows the official wrapper's JSON format (0/200), and prefixes "I don't know." to 14-15% of replies that then answer anyway, often with correct figures. **No reply in 200 is a bare "I don't know"** under either style, so the protocol's dead-end and IDK-decay rules will rarely fire: this memory model never abstains, it is confidently wrong. The Executive's corroboration rule carries that load. (A first 60-probe check had only 15 questions with unstated figures and pointed the other way; the 200-probe run supersedes it.)
**Dev run 2026-12-03** (9 base dev questions, `memo-answer-20261203-032316`): 9/9 completed, 0 failures, refusals, truncations or fallbacks, **0 abstentions**; $0.428 ($0.048/question, a third of the planning estimate; the estimator now uses these measured shapes); every entity confirmed on turn 1, 1.8 answer turns, 7.9 memory sub-questions per question, 0 "I don't know"; latency p50 42 s / p95 79 s (Executive 29 s, memory 13 s median), memory load 27 s at 7.2 GiB. Per phase, mean output tokens incl. thinking: grounding 680, entity 770, answer 1,090, final 135. Informal read (not judged): 3 correct (dev-sh-03, dev-mh-01, dev-mh-04), 2 partly correct (dev-mh-02, dev-mh-05), 4 wrong (dev-sh-01, dev-sh-02, dev-sh-04, dev-mh-03); RAG on the same nine: 7 correct, 1 approximately, 1 abstention. **Failure mode:** the memory model gives a different figure for each paraphrase (six distinct warranty-liability figures for dev-sh-01, none correct), and the Executive takes the figure that recurs, which is often a repeated error. In dev-mh-03 and dev-mh-05 the gold figure appeared in the trace and was outvoted. Wrong answers are stated as answers (sometimes hedged "not fully confirmed"), never as abstentions. Dry run 2026-12-02 (49 base dev + eval questions, planning assumptions): about $0.15/question expected ($7.25), $0.66 if every turn budget is used, $150 ceiling at max_tokens. Offline tests (`test_memo_executive.py`) script the Executive and memory to check budgets, exhaust/no-candidate/pivot paths, unusable outputs, IDK filtering, dead ends and the request shapes.

### `update.py`: adding the fresh document

Default path: run the five-step pipeline on the addendum (with cross-document synthesis against related base chunks), then continue training the existing adapter on the new pairs mixed with a replay sample of the old ones. Keep the pre-update adapter as its own artifact. Stretch comparisons: a separate addendum adapter merged with TIES, and a full retrain as the upper bound.

**Implementation** (`pipelines/memo/update.py`, data in `src/memo_rag_lab/memo/update.py`, QLoRA pieces shared with `2_train_lora.py` in `memo/training.py`): parse from the PDF (`parsing.parse_from_pdf`, shared with the RAG update) → chunk → steps 1-4 (`datagen.run_doc_steps`, shared with `1_generate_qa.py`) → step 5 with the 10-Q's pairs as anchors and candidates from every base document, **the same company's 10-K included** (`step5_units(exclude="doc_id")`, prompt `CROSSDOC_UPDATE`: same-company changes across periods, never a quarterly figure against an annual one) → exact dedup and the eval/dev near-duplicate filter (fresh questions included) → a 50-pair paraphrased probe of the new pairs → `train.jsonl` of new pairs plus `memo_update.replay_ratio` (2.0) replayed original pairs, all under `data/memo/update/<doc_id>/` (never the base files) → continued training from `memo_protocol.adapter` loaded as trainable (`build_model(init_adapter=...)`), `memo_update.epochs` (6) with per-epoch exports, into `models/memo-lora-v2-update/`. Every step is timed and costed under stage `update`; data steps and training resume from disk (a resumed run under-reports time). `2_train_lora.py --probe --probe-file` probes learning (the update probe) and forgetting (the base probe). **Dry run 2026-12-03:** 23 chunks (12 with tables), 12K tokens; 209 calls, $0.71 expected ($4.93 ceiling); ~1,200 new + 2,400 replayed pairs x 6 epochs ≈ 1,350 steps ≈ 1.2 h. The RAG update of the same filing goes into a copy of the index (`--table chunks_updated --copy-from chunks`), so `chunks` stays the base index and the pre-update run stays reproducible.

### Deliberate deviations from the paper (the README must list these)

1. QLoRA on a 3B model, where the paper's headline results fully fine-tune 14B and report LoRA as clearly worse. This is a consumer-GPU variant, not a reproduction.
2. Claude models generate the training data and act as Executive (paper: Qwen2.5-32B generator).
3. Executive temperatures cannot be set on Claude 5.5 models.
4. A corpus of a few hundred pages, against thousands of documents and around a million training pairs in the paper.
5. Rubric metrics judged by Sonnet, against the paper's binary accuracy judged by Gemini.
6. Updates by continued training with replay, against the paper's train-and-merge experiment. The update's cross-document step pairs the new filing with every base document including the same company's earlier filing, with a prompt of our own (`CROSSDOC_UPDATE`).
7. Data synthesis can't set temperature (paper: 1.1 for generation, 0.0 for the check); consolidation and entity surfacing run per section group, not per whole document, with capped outputs; the self-containment check and fix are one call per source chunk.
8. Cross-document synthesis samples a capped number of anchors per document and picks candidates by embedding similarity from other companies, instead of comparing every pair within benchmark-question evidence groups (which would leak the eval set and grow quadratically).
9. Executive prompts adapted to 10-K questions (company-and-period sub-questions, input figures for calculations, figure corroboration), unused paraphrase requests dropped, structured outputs; the final answer may not use outside knowledge (official: allowed, separated) so that MeMo and RAG answer under the same rules.
10. The memory model is served in-process through transformers with the LoRA merged into a dequantised bf16 base (paper: vLLM).
11. Sub-questions go to the memory model as bare questions, as it was trained, not in the official "answer only if highly confident, else I don't know, strict JSON" wrapper: on the probe set the 3B model never produced the JSON, prefixed "I don't know." to answers it then gave anyway, and recalled fewer figures (40% vs 46%). It never gives a bare "I don't know", so the dead-end and IDK-decay rules seldom fire.

Also note the licence: `Qwen2.5-3B-Instruct` is under the non-commercial Qwen Research licence. `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) is a config-level swap if that matters.

## Evaluation (`eval/`)

`run_eval.py` runs each system over the questions sequentially with models warm, writes `results/runs/<run_id>/answers.jsonl`, and snapshots the config and git SHA into the run directory. `judge.py` scores afterwards from saved answers, so judging can be rerun without regenerating answers.

**Metrics** (judge is Sonnet through DeepEval, blind to which system wrote an answer):

- **Answer Correctness:** G-Eval score against the gold answer. For single-hop number questions, also a deterministic normalised numeric match as a cross-check.
- **Faithfulness / Hallucination Rate:** for both systems, judged against the gold evidence passages, since MeMo has no retrieved context. Report hallucination rate next to **abstention rate**: a wrong confident answer and an honest "not found" are different failures. RAG additionally gets standard faithfulness to its retrieved chunks.
- **Multi-Hop Recall:** fraction of a question's `required_facts` that are present and correct in the answer.
- If DeepEval's Anthropic class sends `temperature`, the API will reject it. Subclass `DeepEvalBaseLLM` over `llm.py` instead.

**Fairness rules:**

- Tune on `dev_questions.json` and the probe set only. The 50 eval questions are run for the record, not iterated on.
- Same Sonnet model and effort for the RAG answerer and the Executive.
- With 20 questions per category, report bootstrap 95% confidence intervals and state plainly in the README that small gaps are noise.
- **Closed-book baseline** (`baselines.py`): Sonnet with no corpus, to measure what the model already knows from public filings. Optional stretch: full-context baseline with the whole corpus in the 1M window.
- Spot-check the judge: the user hand-grades 10 answers and the agreement is reported.

**Update-agility experiment:** optionally ask the 10 fresh questions before the update as a control, ingest the addendum on both systems (timed and costed), ask the 10 fresh questions, then re-ask the 40 base questions on both to measure forgetting or regression.

**Implementation** (`src/memo_rag_lab/evaluation/`; CLIs `eval/run_eval.py`, `eval/judge.py`, `eval/baselines.py`):
- **Runner:** systems behind one interface (`systems.py`: load once, timed as the cold start; answer; free the GPU before the next system). Phase `pre` serves `chunks` and `memo_protocol.adapter`; phase `post` serves `evaluation.rag_table_updated` and `models/<memo_update.run_id>/<serve_adapter>`. `answers.jsonl` is appended per answer and a rerun with `--run-id` skips what is done; an API error is recorded as a failed answer, not a crash. `run_config.json` holds the config, git commit/branch/dirty, question-file SHA-256s, what each system served and library versions. `--dry-run` prices answers from the latest measured run per system (`rag-answer-*`, `memo-answer-*`, later `eval-*`), plus the judge.
- **Closed-book baseline** (`evaluation/baselines.py`, route `closed_book` = the `rag_answer` anchor): same `FinalAnswer` schema and abstention text; told to answer only facts it knows and never guess a figure.
- **Judge** (`evaluation/judge.py`): DeepEval metrics on `ClaudeJudge`, a `DeepEvalBaseLLM` whose every request goes through `llm.call` on route `judge` (structured outputs from DeepEval's own Pydantic schemas, no sampling parameters, `supports_log_probs` false so G-Eval scores without logprobs). DeepEval's telemetry and .env loading are switched off before import. Blind: the judge sees question, gold, evidence and the answer with RAG's `[doc_id p.N]` citations stripped, never the system name (MeMo's own wording, e.g. "retrieved answers", can still hint; the README must say so). Per answered question: **correctness** = G-Eval with fixed steps (units and scale free; rounding no coarser than the gold's; a coarser rounding or a calculation from a figure the filing itself rounds, within ~1%, earns half that element; "correct" = score ≥ `evaluation.correct_threshold` 0.7); **hallucinated** = DeepEval's HallucinationMetric (in deepeval 4.x the score is the share of gold evidence passages the answer agrees with, 1 = no contradiction) finds any contradiction of the gold evidence; **fact_recall** = our per-fact judge (one structured call, correct / incorrect / missing per required fact; a consistent coarser rounding counts as correct); **faithfulness** (RAG only) = DeepEval's FaithfulnessMetric over the chunks the answerer saw, rebuilt from `chunks.jsonl` (chunk text is never written to answers.jsonl, which is committed); **numeric_match** = `evaluation/numeric.py`, scale-aware, exact to 0.1%, for number questions (no API). Abstained or failed answers cost no judge calls (correctness 0, facts missing, not hallucinated). Hallucination covers only contradictions of the required facts' evidence; extra wrong claims elsewhere in an answer go uncounted unless they contradict it, and `facts_incorrect` is the cross-check. `judgments.jsonl` is resumable; `scores.json` has mean and bootstrap interval per system x category (`evaluation/stats.py`).
- **Tests:** `tests/test_evaluation.py` drives the real DeepEval metrics through a fake Anthropic client that answers by requested schema (6 judge calls for a RAG answer, 3 otherwise), plus the numeric matcher, bootstrap, the closed-book request shape and the runner's resume and error handling; `tests/test_memo_update.py` covers replay sampling, file locations and same-company step-5 candidates.
- **Dry run 2026-12-03** (judge per-answer calls and tokens are planning assumptions until a pilot): pre-update 3 systems x 50 questions, answers $3.14 (RAG $0.0115/question measured, MeMo $0.047 measured, closed-book $0.005 planned) + judge ~$5.26; post-update 2 systems x 50, answers $2.91 + judge ~$4.15; MeMo update $0.71 + ~1.2 h training; RAG update ~$0.01.
- **Judge pilot 2026-12-03** (the 18 dev answers: `rag-answer-20261202-150749`, `memo-answer-20261203-032316`; judgments.jsonl and scores.json in each): $0.46, 0 metric errors. Agrees with the informal read on all 18: RAG 7 correct at 1.0, the abstention at 0 and not a hallucination, dev-mh-04 (built on AMD's rounded $1.3 billion) 0.70, exactly the correct threshold; MeMo 3 correct at 1.0, 2 partly correct at 0.50, 4 wrong at 0-0.20, and all 6 wrong or partial answers flagged as hallucinations. numeric_match is a cross-check only: it credited MeMo's dev-mh-03 with a gold figure that appears in a sentence rejecting it. Measured per answered question: RAG 6 calls, 11.4K in / 2.2K out tokens, $0.045; MeMo 3 calls, 3.6K / 0.4K, $0.011 (`JudgeAssumptions` now uses these).
- **Pre-update run 2026-12-03** (`eval-pre-20261203-043040`, 3 systems x 50 eval questions): 150/150 answered, 0 failures or fallbacks; answers $3.02 (RAG $0.565, MeMo $2.371, closed-book $0.084); latency p50 / p95: RAG 2.5 / 5.9 s, MeMo 38 / 78 s, closed-book 1.3 / 3.4 s; loads RAG 16 s, MeMo 11 s. Judged for $2.27, 0 metric errors. Correct (score >= 0.7) on the 40 base questions: RAG 33, MeMo 16, closed-book 2 (closed-book abstained on 47/50: Sonnet does not know these filings). Fresh questions (control, before the update): RAG abstained on all 10, MeMo answered 9 of 10 and all 9 were judged hallucinations. **Judge issue found:** all 5 RAG answers flagged as hallucinated (mh-013/015/016/017/019) are partial abstentions (one figure given, the other said to be missing from the excerpts); DeepEval's HallucinationMetric scores "not available" as a contradiction of evidence that contains the figure, while the per-fact judge marks it missing. MeMo's flags agree with the per-fact judge (31 of 32; the other, sh-001, adds an unsupported job title, a true catch). **Resolved (user decision 2026-12-03): judge version 2.** One rule added to DeepEval's hallucination verdict prompt (`evaluation_template` subclass in `evaluation/judge.py`; everything else is DeepEval's text): saying a fact or figure is unavailable, not provided, not found or cannot be determined is not a contradiction. `eval/judge.py --rescore-hallucination` re-ran only that metric on the 91 answered judgments ($0.385; first verdicts kept as `hallucinated_v1` etc.): RAG 5 -> 0 (exactly the 5 partial abstentions), MeMo 32 -> 32 (sh-001 still caught), closed-book 1 -> 1. New judgments are written at version 2 directly. **The README must state** that this correction was made after reviewing the first eval judgments, that it applies to every system alike, that no system was changed, and the before/after counts. Also fixed: `numeric.py` lost the scale of accounting negatives ("$(10,318) million", sh-014).
- **RAG update 2026-12-03** (`rag-update-20261203-052935`, into `chunks_updated` copied from `chunks`): 11 pages -> 23 chunks (12 with tables), **34.6 s** end to end (parse 21.4 s incl. Docling load, chunk 1.9 s, contextualize 5.7 s, index 5.6 s), **$0.0095**, cache read on every context call; table now 462 rows. The first MeMo update attempt (`memo-update-20261203-053022`) stopped at steps 1-4 on the Phase 3 guard that refuses non-base documents in `datagen.load_doc_chunks`, before any API call ($0); the update path now opts in with `allow_fresh=True` and the base pipeline still refuses the 10-Q (tested). Reported update timing comes from the rerun, which re-parsed from the PDF.
- **MeMo update 2026-12-03** (`memo-update-20261203-053141`, adapter `models/memo-lora-v2-update/`): **0.90 h** end to end (parse 15 s, chunk 2 s, steps 1-4 222 s, step 5 53 s, assemble 17 s, train 2,939 s), **$0.462** API (steps 1-4 $0.223, step 5 $0.237, probe paraphrases ~$0.002) + 0.110 kWh ($0.04 at $0.33/kWh; cloud-GPU equivalent $0.28 at $0.35/h). Data: 1,103 pairs collected (step 1 661, step 2 236, step 4 105, step 5 34 kept), 30 exact duplicates and **37 eval/dev near-duplicates dropped, 33 of them of six fresh eval questions** (fr-002/003/004/005/007/008); 1,036 new + 2,072 replayed = 3,108 rows; step 3: 862 pass, 102 fixed, 14 dropped. Training: 1,170 steps, 0.80 h, 802 tokens/s, 6.8 GiB peak reserved, mean loss per epoch 0.27 / 0.09 / 0.05 / 0.03 / 0.02 / 0.01. **Probes** (recall of figures not stated in the question): on 50 paraphrased 10-Q probes the updated adapter 63.0% (95.1% on the exact trained questions) vs the pre-update adapter 7.3% (control); on the 200 base probes 41.8% vs 43.6% before the update (trained wording 57.1% vs 60.5%, token F1 0.612 vs 0.636): small overall, but step-1 fact pairs fell from 56.9% to 41.2% while step-5 pairs rose from 27.2% to 35.3%. Served after the update: the final adapter (`memo_update.serve_adapter: adapter`). **Update agility: RAG 34.6 s / $0.0095; MeMo 0.90 h / $0.46 + local GPU (about 94x slower).**
- **Post-update run 2026-12-03** (`eval-post-20261203-094702`: RAG on `chunks_updated`, MeMo on `memo-lora-v2-update/adapter`, 50 eval questions each): 100/100 answered, 0 failures or fallbacks; answers $2.92 (RAG $0.580, MeMo $2.342); latency p50 / p95 RAG 2.6 / 4.9 s, MeMo 31 / 63 s; loads RAG 26 s, MeMo 12 s. Judged at version 2 for $2.69, 0 metric errors. **Fresh questions (pre -> post):** RAG correct 0 -> 9, abstained 10 -> 0, hallucinated 0 -> 0, fact recall 0% -> 95%; its miss, fr-008 (needs the base corpus too), had all five slots filled by 10-Q chunks, so the 10-K fact was missing (an honest partial, not a hallucination). MeMo correct 0 -> 4 (fr-001/004/006/008), hallucinated 9 -> 5, fact recall 5% -> 55%, 0 abstentions; of the six fresh questions whose near-duplicate training pairs were dropped, 2 correct, of the other four, 2. **Base questions (forgetting and interference):** RAG correct 33 -> 33, hallucinated 0 -> 0, fact recall 91% -> 90%; 8/40 top-5 lists changed and 5 gained a 10-Q chunk; one regression caused by the update: in mh-001 the 10-Q chunk (p.21) pushed the 10-K cash flow statement (p.55) out of the top 5 and the answer used the equity note's $40.4B repurchases instead (score 1.0 -> 0.67); mh-011 rose 0.5 -> 0.8 with identical retrieval (generation variability). So RAG's update is not free either: new chunks compete for the five slots. MeMo correct 16 -> 18 (gained mh-005/007/009, sh-001; lost mh-010, sh-013), hallucinated 23 -> 22, fact recall 55% -> 50%; single-hop correct 30% -> 30% with fact recall 40% -> 25%, multi-hop correct 50% -> 60% with fact recall 69% -> 74%. That is the probe's direction (single-fact pairs forgotten, cross-document pairs gained), but within noise at 20 questions, and without sampling control a rerun of an unchanged system also moves several questions; the README must say per-question changes are not individually meaningful. **Phase 4 API spend: $12.21** (judge pilot $0.46, pre-update answers $3.02 and judge $2.27, judge v2 re-score $0.385, RAG update $0.0095, MeMo update $0.462, post-update answers $2.92 and judge $2.69).
- **Judge spot check** (`eval/spotcheck.py`): a blind sheet of 10 answers in `results/judge_spotcheck/sheet.yaml` (the five RAG partial abstentions flagged by hallucination v1, MeMo sh-001, RAG mh-001 after the update, and three clear cases drawn with seed 42: a RAG and a MeMo answer judged fully correct, a MeMo answer judged wrong and hallucinated; order shuffled). System names and judge verdicts are hidden (citations stripped as the judge saw them; RAG's "not in the excerpts" wording and mh-001, which the user already knows, can still be recognised). The header gives the judge's correctness steps, the version-2 hallucination rule worded for a human, and the fact verdict definitions. `key.json` maps items back; `--score` writes `agreement.json` (correct, hallucinated and per-fact agreement). The generator refuses to overwrite a sheet without `--force`. **Result 2026-12-03** (graded by the user, notes on every item): agreement with the judge on correct 10/10, hallucinated 10/10, fact verdicts 18/18; the optional 0-1 scores differ by 0.027 on average (max 0.08: on the partial abstentions the user split credit over three elements where the judge used four; both well under the 0.7 threshold). Against the first hallucination metric (v1) the user agrees on only 4 of the 9 items it scored: all five partial abstentions are graded not hallucinated, as v2 scores them. The sheet's header stated the v2 rule, so this confirms the judge applies the defined metric as a person would; it is not an independent test of which definition is right. Ten answers is a sanity check, not a measured error rate; the README must say so.
- **Local compute pricing set 2026-12-03** (user): electricity $0.33/kWh (UK tariff, about GBP 0.26), cloud GPU $0.35/h (RTX 3080 Ti / A10G class). Summaries written earlier (`models/*/train_summary.json`, update records) stored dollars at the old placeholders ($0.15/kWh, $0.40/h), so **`report.py` must recompute** from `energy_kwh` and `wall_s`. At the new rates: memo-lora-v1 0.321 kWh / 2.44 h = $0.11 energy or $0.85 cloud; v2 continuation 0.324 kWh / 2.50 h = $0.11 or $0.87; update training 0.110 kWh / 0.80 h = $0.04 or $0.28. Base training total $0.21 energy or $1.73 cloud-equivalent.

**Telemetry** (`results/runs/<run_id>/events.jsonl`, one event per stage or call):

```json
{"ts": "…", "run_id": "…", "system": "rag | memo | closed_book | judge | shared",
 "stage": "ingest | train | query | update | judge", "step": "contextualize",
 "question_id": null, "wall_s": 0.0, "peak_vram_mb": null,
 "model": "claude-haiku-5-5", "served_model": "claude-haiku-5-5",
 "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
 "cost_usd": 0.0}
```

Report from it: ingestion or training time, API cost and compute cost split into ingestion, per-query, update and judge (judge cost is never charged to a system), query latency p50 and p95 (say that p95 over 50 queries is coarse; report cold start separately), and update agility. Price local GPU time two ways: sampled power draw times an electricity rate, and a cloud-GPU hourly equivalent, both from `pricing.yaml`.

**Report** (`report.py`): regenerates `results/summary.md` and `results/charts/*.png` from saved run artifacts with matplotlib and seaborn. Charts: accuracy by category with confidence intervals, hallucination against abstention, cost breakdown, latency p50/p95, update agility, turns per question for MeMo. Sized and labelled to read on LinkedIn and in the README without a caption.

**Implementation** (`src/memo_rag_lab/report/`, CLI `eval/report.py`, built 2026-12-03):
- The runs behind every number are pinned under `report:` in `configs/default.yaml` (`ReportCfg`), so superseded or scratch runs (v1 pilot, raw-ablation ingests, the stopped update attempt) never leak in; they count only in the project's total spend. `data.py` computes everything (no API, no GPU); `report_data.json` holds every number shown; `summary.md` is the table view of every chart and says it is generated.
- **Telemetry gotcha:** stage-summary events (`contextualize_all`, an update's `steps1-4` and `total`) repeat their calls' `cost_usd` without a `model`; summing every event double-counted RAG's build ($0.57 vs $0.286) and the update experiment. `data.api_cost` counts only events with a model id. Project API total over every run directory: **$23.82**.
- Medians use `statistics.median` and p95 nearest rank, exactly as `runner.summarise_records`, so report and run logs agree.
- Training power/timing lives in git-ignored `models/*/train_summary.json`; the report copies the fields it uses to the committed `results/training_summaries.json` and reads that on a fresh clone. Dollars for local compute are always recomputed from kWh and seconds with the current `pricing.yaml` (old summaries stored placeholder-rate dollars).
- Cost accounting: build = shared Docling parse (counted in both systems) + RAG ingest or MeMo data synthesis + training; GPU time priced at the cloud rate for every GPU stage, electricity only where power was sampled (training). Per-query GPU time (RAG embed + rerank, MeMo memory) is under $0.002 per answer. Results: build RAG $0.31 vs MeMo $7.28 (23x); add one filing $0.012 vs $0.75; 100 answers $1.14 vs $4.88 (closed-book $0.17).
- Outcome classes are exclusive (abstained > contradicts > correct > incomplete); post-update MeMo mh-005 is both judged correct and flagged, so counts as a contradiction (it is a base question, not in the chart's fresh rows).
- Charts follow the dataviz skill: the static charts are dark-theme only (changed 2026-12-03 at the user's request, so the README matches the dark dashboard), drawn on `#191919` with the dashboard's dark-mode tokens; system colors are the dark-mode steps of the reference palette's first three slots (RAG blue `#338ced`, MeMo orange `#e76624`, closed-book aqua `#00a888`), validated all-pairs for CVD; every chart carries value labels and summary.md is the table view. Outcome colors use the status palette with labels. Bars are capped in thickness with rounded data ends (`rrect`, pixel-circular corners computed from the axes transform, so axis limits must be set before drawing). 1800x1012 PNGs, takeaway titles computed from the data, auto-shrunk if too wide. Fonts: Segoe UI, falling back to DejaVu Sans. seaborn is not used by the charts.
- **Dashboard** (`results/dashboard.html`, built 2026-12-03 by `report/dashboard.py` from `report_data.json`, the eval questions, both eval runs' answers and judgments, and the update runs' stage timings): one self-contained 1.0 MB HTML file, no network requests (data embedded as `<script type="application/json">` with `</` escaped; every data string inserted with `textContent`). Sections: hero and KPI tiles; accuracy (with intervals); outcomes (click a segment to filter the explorer); update before/after slopes; update time by stage; cost (API solid, GPU light); per-question latency strip (log scale, click a dot to open the question); MeMo protocol tiles and probe curve; a question explorer (before/after-update toggle, category, outcome pairs incl. "changed by the update", search, deep links `#q=<id>&run=pre|post`) with gold answer and evidence, each system's answer, judge verdicts per fact, contradiction reasons, the v1 hallucination note, RAG's retrieved documents and pages (gold page ±1, new 10-Q; no chunk text) and MeMo's compact Executive-memory trace. Vanilla SVG charts drawn from CSS tokens, light and dark themes (validated dark steps `#338ced`/`#e76624`/`#00a888`), a theme toggle, hover and keyboard tooltips, and a table view on every chart. Checked in headless Chrome: no console errors, all 10 SVGs and 50 questions render, a scripted interaction test (table toggle, chart-to-explorer filter giving 23 MeMo contradictions, outcome-pair counts 19/2/14/15/18 that reconcile with the judgments, run toggle, search, focus tooltip) and no horizontal scroll at 375 px. `tests/test_report.py` covers trace compaction, the gold/new page flags and the script-escape. GitHub shows `.html` as source: open locally or serve with GitHub Pages.
- **Git (2026-12-03):** Phase 4 committed as `1629d3b` on `phase-4-eval`, Phase 5 as `80366ac` on `phase-5-report`; `main` fast-forwarded to `80366ac` (history linear: Phase 1 -> 2 -> 3a -> 3 -> 4 -> 5). The dashboard and the file-handle fixes in `runner.done_keys` / `report.data.load_jsonl` are not yet committed.
- `tests/test_report.py`: outcome precedence, summary events excluded from cost, runner-matching percentiles, two-way GPU pricing, the cost roll-up (shared parse, unsampled energy left empty), the update comparison, probe labelling, money formatting.
- **README** (written 2026-12-03 for engineers and hiring managers reading the repo or a LinkedIn link): verdict and key table first, then systems, results with charts, where each architecture wins, methodology notes (fairness, judge v2 disclosure with before/after counts, spot check, imperfect blinding, near-duplicate filter, MaxP reranking, repeated facts, no sampling control, latency, hallucination scope), the 11 deviations, limitations (incl. cloud-GPU basis: $0.35/h marketplace vs about $1/h hyperscaler on-demand A10G; Qwen licence) and reproduction with measured cost per stage. Paper authors are not named (unverified); the README cites the arXiv id and official repo.

## Roadmap and status

Work one phase at a time and meet its exit criteria before starting the next. Tick items here as they land.

**Phase 1: Foundation and corpus**
- [x] `git init`, scaffold, `pyproject.toml` with the pinned torch index, `uv sync`
- [x] `smoke_gpu.py` passes under the VRAM cap; `smoke_api.py` gets a reply from both Claude models (2026-12-02: 5.2 GiB peak reserved for LoRA fwd+bwd at batch 2 x 512; both models answer text and structured output; Haiku cache read confirmed; API access works)
- [x] `config.py`, `llm.py` with cost ledger, `telemetry.py`, `gpu.py`, with tests (20 passing, incl. GPU cap test)
- [x] Companies chosen by the user; manifest written; excerpts sliced; Docling parse with page map (2026-12-02; `prepare_corpus.py --check` passes; all 9 docs parsed)
- [x] 50 eval and ~12 dev questions drafted, validated, and signed off by the user (2026-12-02: 102 candidates for $2.45; 62 selected in `data/eval_selection.yaml`, 12 dropped with reasons; both files pass `--strict` with all 95 quotes exact; calculated answers recomputed; signed off by the user 2026-12-02)

**Phase 2: System A**
- [x] Chunking, contextualization (cache hits confirmed), LanceDB hybrid index (2026-12-02: 439 chunks, $0.286, cache reads confirmed on every document)
- [x] Retrieve, rerank, answer; all 40 base questions answered end to end (2026-12-02, `rag-answer-20261202-151316`: 40/40 answered, 1 abstention, 0 refusals/truncations/fallbacks, 65 citations all within the pages shown, end-to-end p50 2.57 s / p95 3.91 s, $0.460. Mechanics only: not judged, answers not inspected, nothing tuned on them. The official scored run is Phase 4.)
- [x] Gold-evidence hit rate at 25 and at 5 on the dev set; ingest time and cost in the ledger (100% / 71% vs 79% / 57% without contexts; ingest 110 s, $0.286 in `results/runs/ingest-20261202-143437`)
- [x] `update.py` works on a throwaway test PDF (not the real addendum) (2026-12-02: 19.4 s, $0.0011, scratch table dropped, 10-Q untouched)

**Phase 3: System B**
- [x] Official MeMo prompts read; five-step generation piloted on one document, then run in full (2026-12-02: 14,855 training pairs + 200-pair probe set, $6.06 in total)
- [x] QLoRA training complete, peak VRAM under 14 GB in the log, adapter in `models/` (2026-12-02: 2.44 h, 6.9 GiB peak reserved, 0.32 kWh, `models/memo-lora-v1/adapter/`)
- [x] Probe-set recall clearly above the base model (2026-12-02, v1: figures not stated in the question 28.9% vs 0.3%, token F1 0.59 vs 0.23; but figure memorisation is weak, see the training notes. 2026-12-03: continued to 6 epochs, `memo-lora-v2/epoch-6` reaches 43.6% and is the serving adapter)
- [x] Three-stage protocol answers all 40 base questions (2026-12-03, `memo-answer-20261203-034649`: 40/40 answered, 0 abstentions, 0 failures/refusals/fallbacks, $1.83 ($0.046/question), entity 1.0 / answer 1.9 turns, 7.3 memory sub-questions, 0% I don't know, latency p50 36 s / p95 69 s, memory load 14 s at 7.2 GiB. Mechanics only: answers not inspected or judged, nothing tuned on them.) Update path: built in Phase 4 (`pipelines/memo/update.py`), not yet run

**Phase 4: Evaluation and fresh-document injection**
- [x] `run_eval.py` and `judge.py` produce a complete scored run for both systems and the closed-book baseline (2026-12-03: `eval-pre-20261203-043040`, 150/150 answered, judged at version 2; base correct RAG 33/40, MeMo 16/40, closed-book 2/40)
- [x] Update experiment run on both systems, including the forgetting check (2026-12-03: RAG 34.6 s / $0.0095, MeMo 0.90 h / $0.46; `eval-post-20261203-094702`: fresh correct RAG 0 -> 9, MeMo 0 -> 4; base correct RAG 33 -> 33, MeMo 16 -> 18)
- [x] Judge spot check against 10 hand-graded answers (2026-12-03: the user's blind grades agree with the judge on correct 10/10, hallucinated 10/10 and fact verdicts 18/18; optional 0-1 scores within 0.027 on average, max 0.08)

**Phase 5: Reporting and polish**
- [x] `report.py` regenerates every table and chart from run artifacts in one command (2026-12-03: 8 charts, summary.md, report_data.json; 120 offline tests pass)
- [x] README with findings, the deviations list, limitations, and reproduction steps (2026-12-03; awaiting the user's review)

## Gotchas

- A CPU-only torch can sneak in when a new dependency is added. After any `uv add`, rerun `smoke_gpu.py`.
- Sysmem fallback hides out-of-memory as extreme slowness. If training throughput collapses, check VRAM first.
- Laptops sleep. Bulk API stages and training must resume from disk rather than restart.
- Long Hugging Face cache paths fail until Windows long paths are enabled.
- Judge and wrapper libraries like to send `temperature=0`; on these models that is a 400.
- The fresh addendum must stay out of every index, training file and prompt of the systems under test until the update experiment, or the experiment measures nothing. Drafting the fresh eval questions is the one sanctioned early use. Read the corpus through `load_manifest().docs("base")`; `tests/test_build_eval_set.py` checks that only fresh drafting jobs see the 10-Q.
- Planning estimates, to be replaced by measured values: under about $30 of API spend per full end-to-end pass, and one to three hours for a training run.
