# memo-rag-lab: is RAG obsolete?

[![Interactive dashboard: hybrid RAG answered 33 of 40 base questions correctly, MeMo 16](docs/dashboard-preview.png)](https://rohithramesh1991.github.io/memo-rag-lab/)

**[Open the live dashboard](https://rohithramesh1991.github.io/memo-rag-lab/)** to explore every
chart and compare both systems' answers question by question.

MeMo ("Memory as a Model", [arXiv:2605.15156](https://arxiv.org/abs/2605.15156)) answers
questions without a retrieval index: a small language model is fine-tuned to *be* the corpus,
and a larger model queries it in a structured multi-turn protocol. The paper does not claim RAG
is obsolete; that is the question this repository asks. It puts MeMo next to a
production-style hybrid RAG pipeline on the same documents, the same questions and the same
answering model, and measures what a practising engineer would ask about: accuracy,
hallucination, cost, latency, and how fast each system absorbs a new document.

**Short answer: not at this scale.** On 231 pages of 2025-26 SEC 10-K filings from NVIDIA, AMD,
Intel and Broadcom, a consumer-GPU MeMo variant (Qwen2.5-3B, QLoRA) answered 16 of 40 questions
correctly against RAG's 33, contradicted the filings in 23 of its answers against RAG's 0, cost
23 times as much to build and 4.3 times as much per answer, took 15 times as long to answer, and
took 54 minutes instead of 35 seconds to learn a new filing. Its smallest gap was on multi-hop
questions, the place where RAG's fixed five-chunk context is weakest.

![RAG answered 33 of 40 base questions correctly, MeMo 16](results/charts/accuracy_by_category.png)

| 40 base questions unless noted | Hybrid RAG | MeMo | Closed-book Sonnet |
|---|---|---|---|
| Correct (score of 0.7 or more) | **82.5%** [70-92.5] | 40% [25-55] | 5% [0-12.5] |
| Single-hop / multi-hop correct | 100% / 65% | 30% / 50% | 5% / 5% |
| Answer contradicts the filing | **0%** | 57.5% | 2.5% |
| Abstained ("not found") | 2.5% | 0% | 92.5% |
| 10 new-filing questions correct, after the update | **9 of 10** | 4 of 10 | not run |
| Time to add one 11-page filing | **35 s** | 54 min | - |
| Cost to build (API + GPU at $0.35/h) | **$0.31** | $7.28 | - |
| Cost per 100 answers | **$1.14** | $4.88 | $0.17 |
| Median / p95 time per answer | **2.5 s** / 5.9 s | 38 s / 78 s | 1.3 s / 3.4 s |

Brackets: 95% bootstrap intervals over questions. With 20 questions per category, gaps of a
few points are noise. Every number here is regenerated from saved run artifacts by
`eval/report.py`; the full tables are in [results/summary.md](results/summary.md).

**Interactive version:** the [live dashboard](https://rohithramesh1991.github.io/memo-rag-lab/) has every chart with
hover details and a table view, plus a question explorer that puts RAG's and MeMo's answers to
each question side by side with the gold answer and evidence, the judge's verdicts, the pages RAG
retrieved and MeMo's full Executive-memory conversation, before and after the update. It is one
self-contained file, [results/dashboard.html](results/dashboard.html), that loads nothing from the
network; GitHub Pages serves it from this repository (GitHub itself shows `.html` files as source).

## What was compared

**Corpus.** Eight excerpts (business and risk factors; MD&A and financial notes) from the
latest 10-Ks of NVIDIA (FY2026, ended 2026-01-25), AMD, Intel and Broadcom (FY2025): 231 pages,
table-heavy and numeric. A ninth excerpt, 11 pages of NVIDIA's 10-Q for Q2 FY2027, was held out
of every index, training file and prompt until the update experiment. Recent filings were chosen
so the API models would not already know them, and the closed-book baseline confirms they do not:
Sonnet abstained on 47 of 50 questions.

**Questions.** 50 reported questions (20 single-hop, 20 multi-hop across sections or companies,
10 answerable only from the 10-Q) and 12 dev questions used for tuning. Sonnet drafted 102
candidates from the parsed text; a validator checked that every evidence quote appears verbatim
in the corpus (all 95 do), calculated answers were recomputed by hand, and the author reviewed
and signed off the final set. Each question names its company and fiscal period, because
NVIDIA's fiscal-year label runs a year ahead of the others.

**System A, hybrid RAG** ([pipelines/rag](pipelines/rag), [src/memo_rag_lab/rag](src/memo_rag_lab/rag)):

```mermaid
flowchart LR
  P[PDF] -->|Docling, tables as markdown| C[Structure-aware chunks<br/>600-800 tokens]
  C -->|Haiku 5.5, document cached| X[50-100 token context per chunk]
  X --> I[(LanceDB<br/>bge-m3 vectors + BM25)]
  Q[Question] --> H[Hybrid search, RRF top 25]
  I --> H --> R[bge-reranker-large, top 5] --> A[Sonnet 5.5 answer<br/>with page citations]
```

Contextual retrieval (Anthropic's recipe: a short Haiku-written context prepended to each chunk,
with the whole document as a cached prompt prefix) raised gold-evidence recall on the 9 base dev
questions from 79% to 100% in the top 25 and from 57% to 71% in the top 5. The answerer sees only the five
chunks, cites `[doc_id p.N]`, and says "not found in the provided documents" when they do not
contain the answer.

**System B, MeMo** ([pipelines/memo](pipelines/memo), [src/memo_rag_lab/memo](src/memo_rag_lab/memo)):

```mermaid
flowchart LR
  C[Same chunks] -->|Haiku 5.5: facts, consolidation,<br/>self-containment, entities| D[14,855 QA pairs]
  C -->|Sonnet 5.5: cross-document pairs| D
  D -->|QLoRA, 6 epochs, RTX 3080 Ti| M[Qwen2.5-3B + LoRA<br/>the memory model]
  Q[Question] --> E[Sonnet 5.5 Executive]
  E <-->|sub-questions / answers<br/>grounding, entity, answer stages| M
  E --> A[Final answer]
```

The data pipeline and the Executive protocol follow the official code
([arunv3rma/MeMo](https://github.com/arunv3rma/MeMo), MIT, read at commit `a679d32`), with the
prompts adapted for 10-K questions and attributed. The Executive never sees a document: it asks
the memory model sub-questions over up to 1 grounding, 7 entity and 8 answer turns, then writes
the final answer with the same model, effort, output schema and abstention text as the RAG
answerer.

**Baseline.** Closed-book Sonnet 5.5 under the same rules, to measure what the model already
knows.

**Judge.** Sonnet 5.5 through [DeepEval](https://github.com/confident-ai/deepeval), blind to
the system (RAG's citations are stripped): G-Eval correctness against the gold answer with fixed
steps, a hallucination check against the gold evidence, a per-fact recall judge, RAG
faithfulness to its retrieved chunks, and a deterministic numeric match as a cross-check. A
blind hand-grade of 10 answers agreed with the judge on every verdict (below).

## Results

### How the answers fail

![MeMo contradicted the filing in 23 of 40 base answers, RAG in 0](results/charts/outcomes.png)

The two systems fail in opposite ways. When RAG misses, it is mostly because a fact did not make
the five-chunk cut, and it says so: five of its seven misses give one figure and state that the
other is not in the excerpts, one is a full abstention, and one (mh-011) computed a difference
from AMD's own rounded "$8.1 billion" and earned half credit. MeMo never abstained. The 3B memory model never replied
with a bare "I don't know" (0 of 391 replies), so the protocol's dead-end rules never fired, and
when it recalled a figure wrongly the Executive had no way to tell. On the dev set the memory
model gave a different figure for each rewording of the same question and the Executive took the
one that recurred, which was often a repeated error. For financial figures, a confident wrong
number is worse than "not found".

### Adding a new filing

![After the update RAG answered 9 of 10 new-filing questions, MeMo 4](results/charts/update_experiment.png)

![Adding one 11-page filing took RAG 35 s and MeMo 54 minutes](results/charts/update_agility.png)

Both systems re-parsed NVIDIA's 10-Q from the PDF. RAG chunked, contextualized and appended it
to a copy of its index in 35 s for $0.0095 of API calls. MeMo synthesized 1,036 QA pairs from it, mixed
in twice as many replayed old pairs, and continued training its adapter for 49 minutes ($0.46 API
plus 0.11 kWh). Before the update RAG abstained on all ten fresh questions while MeMo answered
nine and contradicted the filing in all nine; after it, RAG answered nine correctly and MeMo four.

Neither update was free on the old questions:

- **RAG** got a different top 5 on 8 of the 40 base questions, and 5 of them now included a
  10-Q chunk. In one (mh-001) the new chunk pushed the 10-K's cash-flow statement out, and the
  answer fell back on a nearby buyback figure. RAG's base score was unchanged overall (33 → 33).
- **MeMo** held its base score (16 → 18, within run-to-run noise). The probes show a shift
  underneath: recall on single-fact pairs fell from 57% to 41% while cross-document pairs rose
  from 27% to 35%.

### Cost and latency

![MeMo cost 23x as much to build and 4.3x as much per answer](results/charts/cost.png)

![MeMo takes 38 s to answer (median), RAG 2.5 s](results/charts/latency.png)

RAG's build cost is $0.29 of Haiku contexts plus about four minutes of GPU time, mostly the
Docling parse that both systems share. MeMo's is $5.53 of data
synthesis (Haiku for steps 1-4, Sonnet for cross-document pairs) plus 4.9 GPU-hours of training.
Local GPU time is priced at a $0.35/h cloud rate (a marketplace price for this class of card; an
on-demand A10G at a large cloud provider has historically cost closer to $1/h) and, where power
was sampled, at a UK electricity rate of $0.33/kWh: MeMo's training drew 0.65 kWh, about $0.21.
Per answer, MeMo costs more because the Executive runs a 5-call conversation (2.0 answer turns
and 7.8 memory sub-questions on average) where RAG makes one call. The whole project, including
the eval set, both systems, every run, the judge and all development, spent $23.82 in API calls.

### Inside the memory model

![The 3B memory model recalled 44% of figures on reworded questions after 6 epochs](results/charts/memo_probe.png)

The probe set is 200 held-out training pairs reworded by Haiku. It counts only figures the
question does not state, because most gold figures appear in the question and any answer can
echo them (at epoch 3 the naive figure recall was 56% for the adapter and 31% for the base
model, which mostly said it had no access). By that measure the adapter recalled 29% of unstated figures after
3 epochs and 44% after 6, against 0.3% for the base model, and only 61% even on the exact
trained wording. It learned the form of each answer (company, period, phrasing) far faster than
the figures. More epochs might have helped further; recall was still rising.

![MeMo used 2.0 answer turns and 7.8 memory questions per answer](results/charts/memo_turns.png)

## Where each architecture wins

- **RAG wins every dimension measured here**: accuracy, contradiction rate, abstention
  behaviour, cost, latency and update speed. It also cites pages, so every answer can be
  checked.
- **RAG's weak spot is multi-hop**: 65% correct, against 100% on single-hop. All its top-5
  misses on the dev set were cross-company questions where two companies' facts compete for
  five slots, and new documents add to that competition (mh-001 above).
- **MeMo's closest result is there too** (50% before the update, 60% after, intervals
  overlapping RAG's). Facts compressed into weights do not compete for a context budget, and
  the cross-document training pairs gave the memory model pre-assembled comparisons. That is
  the case the paper argues for, at a scale this repository does not reach: a 14B model fully
  fine-tuned on about a million pairs, against 3B with LoRA on 15 thousand here.
- **Closed-book is not an option** for recent filings: the model does not know them, and it
  correctly declined to guess.

So RAG is not obsolete. On a small, numeric, frequently updated corpus it is better on every
axis measured. Whether a larger memory model closes the multi-hop gap is an open question that
this setup cannot answer.

## Methodology notes

Things a careful reader should know, in the order they matter:

1. **Fairness.** Both systems answer with Sonnet 5.5 at the same effort, the same output schema,
   the same no-outside-knowledge rule and the same abstention text. Prompts, retrieval settings,
   epochs and serving choices were tuned on the 12 dev questions and the probe set only. The 50
   eval questions were run once for the record and not iterated on.
2. **The judge was corrected once, after the first eval judgments were reviewed.** DeepEval's
   hallucination prompt counted "this figure is not in the excerpts" as a contradiction of
   evidence containing the figure, so all five RAG answers it flagged were partial abstentions.
   Version 2 adds one sentence to that prompt: saying a fact is unavailable is not a
   contradiction. It was applied to every system's saved answers, and no system was changed.
   Flags went from 5 to 0 for RAG, 32 to 32 for MeMo and 1 to 1 for closed-book. The first
   verdicts are kept beside the new ones in the judgment files.
3. **Judge spot check.** The author graded 10 answers blind: the five partial abstentions, a
   MeMo answer with an invented job title, RAG's mh-001 after the update, and three answers drawn
   at random. Agreement with the judge was 10/10 on correct, 10/10 on contradiction and 18/18 on
   per-fact verdicts, with 0-1 scores within 0.03 on average. Ten answers is a sanity check, not
   a measured error rate. The sheet stated the version-2 rule, so it confirms the judge applies
   the defined metric as a person would; it does not test which definition is right.
4. **Blinding is imperfect.** Citations are stripped, but wording can still hint at the system:
   RAG says "not in the provided excerpts", and MeMo's Executive sometimes mentions "retrieved
   answers".
5. **Near-duplicates of eval questions were removed from MeMo's training data**: 157 pairs with
   cosine similarity of 0.90 or more to an eval or dev question (bge-m3), some word-for-word,
   because Haiku and the Sonnet question drafter phrase the same fact the same way. For 128 of
   the 148 checked, the figures survive in other kept pairs; the rest were mostly pre-computed
   combinations that mirror multi-hop answers, so MeMo has to compose those answers as RAG does.
   The update filter dropped 37 more, 33 of them touching six fresh questions. Without this
   filter MeMo would partly be tested on its training questions.
6. **The reranker reads 512 tokens per pair**, less than a chunk plus its context. Instead of
   truncating (which hides the table rows at the end of long chunks), each chunk is scored as
   overlapping windows that each carry the chunk's context, and keeps its best window's score
   (MaxP).
7. **Facts repeat across a 10-K** (MD&A, notes, statements). Citation accuracy is therefore
   judged as "the cited page supports the claim", never "matches the gold page", and the
   quote-based retrieval hit rates are lower bounds.
8. **Single runs, no sampling control.** Claude 5.5 models reject temperature settings, so an
   unchanged system moves a question or two between runs. Per-question changes between the pre-
   and post-update runs are not individually meaningful.
9. **Latency.** p95 over 50 questions is the third-highest value and coarse. Cold start (16-26 s
   to load RAG's models, 11-12 s for the merged memory model) is reported separately.
10. **Hallucination scope.** The metric checks answers against the required facts' evidence;
    a wrong claim elsewhere in an answer counts only if it contradicts that evidence. The
    per-fact "incorrect" count is the cross-check.

## Deviations from the MeMo paper

This is a consumer-GPU variant, not a reproduction:

1. QLoRA on a 3B model, where the paper's headline results fully fine-tune 14B and report LoRA
   as clearly worse.
2. Claude models generate the training data and act as Executive (paper: Qwen2.5-32B).
3. Executive temperatures cannot be set on Claude 5.5 models.
4. A corpus of 231 pages and 15 thousand training pairs, against thousands of documents and
   around a million pairs.
5. Rubric metrics judged by Sonnet, against the paper's binary accuracy judged by Gemini.
6. Updates by continued training with replay, against the paper's train-and-merge experiment.
   The update's cross-document step pairs the new filing with every base document including the
   same company's 10-K, with a prompt of our own.
7. Data synthesis cannot set temperature (paper: 1.1 for generation, 0.0 for the check);
   consolidation and entity surfacing run per section group with capped outputs; the
   self-containment check and fix are one call per source chunk.
8. Cross-document synthesis samples a capped number of anchors per document and picks
   candidates by embedding similarity from other companies, instead of comparing every pair
   within evidence groups built from the benchmark questions (which would leak the eval set).
9. Executive prompts adapted to 10-K questions (sub-questions name the company and period,
   calculations ask for their inputs, single-source figures must be corroborated); unused
   paraphrase requests dropped; structured outputs; the final answer may not use outside
   knowledge (official code: allowed if separated), so both systems answer under the same rules.
10. The memory model runs in-process through transformers, with the LoRA merged into a
    dequantised bf16 base (paper: vLLM, which does not run on native Windows). Merging gave the
    same probe accuracy at 2.5 times the speed.
11. Sub-questions go to the memory model as bare questions, as it was trained, not in the
    official "answer only if highly confident, else say I don't know, strict JSON" wrapper. On
    the probe set the 3B model never produced the JSON, prefixed "I don't know." to answers it
    then gave anyway, and recalled fewer figures (40% against 46%).

## Limitations

- **Small.** 50 questions and one sector: intervals are wide, and the result may not hold for
  prose-heavy corpora or for corpora large enough that retrieval itself becomes the bottleneck.
- **MeMo at small scale.** A 3B LoRA adapter is a weak memory model; the results say little
  about the paper's 14B full fine-tune.
- **LLM-made benchmark.** Questions were drafted by Sonnet (then validated, recomputed and
  signed off by hand) and judged by Sonnet, the same model family that answers. Self-preference
  would favour neither system specifically, since both answer with Sonnet.
- **One update.** The update experiment adds a single 11-page filing; repeated updates could
  compound MeMo's forgetting or RAG's retrieval interference.
- **Cost basis.** GPU time is priced at a user-supplied marketplace rate and a UK electricity
  tariff; at hyperscaler on-demand prices MeMo's build would cost roughly $10-12 instead of
  $7.28. API prices are Claude 5.5 list prices on 2026-12-02.
- **Licence.** `Qwen2.5-3B-Instruct` is under the non-commercial Qwen Research licence;
  `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0) is a config-level swap.

## Reproduce it

**Needs:** Windows 11 (native PowerShell, not WSL2) with an NVIDIA GPU of 16 GB (code caps use
at 13.5 GB; training peaks at 7 GiB reserved), [uv](https://docs.astral.sh/uv/), and an
Anthropic API key. Linux should work but is untested. In NVIDIA Control Panel, set "CUDA - Sysmem
Fallback Policy" to "Prefer No Sysmem Fallback" for the project's `python.exe`, or an
out-of-memory silently becomes a very slow run.

```powershell
uv python install 3.12
uv sync                                   # torch from the CUDA 13.2 index (pinned in pyproject)
copy .env.example .env                    # add ANTHROPIC_API_KEY
uv run python scripts/smoke_gpu.py        # 4-bit load, LoRA forward/backward, peak VRAM
uv run python scripts/smoke_api.py        # both Claude models, structured output, cache hit
```

PDFs are not redistributed. Download the five filings listed in
[data/corpus_manifest.yaml](data/corpus_manifest.yaml) (each entry has its EDGAR URL and the
SHA-256 of the file used) into `data/raw_pdfs/` and `data/fresh_pdfs/`, then run the stages in
order. Every stage that costs money or hours has a `--dry-run` that prints the plan and an
estimate first.

| Stage | Command | Measured |
|---|---|---|
| Slice and parse | `scripts/prepare_corpus.py`, `scripts/parse_corpus.py` | 4 min GPU |
| Eval set | `eval/build_eval_set.py`, `eval/validate_eval_set.py`, `--finalize` | $2.45 (the committed set can be reused) |
| RAG index | `pipelines/rag/ingest.py` | 110 s, $0.29 |
| MeMo data | `pipelines/memo/1_generate_qa.py` (then `--crossdoc`, `--assemble`) | 50 min, $5.53 |
| MeMo training | `pipelines/memo/2_train_lora.py` (then `--continue-from memo-lora-v1 --epochs 6 --run-id memo-lora-v2`) | 4.9 h, 0.65 kWh |
| Pre-update eval | `eval/run_eval.py --systems rag memo closed_book`, then `eval/judge.py --run <id>` | $3.02 + $2.66 judge |
| Updates | `pipelines/rag/update.py --doc-id nvda-10q-fy2027q2 --table chunks_updated --copy-from chunks`, `pipelines/memo/update.py` | 35 s / 54 min, $0.47 |
| Post-update eval | `eval/run_eval.py --phase post --systems rag memo`, then `eval/judge.py --run <id>` | $2.92 + $2.69 judge |
| Report and dashboard | `eval/report.py` | seconds, no API |

All commands run as `uv run python <path>`. Model IDs, paths and hyperparameters are in
[configs/default.yaml](configs/default.yaml), prices in [configs/pricing.yaml](configs/pricing.yaml),
and the runs behind each reported number under `report:` in the config. `uv run pytest` runs 123
offline tests (3 more need the GPU).

## Repository layout

```
configs/      default.yaml (models, paths, hyperparameters, report runs), pricing.yaml
data/         corpus manifest, eval and dev questions, eval selection (PDFs and parsed text are not committed)
src/memo_rag_lab/
  rag/        contextualize, index, retrieve, answer
  memo/       data synthesis, QLoRA training, memory model serving, Executive protocol, update
  evaluation/ systems, runner, judge, numeric match, bootstrap statistics
  report/     report data, charts, summary.md, the interactive dashboard
  llm.py      the only Anthropic SDK caller: usage and cost per request
pipelines/    rag/ and memo/ entry points
eval/         eval-set building, run_eval, judge, baselines, spotcheck, report
results/      dashboard.html, summary.md, charts/, runs/<run_id>/ (answers, judgments, telemetry), judge_spotcheck/
```

## Credits

MeMo: "Memory as a Model", arXiv:2605.15156, and the official code at
[github.com/arunv3rma/MeMo](https://github.com/arunv3rma/MeMo) (MIT), whose data-synthesis and
evaluation prompts are adapted here with attribution. Contextual retrieval follows Anthropic's
published recipe. Models: Claude Sonnet 5.5 and Haiku 5.5 (Anthropic), Qwen2.5-3B-Instruct
(Alibaba, Qwen Research licence), BAAI bge-m3 and bge-reranker-large. Tools: Docling, LanceDB,
Hugging Face TRL and PEFT, DeepEval.
