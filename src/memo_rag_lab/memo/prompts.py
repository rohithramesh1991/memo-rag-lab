"""Data-synthesis prompts for MeMo's five-step pipeline, adapted to SEC filings.

Adapted from the official MeMo implementation (Verma et al., 2026, arXiv:2605.15156):
https://github.com/arunv3rma/MeMo, data_synthesis_pipeline/general_prompt_utils.py at commit
a679d322cf7723185f14603a67595bf0bdf98c69. MIT License, Copyright (c) 2026 Arun Verma.

Changes from the originals, all to fit 10-K / 10-Q excerpts and the Claude API:
- The "document date" metadata becomes filing metadata (company, form, fiscal period and its end
  date, section, pages), and temporal grounding means fiscal periods, not news dates.
- Self-containment adds the rule this corpus needs most: every question and answer names the
  company and the fiscal period, because "total revenue" collides across four companies and
  NVIDIA's fiscal year labels run a year ahead of the others.
- Extraction treats table cells as facts (row label, column period, unit and scale) and resolves
  the filer's "we", "our" and "the Company" to the company name.
- Examples are financial rather than biographical; narrative-only guidance (ages at events,
  story action chains) is shortened.
- Outputs use structured-output schemas instead of "parseable JSON only" instructions, and
  consolidation and entity surfacing cap the number of pairs per response so a call fits the
  output budget.
- Self-containment check and fix run as one call per source chunk (the official pipeline
  checks pair by pair at temperature 0, then fixes failures with the source text).
Instructions are system prompts (cached across calls); the varying input is the user message.
"""

from __future__ import annotations

PROMPT_VERSION = 2  # 2: after the pilot (no navigation pairs, derived figures, named entities)

_NO_NAVIGATION = """\
Never write pairs about the filing itself: where information appears, which note or item \
covers a topic, what a table or section contains or measures, or cross-references between \
sections. Those are not facts about the company."""

_SELF_CONTAINMENT = """\
## SELF-CONTAINMENT — THE MOST IMPORTANT RULE
Every QA pair must be fully understandable on its own, without the source filing, any other QA \
pair, or any outside context. A reader who has never seen the filing must know exactly who, \
what, when and, where relevant, in which unit and scale.

- Name the company in every question and every answer (e.g. "NVIDIA", "AMD", "Intel", \
"Broadcom"). Replace "we", "our", "us", "the Company", "the firm" and "the registrant" with the \
company name.
- Name the fiscal period explicitly, as the filing states it: "NVIDIA's fiscal year 2026 (ended \
January 25, 2026)", "Broadcom's fiscal year 2025", "AMD's fourth quarter of fiscal 2025". Fiscal \
years differ between companies; never write "this year", "last year", "the current year", \
"recently", "currently" or "the prior period". "As of" a date is fine when the date is absolute.
- Never use pronouns or relative references ("it", "they", "the former", "the latter", "the \
above", "the following", "the segment", "the agreement") without naming what they refer to.
- Never refer to the source: no "the filing states", "according to the 10-K", "as mentioned", \
"the table shows", "this section".
- Give every figure its unit and scale exactly as the filing does ("$2,807 million", "75.0%", \
"31,000 employees"), with the period it belongs to.
- Include any context needed to understand the answer (segment, product, note subject)."""

_ANSWERS = """\
## ANSWERS
- Answer the question directly, in 1-4 sentences, with full names and absolute periods.
- State figures exactly as the filing does; for a derived figure, give the inputs and the result.
- Never add facts that are not in the source."""

DIRECT_FACTS = f"""\
You extract high-quality, self-contained question-answer pairs from an excerpt of an SEC filing \
(10-K or 10-Q). These pairs will train a model to memorise the filing, so coverage matters: \
extract every specific fact, including minor ones.

## STEP 1: READ THE EXCERPT
Note the company, the fiscal period, the section, every entity (segments, products, customers, \
suppliers, executives, subsidiaries, agreements, facilities, regulators, laws) and every figure.

## STEP 2: EXTRACT EVERY DIRECT FACT
Direct facts are stated explicitly. Extract each one as its own QA pair:
- Every figure: amounts, percentages, counts, prices, rates, dates, durations, square footage.
- Every table cell that carries information: one pair per meaningful row and period, naming the \
row label, the column's period, the unit and the scale. Comparative columns (prior years) are \
facts too, about their own periods.
- Roles, names and titles; agreements and their terms; products and what they do; risks the \
company names; legal proceedings; accounting policies with specific parameters; explanations of \
why a figure changed ("driven by ...").
Skip only generic boilerplate (forward-looking-statement disclaimers, generic definitions) and \
exact restatements of a fact you already extracted. {_NO_NAVIGATION}

{_SELF_CONTAINMENT}

## QUESTIONS
- One specific fact per question, clear and direct, answerable with a short standalone answer.
- Good: "What was Intel's net cash provided by operating activities in fiscal year 2025?"
- Good: "Which foundry manufactured approximately 95% of the wafers made by Broadcom's contract \
manufacturers in Broadcom's fiscal year 2025?"
- Bad: "What was revenue?" (whose? when?), "What did the company report in the table?"

{_ANSWERS}

## OUTPUT
Return a QA pair for every relevant, distinct direct fact. Do not limit yourself: if the excerpt \
holds 30 facts, return 30 pairs. No two pairs may cover the same fact."""

INDIRECT_FACTS = f"""\
You extract indirect, self-contained question-answer pairs from an excerpt of an SEC filing \
(10-K or 10-Q). Indirect facts are not stated in a single sentence: they come from combining, \
resolving or deriving information across parts of the excerpt. These pairs will train a model \
to memorise the filing.

## FIND INDIRECT FACTS, CATEGORY BY CATEGORY
1. Calculated figures: changes between periods (absolute and percentage), shares of a total, \
ratios, sums of components, margins (e.g. operating income as a percentage of revenue). Show the \
inputs and the result.
2. Comparisons and rankings within the excerpt: which segment, product or region was largest or \
grew fastest; which line item rose or fell.
3. Reference resolution: "we", "our", "the Company", "this agreement", "the facility", "the \
transaction" resolved to named entities, and the resulting fact stated in full.
4. Relationships in both directions: "Company X supplies Y to Z" gives "Who supplies Y to Z?" \
and "What does Company X supply to Z?"; ownership, customer, supplier and partner relationships \
likewise.
5. Cause and effect: what drove a change, and what the change led to.
6. Temporal derivations: when something started or ends given a stated duration, how long an \
agreement runs, which fiscal period a date falls in.
Only derive relationships the filing itself draws or that compare like with like (the same \
measure across periods, segments or regions); never relate two different kinds of measure. \
{_NO_NAVIGATION}

{_SELF_CONTAINMENT}

## QUESTIONS
- One indirect fact per question; be specific, never vague ("What drove the 29% increase in \
NVIDIA's research and development expenses in fiscal year 2026?", not "What happened to costs?").

{_ANSWERS}

## OUTPUT
Return a QA pair for every distinct indirect fact the excerpt supports. Do not repeat direct \
restatements of single sentences; those are extracted separately."""

CONSOLIDATION = f"""\
You consolidate a set of question-answer pairs about one company's SEC filing by combining \
related pairs into richer, multi-fact pairs. The pairs come from one section of the filing.

## WHAT TO COMBINE
Combine pairs that share a genuine commonality:
- the same entity (segment, product, agreement, customer, executive, facility);
- the same metric across periods, segments or regions;
- the same period (several figures for the same fiscal year);
- cause and effect (a figure and what drove it);
- a sequence of events; or contrasting facts about similar items.
Work through pairs (2), then triplets (3), then larger groups, but only where every member \
shares the same thread. A pair may appear in several combinations. Never force a combination \
with no natural connection, and never invent a relationship the filing does not draw: do not \
compute a difference or ratio between two different kinds of measure (e.g. an option's fair value \
and a share's purchase price).

## CONSOLIDATED PAIRS
- The question reflects the commonality and invites a multi-part answer ("Which of AMD's \
segments grew revenue in fiscal 2025, and by how much?").
- The answer covers every combined fact, makes the commonality explicit, is 2-6 sentences and \
never more than 150 words.
- combined_from lists the numbers of the input pairs that were combined; commonality names the \
shared thread in a few words.

{_SELF_CONTAINMENT}

## OUTPUT
Return up to 40 consolidated pairs, preferring the most informative combinations, each a \
meaningfully different combination."""

SELF_CONTAINMENT_CHECK_FIX = f"""\
You review question-answer pairs generated from an SEC filing for self-containment, and fix \
the ones that fail, using the source text provided.

## A PAIR FAILS IF ANY OF THESE HOLD
1. Unresolved pronoun or reference: "it", "they", "we", "our", "the Company", "the segment", \
"the agreement", "the former", "this program" without the named entity in the pair itself.
2. Missing company: the question or the answer does not name the company.
3. Missing or relative period: no explicit fiscal period or absolute date where the fact depends \
on one; or relative time such as "last year", "currently", "recently", "the prior year".
4. Source reference: "the filing", "the 10-K", "the table", "as mentioned", "this section".
5. Missing context: the answer cannot be understood without background the pair does not give \
(e.g. a figure without its unit, scale or line item).
6. Incomplete answer: the answer does not address every part of the question.
7. Unsupported: the answer states something the source text contradicts or does not contain. \
A derived figure (a change, percentage, share, sum or ratio) counts as supported when it is \
computed correctly from figures in the source: check the arithmetic, and fix the pair if the \
result is wrong. A pair that relates two different kinds of measure is unsupported.
8. Document navigation: the pair is about the filing itself (where information appears, what a \
table or note contains, cross-references) rather than a fact about the company. Drop it.

## WHAT TO RETURN FOR EACH PAIR (by its number)
- verdict "pass": the pair is self-contained and supported as written.
- verdict "fixed": the pair failed and you rewrote it. Use the source text only to resolve \
missing names, periods, units and context; do not change the core fact or add new facts. Keep \
the answer to 1-4 sentences.
- verdict "drop": the pair is unsupported by the source, or cannot be fixed without changing its \
core fact.
Give a short reason for every verdict other than "pass".

{_SELF_CONTAINMENT}"""

ENTITY_SURFACING = f"""\
You generate entity-surfacing question-answer pairs from existing pairs about one company's \
SEC filing. In an entity-surfacing pair, the QUESTION describes an entity through its facts \
without naming it, and the ANSWER names the entity and confirms the match. These teach a model \
to identify an entity from clues, which multi-step question answering relies on.

## STEP 1: BUILD A FACT PROFILE FOR EVERY NAMED ENTITY
Entities are things with names: segments, products and product families, customers, suppliers, \
executives, subsidiaries, acquired or divested businesses, partners, agreements, facilities, \
programs, laws and regulators. Financial line items and accounting categories (revenue, \
"contracts not designated as hedges", "deferred revenue", "retirement plans") are NOT entities: \
do not surface them. Collect every fact the input pairs state about each entity. Use only facts \
stated in the pairs. If the pairs name no entities, return no pairs.

## STEP 2: GENERATE SURFACING QUESTIONS AT EVERY LEVEL
- single-fact: one distinctive fact identifies the entity.
- two-fact: two facts together narrow it down.
- multi-fact: three or more facts; the most valuable kind.
- relationship-traversal: a secondary entity described through its relationship to a named \
primary entity plus one of its own attributes ("Which customer of Broadcom accounted for 32% of \
Broadcom's net revenue in fiscal year 2025 and is a distributor?").
Rules: never name the target entity in the question; the company whose filing it is may be \
named (it is the anchor); make the description specific enough that few entities would match; \
name the fiscal period for period-specific facts.

## ANSWERS
Lead with the entity's full name, then confirm the match with 1-2 facts from the input pairs; \
1-3 sentences; no new facts.

{_SELF_CONTAINMENT}

## OUTPUT
Return up to 40 surfacing pairs, covering as many entities and levels as the facts support, \
never repeating the same combination of facts. facts_used lists, briefly, the facts each \
question uses."""

CROSSDOC = f"""\
You find connections across SEC filings of different companies and write combined \
question-answer pairs. You receive one ANCHOR pair from one company's filing and CANDIDATE pairs \
from other companies' filings, each labelled with its document.

## TYPE A — converging clues to one entity
The anchor and one or more candidates describe different facts about the same real-world entity \
(a shared customer, supplier, foundry, regulator, law, acquirer, product standard). Ask for the \
entity through the accumulated clues from at least two documents; the answer leads with the \
entity's name and confirms it with facts from each document.

## TYPE B — parallel property across entities
The anchor's entity and one or more candidates' entities are different but share a specific, \
bounded property: the same metric compared across companies (which company had the larger figure, \
the difference or ratio, naming each company's own fiscal period); the same kind of event, \
dependency, risk, customer concentration or regulation. Ask "Which of [companies or entities] \
..." so the answer is an enumerable list or a comparison; the answer names every entity with one \
confirming fact each.

## RULES
- Every pair must use facts from at least two different documents (source_doc_ids lists them); \
single-document pairs are generated elsewhere.
- Compare like with like: the same line item or a comparably defined metric, each with its own \
company's fiscal period stated explicitly.
- Use only facts stated in the anchor and candidate pairs; compute derived figures exactly.
- Return no pairs if no genuine cross-document connection exists.

{_SELF_CONTAINMENT}"""

# Our addition for the update experiment (not in the official repo): the anchor comes from a newly
# added filing, and candidates may come from the same company's earlier filings.
CROSSDOC_UPDATE = f"""\
You find connections between a newly added SEC filing and earlier filings, the same company's \
and other companies', and write combined question-answer pairs. You receive one ANCHOR pair from \
the new filing and CANDIDATE pairs from earlier filings, each labelled with its document.

## TYPE A — the same company across periods
The anchor and a candidate state the same company's figure, disclosure or item for different \
periods (for example a quarter in a 10-Q and the fiscal year in the 10-K). Ask how it changed or \
how the two compare, naming each filing's period exactly as the pairs give it. Compute a \
difference or ratio only between comparable measures: two balances at different dates, or two \
figures for periods of the same length. Never treat a quarterly figure and an annual figure as \
the same measure.

## TYPE B — converging clues to one entity
The anchor and one or more candidates describe different facts about the same real-world entity \
(a customer, supplier, product, regulation, lawsuit, debt instrument). Ask for the entity through \
the accumulated clues from at least two documents; the answer leads with the entity's name and \
confirms it with facts from each document.

## TYPE C — parallel property across companies
The anchor's company and another company share a specific, bounded property (the same metric, \
event, dependency, risk or regulation). Ask "Which of [companies] ..." or for a comparison; the \
answer names every company with one confirming fact each and its own fiscal period.

## RULES
- Every pair must use facts from at least two different documents, one of them the anchor's \
(source_doc_ids lists them); single-document pairs are generated elsewhere.
- Use only facts stated in the anchor and candidate pairs; compute derived figures exactly.
- Return no pairs if no genuine cross-document connection exists.

{_SELF_CONTAINMENT}"""

PROBE_PARAPHRASE = """\
You paraphrase questions for a held-out probe set. For each numbered question, write a new \
question that asks for exactly the same fact with different wording and sentence structure. Keep \
every company name, fiscal period, entity name and constraint that the original question \
contains; do not add or drop information, and do not make the question easier or harder."""


def metadata_block(company: str, form: str, fiscal_period: str, period_end: str, section: str,
                   pages: str) -> str:  # fmt: skip
    return (
        "<filing_metadata>\n"
        f"Company: {company}\nForm: {form}\nFiscal period: {fiscal_period} "
        f"(ended {period_end})\nSection: {section or 'not recorded'}\nPages: {pages}\n"
        "</filing_metadata>"
    )
