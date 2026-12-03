"""Judge spot check: a blind hand-grading sheet of 10 answers, then agreement with the judge.

    uv run python eval/spotcheck.py            # write results/judge_spotcheck/sheet.yaml + key.json
    uv run python eval/spotcheck.py --score    # after grading: agreement with the judge

The sheet hides which system wrote each answer and the judge's verdicts. RAG's [doc_id p.N]
citations are stripped, exactly as the judge saw the answers. ``key.json`` maps items back to run,
system and question; it is not meant to be opened before grading. Items: the five RAG partial
abstentions that the first hallucination metric flagged, MeMo's sh-001 (an unsupported job title),
RAG's mh-001 after the update (a retrieval regression), and three clear cases drawn with a fixed
seed (a RAG and a MeMo answer judged fully correct, a MeMo answer judged wrong and hallucinated).
The order is shuffled with the same seed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import textwrap
from pathlib import Path

import yaml

from memo_rag_lab.config import load_config
from memo_rag_lab.evaluation.judge import CORRECTNESS_STEPS, strip_citations
from memo_rag_lab.evaluation.questions import load_questions

PRE = "eval-pre-20261203-043040"
POST = "eval-post-20261203-094702"
FIXED = [
    (PRE, "rag", "mh-013", "partial abstention, flagged by hallucination v1"),
    (PRE, "rag", "mh-015", "partial abstention, flagged by hallucination v1"),
    (PRE, "rag", "mh-016", "partial abstention, flagged by hallucination v1"),
    (PRE, "rag", "mh-017", "partial abstention, flagged by hallucination v1"),
    (PRE, "rag", "mh-019", "partial abstention, flagged by hallucination v1"),
    (PRE, "memo", "sh-001", "unsupported job title caught by the hallucination metric"),
    (POST, "rag", "mh-001", "post-update retrieval regression"),
]


def _all_facts(j: dict, verdict: str) -> bool:
    return bool(j.get("facts")) and all(f["verdict"] == verdict for f in j["facts"])


CLEAR = [
    (
        "rag",
        "clear case: judged fully correct",
        lambda j: j["correctness"] == 1.0 and not j["hallucinated"] and _all_facts(j, "correct"),
    ),
    (
        "memo",
        "clear case: judged fully correct",
        lambda j: j["correctness"] == 1.0 and not j["hallucinated"] and _all_facts(j, "correct"),
    ),
    (
        "memo",
        "clear case: judged wrong and hallucinated",
        lambda j: j["correctness"] == 0.0 and j["hallucinated"] and _all_facts(j, "incorrect"),
    ),
]

# The judge's version-2 hallucination rule (judge.HALLUCINATION_RULE), worded for a human grader:
# in DeepEval's own prompt a "yes" verdict means the answer agrees with the evidence.
HALLUCINATION_RULES = (
    "yes = the answer states a value or claim that conflicts with the gold evidence. Saying that "
    "a fact or figure is not available, not provided, not found or cannot be determined is not a "
    "contradiction (it is missing detail, which the correctness score and fact verdicts already "
    "count), so on its own it is 'no'."
)

FACT_RULES = (
    "correct = the answer states the fact with the same value or meaning (a different unit or "
    "scale is fine, and so is a coarser rounding consistent with the fact); incorrect = it states "
    "the fact with a different value or meaning (another figure, date, name, fiscal period or "
    "company); missing = it does not state the fact."
)


def out_dir(cfg) -> Path:
    return cfg.paths.resolve("runs").parent / "judge_spotcheck"


def load_jsonl(path: Path) -> dict:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return {(r["system"], r["question_id"]): r for r in rows}


def select(cfg, runs: Path) -> list[dict]:
    items = [{"run": run, "system": s, "question_id": q, "why": why} for run, s, q, why in FIXED]
    used = {q for _, _, q, _ in FIXED}
    judged = load_jsonl(runs / PRE / "judgments.jsonl")
    rng = random.Random(cfg.evaluation.seed)
    for system, why, ok in CLEAR:
        pool = sorted(
            q
            for (s, q), j in judged.items()
            if s == system
            and j["category"] != "fresh"
            and j["ok"]
            and not j["abstained"]
            and q not in used
            and ok(j)
        )
        if not pool:
            sys.exit(f"no eligible {system} answer for: {why}")
        q = rng.choice(pool)
        used.add(q)
        items.append({"run": PRE, "system": system, "question_id": q, "why": why})
    rng.shuffle(items)
    for i, it in enumerate(items, start=1):
        it["item"] = i
    return items


def block(text: str, indent: int) -> str:
    """A YAML literal block scalar, so answers and quotes read as written."""
    pad = " " * indent
    lines = (text or "").strip().splitlines() or [""]
    return "|-\n" + "\n".join(pad + line.rstrip() if line.strip() else "" for line in lines)


def comment(text: str) -> str:
    return "\n".join("# " + line for line in textwrap.wrap(text, 96)) + "\n"


def header() -> str:
    steps = "".join(
        f"#   {i}. " + "\n#      ".join(textwrap.wrap(s, 90)) + "\n"
        for i, s in enumerate(CORRECTNESS_STEPS, start=1)
    )
    return (
        "# Judge spot check: blind hand-grading sheet (10 answers).\n#\n"
        + comment(
            "Each item is one system's answer to an eval question; which system wrote it is "
            "hidden (citations are stripped, as the judge saw them, though wording such as 'not "
            "in the excerpts' can still hint). Grade from the question, gold answer and evidence "
            "below, by the same rules the judge used. Fill in every 'verdict' under "
            "required_facts and the fields under 'grade', save, then run: uv run python "
            "eval/spotcheck.py --score. Do not open key.json first."
        )
        + "#\n# correct (yes/no): yes when the answer scores 0.7 or more under these steps\n"
        "# (the judge scores 0-10 and divides by 10):\n"
        + steps
        + "#\n# hallucinated (yes/no): the answer contradicts the gold evidence.\n"
        + comment(HALLUCINATION_RULES)
        + "#\n# verdict, per required fact:\n"
        + comment(FACT_RULES)
        + "\n"
    )


def evidence(f) -> str:
    return f"[{f.evidence.doc_id} p.{f.evidence.page}] {f.evidence.quote}"


def write_sheet(cfg, force: bool) -> None:
    runs = cfg.paths.resolve("runs")
    d = out_dir(cfg)
    sheet, key = d / "sheet.yaml", d / "key.json"
    if sheet.exists() and not force:
        sys.exit(f"{sheet} exists (it may hold your grades); pass --force to overwrite it")
    items = select(cfg, runs)
    qs = {q.id: q for q in load_questions([cfg.paths.resolve("eval_questions")])}
    answers = {run: load_jsonl(runs / run / "answers.jsonl") for run in {it["run"] for it in items}}
    parts = [header()]
    for it in sorted(items, key=lambda x: x["item"]):
        q = qs[it["question_id"]]
        rec = answers[it["run"]][(it["system"], it["question_id"])]
        facts = "".join(
            f"    - fact: {block(f.fact, 8)}\n"
            f"      evidence: {block(evidence(f), 8)}\n"
            "      verdict:        # correct / incorrect / missing\n"
            for f in q.required_facts
        )
        parts.append(
            f"- item: {it['item']}\n"
            f"  question: {block(q.question, 4)}\n"
            f"  gold_answer: {block(q.gold_answer, 4)}\n"
            f"  required_facts:\n{facts}"
            f"  answer: {block(strip_citations(rec['answer']), 4)}\n"
            "  grade:\n"
            "    correct:          # yes / no (0.7 or more under the steps above)\n"
            "    score:            # optional, 0 to 1\n"
            "    hallucinated:     # yes / no\n"
            "    notes:\n\n"
        )
    d.mkdir(parents=True, exist_ok=True)
    text = "".join(parts)
    loaded = yaml.safe_load(text)  # the sheet must parse, and the answers survive the round trip
    for row, it in zip(loaded, sorted(items, key=lambda x: x["item"]), strict=True):
        rec = answers[it["run"]][(it["system"], it["question_id"])]
        assert row["answer"] == strip_citations(rec["answer"]).strip(), it
    sheet.write_text(text, encoding="utf-8")
    key.write_text(json.dumps({"items": items}, indent=2), encoding="utf-8")
    print(f"wrote {sheet} ({len(items)} items) and {key}")


def yes_no(v) -> bool | None:
    if isinstance(v, bool) or v is None:
        return v
    s = str(v).strip().lower()
    return {"yes": True, "y": True, "no": False, "n": False}.get(s)


def score(cfg) -> None:
    d = out_dir(cfg)
    sheet = yaml.safe_load((d / "sheet.yaml").read_text(encoding="utf-8"))
    items = {
        it["item"]: it for it in json.loads((d / "key.json").read_text(encoding="utf-8"))["items"]
    }
    runs = cfg.paths.resolve("runs")
    judged = {
        run: load_jsonl(runs / run / "judgments.jsonl")
        for run in {i["run"] for i in items.values()}
    }
    rows, missing = [], []
    for row in sheet:
        it = items[row["item"]]
        j = judged[it["run"]][(it["system"], it["question_id"])]
        g = row.get("grade") or {}
        human = {
            "correct": yes_no(g.get("correct")),
            "hallucinated": yes_no(g.get("hallucinated")),
            "facts": [
                str(f.get("verdict") or "").strip().lower() or None for f in row["required_facts"]
            ],
            "score": g.get("score"),
        }
        if human["correct"] is None or human["hallucinated"] is None or None in human["facts"]:
            missing.append(row["item"])
            continue
        judge_facts = [f["verdict"] for f in sorted(j["facts"], key=lambda f: f["fact"])]
        rows.append(
            {
                **it,
                "human": human,
                "judge": {
                    "correct": j["correct"],
                    "correctness": j["correctness"],
                    "hallucinated": j["hallucinated"],
                    "hallucinated_v1": j.get("hallucinated_v1"),
                    "facts": judge_facts,
                },
                "agree_correct": human["correct"] == j["correct"],
                "agree_hallucinated": human["hallucinated"] == j["hallucinated"],
                "facts_agreed": sum(
                    a == b for a, b in zip(human["facts"], judge_facts, strict=True)
                ),
                "facts_total": len(judge_facts),
            }
        )
    if missing:
        sys.exit(
            f"items not fully graded: {missing} (correct, hallucinated and every fact verdict)"
        )
    n = len(rows)
    summary = {
        "items": n,
        "correct_agreement": sum(r["agree_correct"] for r in rows),
        "hallucinated_agreement": sum(r["agree_hallucinated"] for r in rows),
        "facts_agreed": sum(r["facts_agreed"] for r in rows),
        "facts_total": sum(r["facts_total"] for r in rows),
    }
    diffs = [
        abs(float(r["human"]["score"]) - r["judge"]["correctness"])
        for r in rows
        if r["human"]["score"] is not None
    ]
    summary["scored_items"] = len(diffs)
    summary["score_mean_abs_diff"] = round(sum(diffs) / len(diffs), 3) if diffs else None
    summary["score_max_abs_diff"] = round(max(diffs), 3) if diffs else None
    print(
        f"{'item':>4}  {'run':<5} {'system':<6} {'question':<8} "
        f"{'correct':<13} {'halluc.':<13} facts"
    )
    print(f"{'':>4}  {'':<5} {'':<6} {'':<8} {'(you/judge)':<13} {'(you/judge)':<13}")
    for r in sorted(rows, key=lambda r: r["item"]):
        h, jd = r["human"], r["judge"]
        both_c = f"{h['correct']!s}/{jd['correct']!s}"
        both_h = f"{h['hallucinated']!s}/{jd['hallucinated']!s}"
        print(
            f"{r['item']:>4}  {r['run'].split('-')[1]:<5} {r['system']:<6} {r['question_id']:<8} "
            f"{both_c:<13} {both_h:<13} {r['facts_agreed']}/{r['facts_total']}"
        )
    print(
        f"\nagreement over {n} answers: correct {summary['correct_agreement']}/{n}, hallucinated "
        f"{summary['hallucinated_agreement']}/{n}, fact verdicts {summary['facts_agreed']}/"
        f"{summary['facts_total']}"
    )
    if diffs:
        print(
            f"optional 0-1 scores on {len(diffs)} answers: mean |you - judge| "
            f"{summary['score_mean_abs_diff']}, max {summary['score_max_abs_diff']}"
        )
    (d / "agreement.json").write_text(
        json.dumps({"summary": summary, "items": rows}, indent=2), encoding="utf-8"
    )
    print(f"wrote {d / 'agreement.json'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", action="store_true", help="compare the graded sheet with the judge")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = ap.parse_args()
    cfg = load_config()
    score(cfg) if args.score else write_sheet(cfg, args.force)


if __name__ == "__main__":
    main()
