"""Phase 4: score a run's saved answers (rerunnable without regenerating answers).

    uv run python eval/judge.py --run eval-pre-20261203-120000 --dry-run   # cost, no API calls
    uv run python eval/judge.py --run eval-pre-20261203-120000

Writes ``judgments.jsonl`` (one record per answer, appended, so a rerun skips what is judged) and
``scores.json`` (per system and category: mean with a bootstrap confidence interval) into the run
directory, and prints the table. Judge calls are logged to the run's telemetry under system
"judge" and are never charged to a system. Metric definitions: ``memo_rag_lab.evaluation.judge``.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from memo_rag_lab.chunking import load_chunks, text_with_page_markers
from memo_rag_lab.config import REPO_ROOT, load_config
from memo_rag_lab.corpus import load_manifest
from memo_rag_lab.evaluation.judge import JudgeAssumptions, estimate_judge, is_abstention
from memo_rag_lab.evaluation.questions import load_questions
from memo_rag_lab.evaluation.stats import score_table
from memo_rag_lab.telemetry import Telemetry


def load_answers(run_dir: Path) -> list[dict]:
    path = run_dir / "answers.jsonl"
    if not path.exists():
        sys.exit(f"no answers.jsonl in {run_dir}")
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    for r in rows:
        r.setdefault("system", run_dir.name.split("-")[0])  # memo-answer-* / rag-answer-* runs
    return rows


def question_files(run_dir: Path, cfg) -> list[Path]:
    rc = run_dir / "run_config.json"
    if rc.exists():
        files = json.loads(rc.read_text(encoding="utf-8")).get("question_files")
        if files:
            return [REPO_ROOT / f if not Path(f).is_absolute() else Path(f) for f in files]
    return [cfg.paths.resolve("eval_questions"), cfg.paths.resolve("dev_questions")]


def chunk_texts(cfg) -> dict[str, str]:
    """chunk_id -> the text the RAG answerer saw (with [page N] lines), for faithfulness."""
    out = {}
    for doc in load_manifest().docs():
        try:
            chunks = load_chunks(doc, cfg)
        except FileNotFoundError:
            continue  # the fresh filing before its update
        for c in chunks:
            out[c.chunk_id] = text_with_page_markers(c.text, c.page_spans)
    return out


def print_table(scores: dict) -> None:
    def cell(m: dict | None, pct: bool = True) -> str:
        if not m or m["mean"] is None:
            return f"{'-':>22}"
        f = (lambda x: f"{100 * x:.0f}") if pct else (lambda x: f"{x:.2f}")
        return f"{f(m['mean'])} [{f(m['lo'])}-{f(m['hi'])}] n={m['n']}".rjust(22)

    cols = [
        ("correct", "correct %", True),
        ("correctness", "score", False),
        ("fact_recall", "fact recall %", True),
        ("hallucinated", "halluc. %", True),
        ("abstained", "abstain %", True),
        ("numeric_match", "numeric %", True),
        ("faithfulness", "faithful %", True),
    ]
    print(f"{'system':<12} {'category':<10} " + " ".join(f"{c[1]:>22}" for c in cols))
    for system, groups in scores.items():
        for g, metrics in groups.items():
            print(f"{system:<12} {g:<10} " + " ".join(cell(metrics.get(k), p) for k, _, p in cols))
    print(
        "Means with bootstrap 95% intervals over questions; with 10-20 questions per category, "
        "small gaps are noise."
    )


def rescore(cfg, run_dir: Path, answers: list[dict], qs: dict, args) -> None:
    """Judge version upgrade: the amended hallucination metric on every saved judgment."""
    from memo_rag_lab.evaluation.judge import JUDGE_VERSION, rescore_hallucination

    path = run_dir / "judgments.jsonl"
    judgments = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    recs = {(a["system"], a["question_id"]): a for a in answers}
    stale = [j for j in judgments if j.get("judge_version", 1) < JUDGE_VERSION]
    if args.systems:
        stale = [j for j in stale if j["system"] in args.systems]
    calls = [j for j in stale if j["ok"] and not j["abstained"]]
    if args.dry_run:
        events = run_dir / "events.jsonl"
        costs = []
        if events.exists():
            for line in events.open(encoding="utf-8"):
                e = json.loads(line)
                if e.get("step") == "judge_hallucination" and e.get("cost_usd"):
                    costs.append(e["cost_usd"])
        per = sum(costs) / len(costs) if costs else 0.004
        print(
            f"{len(stale)} judgments below version {JUDGE_VERSION}; {len(calls)} hallucination "
            f"calls at ~${per:.4f} (measured in this run) = ${len(calls) * per:.2f}. No API calls."
        )
        return
    from memo_rag_lab.llm import LLM

    llm = LLM(cfg, telemetry=Telemetry(run_dir.name))
    print(f"re-scoring hallucination on {len(calls)} answered judgments ({len(stale)} stale)")
    with ThreadPoolExecutor(max_workers=args.workers or cfg.evaluation.judge_workers) as pool:
        futs = {
            (j["system"], j["question_id"]): pool.submit(
                rescore_hallucination,
                j,
                recs[(j["system"], j["question_id"])],
                qs[j["question_id"]],
                llm,
            )
            for j in stale
        }
        new = {k: f.result() for k, f in futs.items()}
    merged = [new.get((j["system"], j["question_id"]), j) for j in judgments]
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for j in merged:
            f.write(json.dumps(j, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)
    ev = cfg.evaluation
    scores = score_table(merged, ev.bootstrap_samples, ev.confidence, ev.seed)
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    for s in sorted({j["system"] for j in merged}):
        rows = [j for j in merged if j["system"] == s and "hallucinated_v1" in j]
        before = sum(bool(j["hallucinated_v1"]) for j in rows)
        after = sum(bool(j["hallucinated"]) for j in rows)
        changed = sorted(
            j["question_id"] for j in rows if bool(j["hallucinated_v1"]) != bool(j["hallucinated"])
        )
        print(f"  {s:<12} hallucinated {before} -> {after}; changed: {changed}")
    errors = sum(bool(j["errors"]) for j in merged)
    print()
    print_table(scores)
    print(f"\nre-score cost ${llm.total_cost_usd:.3f}; {errors} judgments with metric errors")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run id under results/runs/")
    ap.add_argument("--systems", nargs="+", help="only these systems' answers")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="estimate cost; no API calls")
    ap.add_argument(
        "--rescore-hallucination",
        action="store_true",
        help="re-run only the hallucination metric on saved judgments older than the current "
        "judge version (old values kept as *_v1); also recomputes the numeric match",
    )
    args = ap.parse_args()

    cfg = load_config()
    ev = cfg.evaluation
    run_dir = cfg.paths.resolve("runs") / args.run
    answers = load_answers(run_dir)
    if args.systems:
        answers = [a for a in answers if a["system"] in args.systems]
    qs = {q.id: q for q in load_questions(question_files(run_dir, cfg))}
    missing = sorted({a["question_id"] for a in answers} - set(qs))
    if missing:
        sys.exit(f"answers for unknown question ids: {missing[:5]}")
    out_path = run_dir / "judgments.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                done.add((j["system"], j["question_id"]))
    todo = [a for a in answers if (a["system"], a["question_id"]) not in done]
    if args.rescore_hallucination:
        rescore(cfg, run_dir, answers, qs, args)
        return

    if args.dry_run:
        answered = [a for a in todo if a.get("ok") and not is_abstention(a)]
        rows = {}
        for s in sorted({a["system"] for a in todo}):
            n = sum(a["system"] == s for a in todo)
            share = sum(a["system"] == s for a in answered) / n
            rows.update(estimate_judge(cfg, {s: n}, JudgeAssumptions(answered_share=share))[0])
        print(
            f"{len(todo)} answers to judge ({len(done)} already judged); {len(answered)} need "
            f"judge calls (abstained or failed answers cost none)"
        )
        for s, r in rows.items():
            print(
                f"  {s:<12} {r['answers']:>4} answers  ~{r['calls']:>4} calls  "
                f"${r['expected']:>6.2f} expected  ${r['ceiling']:>7.2f} ceiling"
            )
        print(
            f"  total ${sum(r['expected'] for r in rows.values()):.2f} expected. Planning "
            "assumptions; no API calls were made."
        )
        return

    from memo_rag_lab.evaluation.judge import judge_answer
    from memo_rag_lab.llm import LLM

    tel = Telemetry(args.run)
    llm = LLM(cfg, telemetry=tel)
    texts = chunk_texts(cfg) if any(a["system"] == "rag" for a in todo) else {}
    lock = threading.Lock()

    def one(a: dict) -> dict:
        ctx = None
        if a["system"] == "rag":
            ctx = [texts[h["chunk_id"]] for h in a.get("retrieved", []) if h["chunk_id"] in texts]
        j = judge_answer(a, qs[a["question_id"]], llm, cfg, ctx)
        with lock, out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(j, ensure_ascii=False, default=str) + "\n")
        return j

    print(
        f"judging {len(todo)} answers in {args.run} with {args.workers or ev.judge_workers} workers"
    )
    with ThreadPoolExecutor(max_workers=args.workers or ev.judge_workers) as pool:
        futures = [pool.submit(one, a) for a in todo]
        for i, fut in enumerate(as_completed(futures), start=1):
            j = fut.result()
            err = f"  errors: {list(j['errors'])}" if j["errors"] else ""
            print(
                f"  [{i}/{len(todo)}] {j['system']:<11} {j['question_id']:<10} judged{err}",
                flush=True,
            )

    judgments = [json.loads(line) for line in out_path.open(encoding="utf-8") if line.strip()]
    scores = score_table(judgments, ev.bootstrap_samples, ev.confidence, ev.seed)
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print()
    print_table(scores)
    errors = sum(bool(j["errors"]) for j in judgments)
    print(
        f"\njudge cost this pass ${llm.total_cost_usd:.3f}; {errors} judgments with metric "
        f"errors; {run_dir / 'scores.json'}"
    )


if __name__ == "__main__":
    main()
