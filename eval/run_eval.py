"""Phase 4: run the systems over the eval questions for the record (scored later by judge.py).

    uv run python eval/run_eval.py --dry-run                                  # cost, no API calls
    uv run python eval/run_eval.py --systems rag memo closed_book             # pre-update run
    uv run python eval/run_eval.py --phase post --systems rag memo --dry-run  # after both updates
    uv run python eval/run_eval.py --phase post --systems rag memo
    uv run python eval/run_eval.py --run-id eval-pre-20261203-120000          # resume a run

Each system runs over every question with its models warm (load time logged separately as the
cold start), then frees the GPU before the next. Answers are appended as they come, so a rerun
with the same --run-id skips what is done. Eval answers are for the record: nothing is printed per
question beyond its status, and nothing here is tuned on them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from memo_rag_lab.config import load_config
from memo_rag_lab.evaluation import runner
from memo_rag_lab.evaluation.judge import estimate_judge
from memo_rag_lab.evaluation.questions import load_questions
from memo_rag_lab.evaluation.systems import SYSTEM_NAMES
from memo_rag_lab.telemetry import Telemetry, new_run_id


def check_served(cfg, phase: str, systems: list[str]) -> list[str]:
    """Problems that would stop the run (missing post-update index copy or adapter)."""
    srv = runner.served(cfg, phase)
    problems = []
    if "memo" in systems and not Path(srv["memo_adapter"]).exists():
        problems.append(f"no MeMo adapter at {srv['memo_adapter']}")
    if "rag" in systems:
        import lancedb

        db = lancedb.connect(str(cfg.paths.resolve("index")))
        if srv["rag_table"] not in db.list_tables().tables:
            problems.append(
                f"no LanceDB table '{srv['rag_table']}' in {cfg.paths.resolve('index')}"
            )
    return problems


def print_estimate(cfg, systems: list[str], qs, phase: str) -> None:
    n = len(qs)
    cats = {c: sum(q.category == c for q in qs) for c in ("single_hop", "multi_hop", "fresh")}
    print(f"{n} questions ({', '.join(f'{k} {v}' for k, v in cats.items() if v)}), phase {phase}")
    srv = runner.served(cfg, phase)
    print(f"serving: RAG table '{srv['rag_table']}', MeMo adapter {srv['memo_adapter']}\n")
    ans = runner.estimate_answers(cfg, systems, n)
    jud, assumptions = estimate_judge(cfg, {s: n for s in systems})
    print(
        f"  {'system':<12} {'per question':>12} {'answers':>9} {'ceiling':>9} {'judge':>8} "
        f"{'judge ceiling':>13}  basis"
    )
    for s in systems:
        a, j = ans[s], jud[s]
        print(
            f"  {s:<12} ${a['per_question']:>11.4f} ${a['expected']:>8.2f} ${a['ceiling']:>8.2f} "
            f"${j['expected']:>7.2f} ${j['ceiling']:>12.2f}  {a['basis']}"
        )
    ta = sum(a["expected"] for a in ans.values())
    tj = sum(j["expected"] for j in jud.values())
    print(
        f"  {'total':<12} {'':>12} ${ta:>8.2f} "
        f"${sum(a['ceiling'] for a in ans.values()):>8.2f} ${tj:>7.2f} "
        f"${sum(j['ceiling'] for j in jud.values()):>12.2f}"
    )
    print(
        f"\nexpected total ${ta + tj:.2f} (answers ${ta:.2f} + judge ${tj:.2f}). Answer ceilings: "
        "RAG and closed-book at max_tokens on every call, MeMo with every turn budget used. "
        f"Judge: ~{assumptions['calls_common']:.0f} calls per answered question "
        f"(+{assumptions['calls_faithfulness']:.0f} for RAG faithfulness), planning "
        "assumptions until a judge pilot measures them. No API calls were made."
    )
    problems = check_served(cfg, phase, systems)
    for p in problems:
        print(f"note: {p} (needed before the real run)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", nargs="+", default=list(SYSTEM_NAMES), choices=SYSTEM_NAMES)
    ap.add_argument(
        "--questions",
        nargs="+",
        type=Path,
        default=None,
        help="question files (default: the eval questions)",
    )
    ap.add_argument("--categories", nargs="+", choices=["single_hop", "multi_hop", "fresh"])
    ap.add_argument("--phase", choices=["pre", "post"], default="pre")
    ap.add_argument("--run-id", help="resume this run (default: a new eval-<phase>-<time> run)")
    ap.add_argument("--dry-run", action="store_true", help="estimate cost; no API calls")
    args = ap.parse_args()

    cfg = load_config()
    files = args.questions or [cfg.paths.resolve("eval_questions")]
    qs = load_questions(files, args.categories)
    if args.dry_run:
        print_estimate(cfg, args.systems, qs, args.phase)
        return
    problems = check_served(cfg, args.phase, args.systems)
    if problems:
        sys.exit("cannot run: " + "; ".join(problems))
    tel = Telemetry(args.run_id or new_run_id(f"eval-{args.phase}"))
    print(
        f"run {tel.run_id}: {len(qs)} questions x {', '.join(args.systems)} "
        f"(phase {args.phase}) -> {tel.run_dir}"
    )

    def status(rec: dict) -> None:
        flag = "ABSTAIN" if rec.get("abstained") else ("FAILED" if not rec.get("ok") else "ok")
        err = f"  {rec['error'][:120]}" if rec.get("error") else ""
        print(
            f"  {rec['system']:<11} {rec['question_id']:<10} {flag:<7} "
            f"{rec['latency_s']:>6.1f}s  ${rec.get('cost_usd') or 0:.4f}{err}",
            flush=True,
        )

    records = runner.run(cfg, tel, args.systems, qs, files, args.phase, on_record=status)
    for s, row in runner.summarise_records(records).items():
        print(
            f"{s}: {row['ok']}/{row['answered']} ok, {row['abstained']} abstained, "
            f"{row['failed']} failed, {row['fallback_used']} fallback-served; latency p50 "
            f"{row['latency_p50_s'] or 0:.1f}s p95 {row['latency_p95_s'] or 0:.1f}s; "
            f"${row['cost_usd']:.3f}"
        )
    print(
        f"answers: {tel.run_dir / 'answers.jsonl'}\nnext: uv run python eval/judge.py --run "
        f"{tel.run_id} --dry-run"
    )


if __name__ == "__main__":
    main()
