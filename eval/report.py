"""Phase 5: regenerate every table and chart from the saved run artifacts. No API or GPU calls.

    uv run python eval/report.py
    uv run python eval/report.py --pre eval-pre-<time> --post eval-post-<time>   # other runs
    uv run python eval/report.py --dashboard-only   # rebuild the dashboard from report_data.json

Writes results/summary.md, results/charts/*.png, results/report_data.json (every number the
report shows), results/dashboard.html (a self-contained interactive page with every answer) and
results/training_summaries.json (the training power and timing fields copied
from the git-ignored models/ directory, so the report also rebuilds from a fresh clone). The runs
behind each number are listed under ``report`` in configs/default.yaml; local compute rates come
from configs/pricing.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from memo_rag_lab.config import load_config, load_pricing
from memo_rag_lab.report import charts as C
from memo_rag_lab.report import dashboard as DB
from memo_rag_lab.report import data as D
from memo_rag_lab.report.summary import render


def outcome_rows(pre: D.EvalRun, post: D.EvalRun) -> list[dict]:
    rows = []
    for run, scope, cats, when in (
        (pre, "base", ("single_hop", "multi_hop"), "before update"),
        (post, "fresh", ("fresh",), "after update"),
    ):
        for s in run.systems:
            counts = D.outcome_counts(run, s, cats)
            if not counts["n"]:
                continue
            what = "base 10-K" if scope == "base" else "fresh 10-Q"
            rows.append(
                {
                    "system": s,
                    "scope": scope,
                    "set": f"{counts['n']} {what}, {when}",
                    "label": f"{C.SYSTEM_NAME[s]}\n{counts['n']} {what} questions, {when}",
                    **counts,
                }
            )
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pre", help="pre-update eval run (default: report.eval_pre)")
    ap.add_argument("--post", help="post-update eval run (default: report.eval_post)")
    ap.add_argument(
        "--dashboard-only",
        action="store_true",
        help="rebuild results/dashboard.html from the existing report_data.json",
    )
    args = ap.parse_args()

    cfg = load_config()
    if args.dashboard_only:
        out = DB.write(cfg, cfg.paths.resolve("runs").parent)
        print(f"dashboard {out.relative_to(out.parents[1])} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    pricing = load_pricing()
    runs = cfg.paths.resolve("runs")
    results = runs.parent
    pre = D.load_eval_run(runs, args.pre or cfg.report.eval_pre)
    post = D.load_eval_run(runs, args.post or cfg.report.eval_post)
    training = D.training_summaries(cfg, results / "training_summaries.json")
    items = [i.priced(pricing) for i in D.cost_items(cfg, runs, pre, post, training)]
    memo_update = D.one(D.events(runs, cfg.report.memo_update), "total")

    R = {
        "generated": date.today().isoformat(),
        "judge_version": max(j.get("judge_version", 1) for j in pre.judgments + post.judgments),
        "runs": {**cfg.report.model_dump(), "eval_pre": pre.run_id, "eval_post": post.run_id},
        "pricing": pricing.local_compute.model_dump(),
        "metrics_pre": D.metric_table(pre, cfg),
        "metrics_post": D.metric_table(post, cfg),
        "outcomes": outcome_rows(pre, post),
        "update": D.update_experiment(pre, post, cfg.memo_update.doc_id),
        "costs": items,
        "cost_summary": D.cost_summary(items),
        "spend": D.project_spend(runs, cfg),
        "latency_pre": D.latency(pre),
        "latency_post": D.latency(post),
        "memo_protocol": D.memo_protocol(pre),
        "probes": D.probes(runs, cfg.report.probes),
        "training": training,
        "memo_update_train_s": memo_update["train_s"],
        "hallucination_versions": D.hallucination_versions(pre),
        "spotcheck": D.spotcheck(results),
    }

    out = results / "charts"
    rate = pricing.local_compute.cloud_gpu_usd_per_hour
    written = [
        C.accuracy(R["metrics_pre"], out / "accuracy_by_category.png"),
        C.outcomes(R["outcomes"], out / "outcomes.png"),
        C.update_experiment(R["update"], out / "update_experiment.png"),
        C.update_agility(R["cost_summary"], R["memo_update_train_s"], out / "update_agility.png"),
        C.cost(R["cost_summary"], rate, out / "cost.png"),
        C.latency(R["latency_pre"], out / "latency.png"),
        C.memo_turns(R["memo_protocol"], out / "memo_turns.png"),
        C.memo_probe(R["probes"], out / "memo_probe.png"),
    ]
    (results / "report_data.json").write_text(
        json.dumps(R, indent=2, default=str), encoding="utf-8"
    )
    (results / "summary.md").write_text(render(R), encoding="utf-8")
    dash = DB.write(cfg, results)
    for p in written:
        print(f"chart   {p.relative_to(results.parent)}")
    print(f"summary {(results / 'summary.md').relative_to(results.parent)}")
    print(f"data    {(results / 'report_data.json').relative_to(results.parent)}")
    print(f"dashboard {dash.relative_to(results.parent)} ({dash.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
