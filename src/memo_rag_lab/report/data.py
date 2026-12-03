"""Every reported number, computed from run artifacts.

Sources: the pre- and post-update eval runs (answers, judgments, telemetry), the parse, ingest,
data synthesis, training, probe and update runs listed under ``report`` in the config, the judge
spot check, and ``configs/pricing.yaml`` for local compute. Nothing here calls an API or a GPU.

Local GPU time is priced two ways from pricing.yaml: sampled energy times the electricity rate
(training only, where nvidia-smi power was sampled) and wall time times a cloud-GPU hourly rate
(every GPU stage). Run summaries written before the rates were set stored dollars at placeholder
rates, so dollars are always recomputed here from kWh and seconds.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from memo_rag_lab.config import Config, Pricing
from memo_rag_lab.evaluation.stats import METRICS, bootstrap_mean

SYSTEMS = ("rag", "memo", "closed_book")
GROUPS = {
    "base": ("single_hop", "multi_hop"),
    "single_hop": ("single_hop",),
    "multi_hop": ("multi_hop",),
    "fresh": ("fresh",),
}
OUTCOMES = ("correct", "partial", "hallucinated", "abstained")
TRAINING_FIELDS = (
    "run_id",
    "examples",
    "global_steps",
    "train_loss",
    "wall_s",
    "tokens_per_s",
    "peak_reserved_mb",
    "power_mean_w",
    "energy_kwh",
)


# --- loading ------------------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class EvalRun:
    run_id: str
    answers: list[dict]
    judgments: list[dict]
    events: list[dict]
    config: dict

    def answers_of(self, system: str) -> list[dict]:
        return [a for a in self.answers if a["system"] == system]

    def judgments_of(self, system: str, categories=None) -> list[dict]:
        return [
            j
            for j in self.judgments
            if j["system"] == system and (categories is None or j["category"] in categories)
        ]

    @property
    def systems(self) -> list[str]:
        present = {a["system"] for a in self.answers}
        return [s for s in SYSTEMS if s in present]


def load_eval_run(runs: Path, run_id: str) -> EvalRun:
    d = runs / run_id
    if not (d / "judgments.jsonl").exists():
        raise FileNotFoundError(f"{d} has no judgments.jsonl; judge the run first")
    rc = d / "run_config.json"
    return EvalRun(
        run_id=run_id,
        answers=load_jsonl(d / "answers.jsonl"),
        judgments=load_jsonl(d / "judgments.jsonl"),
        events=load_jsonl(d / "events.jsonl"),
        config=json.loads(rc.read_text(encoding="utf-8")) if rc.exists() else {},
    )


def events(runs: Path, run_id: str) -> list[dict]:
    path = runs / run_id / "events.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no telemetry for run {run_id} ({path})")
    return load_jsonl(path)


def api_cost(evs: list[dict], system: str | None = None) -> float:
    """API spend from per-call events only. Stage summaries (contextualize_all, an update's total)
    repeat their calls' cost without a model id, so they are not counted again."""
    return sum(
        e.get("cost_usd") or 0.0
        for e in evs
        if e.get("model") and (system is None or e.get("system") == system)
    )


def elapsed_s(evs: list[dict]) -> float:
    """Wall-clock span of a run: first event's start to last event's end."""
    starts, ends = [], []
    for e in evs:
        if not e.get("ts"):
            continue
        end = datetime.fromisoformat(e["ts"]).timestamp()
        ends.append(end)
        starts.append(end - (e.get("wall_s") or 0.0))
    return max(ends) - min(starts) if ends else 0.0


def step_wall(evs: list[dict], *steps: str) -> float:
    return sum(e.get("wall_s") or 0.0 for e in evs if e.get("step") in steps)


def one(evs: list[dict], step: str) -> dict:
    found = [e for e in evs if e.get("step") == step]
    if len(found) != 1:
        raise ValueError(f"expected one '{step}' event, found {len(found)}")
    return found[0]


# --- quality ------------------------------------------------------------------------------------


def metric_table(run: EvalRun, cfg: Config) -> dict:
    """{system: {group: {metric: {mean, lo, hi, n}}}} with the configured bootstrap."""
    ev = cfg.evaluation
    out = {}
    for s in run.systems:
        out[s] = {}
        for g, cats in GROUPS.items():
            rows = run.judgments_of(s, cats)
            if not rows:
                continue
            out[s][g] = {}
            for name, get in METRICS.items():
                est = bootstrap_mean(
                    [get(j) for j in rows], ev.bootstrap_samples, ev.confidence, ev.seed
                )
                if est.n:
                    out[s][g][name] = est.__dict__
    return out


def outcome(j: dict) -> str:
    """One class per answer. A contradiction of the evidence outranks a passing score."""
    if not j.get("ok"):
        return "failed"
    if j.get("abstained"):
        return "abstained"
    if j.get("hallucinated"):
        return "hallucinated"
    if j.get("correct"):
        return "correct"
    return "partial"


def outcome_counts(run: EvalRun, system: str, categories) -> dict:
    rows = run.judgments_of(system, categories)
    counts = {k: 0 for k in (*OUTCOMES, "failed")}
    for j in rows:
        counts[outcome(j)] += 1
    counts["n"] = len(rows)
    counts["correct_and_hallucinated"] = sorted(
        j["question_id"] for j in rows if j.get("correct") and j.get("hallucinated")
    )
    return counts


def hallucination_versions(run: EvalRun) -> dict:
    """Judge v1 -> v2 hallucination flags, for runs re-scored with the amended metric."""
    out = {}
    for s in run.systems:
        rows = [j for j in run.judgments_of(s) if "hallucinated_v1" in j]
        if rows:
            out[s] = {
                "rescored": len(rows),
                "v1": sum(bool(j["hallucinated_v1"]) for j in rows),
                "v2": sum(bool(j["hallucinated"]) for j in rows),
                "changed": sorted(
                    j["question_id"]
                    for j in rows
                    if bool(j["hallucinated_v1"]) != bool(j["hallucinated"])
                ),
            }
    return out


def update_experiment(pre: EvalRun, post: EvalRun, update_doc: str) -> dict:
    out = {}
    for s in post.systems:
        pj = {j["question_id"]: j for j in pre.judgments_of(s)}
        qj = {j["question_id"]: j for j in post.judgments_of(s)}
        both = sorted(set(pj) & set(qj))
        row = {}
        for scope, cats in (("fresh", ("fresh",)), ("base", ("single_hop", "multi_hop"))):
            ids = [q for q in both if qj[q]["category"] in cats]
            row[scope] = {
                "n": len(ids),
                **{
                    f"{field}_{when}": sum(bool(src[q].get(field)) for q in ids)
                    for field in ("correct", "hallucinated", "abstained")
                    for when, src in (("pre", pj), ("post", qj))
                },
                "fact_recall_pre": _mean(pj[q].get("fact_recall") for q in ids),
                "fact_recall_post": _mean(qj[q].get("fact_recall") for q in ids),
                "became_correct": [
                    q for q in ids if not pj[q].get("correct") and qj[q].get("correct")
                ],
                "no_longer_correct": [
                    q for q in ids if pj[q].get("correct") and not qj[q].get("correct")
                ],
            }
        if s == "rag":
            pre_top = {a["question_id"]: a for a in pre.answers_of(s)}
            hits = []
            for a in post.answers_of(s):
                if a["category"] == "fresh":
                    continue
                ids = [h["chunk_id"] for h in a.get("retrieved", [])]
                new = sum(h["doc_id"] == update_doc for h in a.get("retrieved", []))
                old = [h["chunk_id"] for h in pre_top[a["question_id"]].get("retrieved", [])]
                hits.append((a["question_id"], new, ids != old))
            row["base_top5_changed"] = sum(changed for _, _, changed in hits)
            row["base_with_new_chunk"] = sorted(q for q, new, _ in hits if new)
        out[s] = row
    return out


def _mean(values) -> float | None:
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None


# --- latency and the MeMo protocol --------------------------------------------------------------


def percentile(values: list[float], p: float) -> float | None:
    """The runner's statistics: the median for p=0.5, nearest rank otherwise (its p95)."""
    v = sorted(values)
    if not v:
        return None
    if p == 0.5:
        return statistics.median(v)
    return v[min(len(v) - 1, round(p * (len(v) - 1)))]


def latency(run: EvalRun) -> dict:
    out = {}
    for s in run.systems:
        ok = [a for a in run.answers_of(s) if a.get("ok")]
        lat = [a["latency_s"] for a in ok]
        load = [e for e in run.events if e.get("system") == s and e.get("step") == "load"]
        row = {
            "n": len(lat),
            "p50_s": percentile(lat, 0.5),
            "p95_s": percentile(lat, 0.95),
            "max_s": max(lat) if lat else None,
            "cold_start_s": load[0]["wall_s"] if load else None,
        }
        if s == "rag":
            row["retrieval_p50_s"] = percentile(
                [sum(a["retrieval_ms"].values()) / 1000 for a in ok], 0.5
            )
            row["generation_p50_s"] = percentile([a["generation_s"] for a in ok], 0.5)
        if s == "memo":
            row["executive_p50_s"] = percentile([a["executive_s"] for a in ok], 0.5)
            row["memory_p50_s"] = percentile([a["memory_s"] for a in ok], 0.5)
        out[s] = row
    return out


def memo_protocol(run: EvalRun) -> dict:
    rows = [a for a in run.answers_of("memo") if a.get("ok")]
    if not rows:
        return {}
    answer_turns = [a["turns"].get("answer", 0) for a in rows]
    entity_turns = [a["turns"].get("entity", 0) for a in rows]
    subq = [a["memory_questions"] for a in rows]
    return {
        "n": len(rows),
        "entity_turns": _hist(entity_turns),
        "answer_turns": _hist(answer_turns),
        "answer_turns_mean": sum(answer_turns) / len(rows),
        "memory_questions": subq,
        "memory_questions_mean": sum(subq) / len(rows),
        "memory_questions_median": percentile(subq, 0.5),
        "memory_questions_total": sum(subq),
        "memory_idk": sum(a.get("memory_idk", 0) for a in rows),
        "executive_calls_mean": sum(a["executive_calls"] for a in rows) / len(rows),
        "abstained": sum(bool(a.get("abstained")) for a in rows),
    }


def _hist(values: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


# --- memory model probes ------------------------------------------------------------------------


def probes(runs: Path, run_ids: list[str]) -> list[dict]:
    """Recall of figures the question does not state, per adapter and probe set."""
    by_key: dict[tuple, dict] = {}
    for rid in run_ids:
        for e in events(runs, rid):
            step = e.get("step", "")
            if not step.startswith("probe_") or "unstated_figure_recall" not in e:
                continue
            base = step.startswith("probe_base")
            model, adapter = e.get("run_id_train"), e.get("adapter")
            if base:
                label, order = "Base Qwen2.5-3B, no adapter", 0
            elif model == "memo-lora-v1":
                label, order = "Epoch 3 (memo-lora-v1)", 3
            elif model == "memo-lora-v2":
                n = int(str(adapter).split("-")[-1])
                label, order = f"Epoch {n} (memo-lora-v2)", n
            else:
                label, order = "After the 10-Q update", 7
            probe_set = "base" if e.get("questions") == 200 else "update"
            key = (probe_set, order)
            row = by_key.setdefault(
                key,
                {
                    "probe_set": probe_set,
                    "order": order,
                    "label": label,
                    "questions": e.get("questions"),
                    "n_unstated": e.get("n_with_unstated_figures"),
                },
            )
            wording = "trained" if "trained_question" in step else "paraphrase"
            row[f"{wording}_unstated_recall"] = e["unstated_figure_recall"]
            row[f"{wording}_all_unstated_correct"] = e.get("all_unstated_figures_correct")
            row[f"{wording}_token_f1"] = e.get("token_f1")
    return sorted(by_key.values(), key=lambda r: (r["probe_set"] != "base", r["order"]))


# --- cost and compute ---------------------------------------------------------------------------


def training_summaries(cfg: Config, snapshot: Path) -> list[dict]:
    """Training runs' sampled power and timing. models/ is git-ignored, so the fields used here
    are copied to a committed snapshot, which a fresh clone reads instead."""
    models = cfg.paths.resolve("models")
    rows = []
    for name in cfg.report.memo_train_models:
        path = models / name / "train_summary.json"
        if not path.exists():
            break
        s = json.loads(path.read_text(encoding="utf-8"))
        rows.append({k: s.get(k) for k in TRAINING_FIELDS})
    if len(rows) == len(cfg.report.memo_train_models):
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return rows
    if snapshot.exists():
        return json.loads(snapshot.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"no training summaries in {models} and no snapshot at {snapshot}")


@dataclass
class CostItem:
    phase: str  # build | update | query | judge | shared
    system: str  # rag | memo | closed_book | shared | judge
    item: str
    api_usd: float
    gpu_s: float = 0.0  # GPU wall time, priced at the cloud-GPU rate
    energy_kwh: float | None = None  # sampled, priced at the electricity rate
    elapsed_s: float | None = None
    note: str = ""
    n: int | None = None  # questions, for per-query items

    def priced(self, pricing: Pricing) -> dict:
        lc = pricing.local_compute
        cloud = self.gpu_s / 3600 * lc.cloud_gpu_usd_per_hour
        energy = None if self.energy_kwh is None else self.energy_kwh * lc.electricity_usd_per_kwh
        return {
            **self.__dict__,
            "gpu_h": self.gpu_s / 3600,
            "gpu_cloud_usd": cloud,
            "energy_usd": energy,
            "total_cloud_usd": self.api_usd + cloud,
        }


def cost_items(cfg: Config, runs: Path, pre: EvalRun, post: EvalRun, training: list[dict]):
    r = cfg.report
    items: list[CostItem] = []

    parse = events(runs, r.parse)
    items.append(
        CostItem(
            "build",
            "shared",
            "Parse the 8 excerpts (Docling, GPU)",
            api_cost(parse),
            gpu_s=step_wall(parse, "parse", "parse_load_models"),
            elapsed_s=elapsed_s(parse),
            note="both systems start from the same parse",
        )
    )
    evalset = events(runs, r.eval_set)
    items.append(
        CostItem(
            "shared",
            "shared",
            "Draft eval-question candidates (Sonnet)",
            api_cost(evalset),
            elapsed_s=elapsed_s(evalset),
            note="benchmark cost, charged to neither system",
        )
    )

    ingest = events(runs, r.rag_ingest)
    items.append(
        CostItem(
            "build",
            "rag",
            "Chunk, contextualize (Haiku), embed and index",
            api_cost(ingest),
            gpu_s=step_wall(ingest, "index"),
            elapsed_s=step_wall(ingest, "chunk", "contextualize_all", "index"),
        )
    )

    datagen = [e for rid in r.memo_datagen for e in events(runs, rid)]
    items.append(
        CostItem(
            "build",
            "memo",
            "Synthesize training QA pairs (steps 1-5, assembly)",
            api_cost(datagen),
            elapsed_s=sum(elapsed_s(events(runs, rid)) for rid in r.memo_datagen),
            note="GPU time for the bge-m3 embedding passes is not separately timed (minutes)",
        )
    )
    items.append(
        CostItem(
            "build",
            "memo",
            f"QLoRA training, {len(training)} runs (6 epochs)",
            0.0,
            gpu_s=sum(t["wall_s"] for t in training),
            energy_kwh=sum(t["energy_kwh"] for t in training),
            elapsed_s=sum(t["wall_s"] for t in training),
        )
    )

    rag_up = one(events(runs, r.rag_update), "total")
    items.append(
        CostItem(
            "update",
            "rag",
            "Parse, chunk, contextualize and index the 10-Q",
            rag_up["cost_usd"],
            gpu_s=rag_up["parse_s"] + rag_up["index_s"],
            elapsed_s=rag_up["wall_s"],
        )
    )
    memo_up = one(events(runs, r.memo_update), "total")
    items.append(
        CostItem(
            "update",
            "memo",
            "Parse, synthesize pairs and continue training on the 10-Q",
            memo_up["cost_usd"],
            gpu_s=memo_up["parse_s"] + memo_up["train_s"],
            energy_kwh=memo_up.get("energy_kwh"),
            elapsed_s=memo_up["wall_s"],
        )
    )

    for run in (pre, post):
        for s in run.systems:
            ok = [a for a in run.answers_of(s) if a.get("ok")]
            gpu = 0.0
            for a in ok:
                if s == "rag":
                    gpu += sum(a["retrieval_ms"].values()) / 1000
                elif s == "memo":
                    gpu += a["memory_s"]
            items.append(
                CostItem(
                    f"query-{run.run_id.split('-')[1]}",
                    s,
                    f"Answer {len(ok)} eval questions ({run.run_id.split('-')[1]}-update)",
                    sum(a.get("cost_usd") or 0.0 for a in run.answers_of(s)),
                    gpu_s=gpu,
                    elapsed_s=sum(a["latency_s"] for a in ok),
                    n=len(ok),
                )
            )
        items.append(
            CostItem(
                "judge",
                "judge",
                f"Judge the {run.run_id.split('-')[1]}-update answers",
                api_cost(run.events, "judge"),
                note="never charged to a system",
            )
        )
    return items


def per_question(items: list[dict], phase: str) -> dict:
    out = {}
    for it in items:
        if it["phase"] == phase:
            n = it["n"]
            out[it["system"]] = {
                "api_usd": it["api_usd"] / n,
                "gpu_s": it["gpu_s"] / n,
                "gpu_cloud_usd": it["gpu_cloud_usd"] / n,
                "total_cloud_usd": it["total_cloud_usd"] / n,
            }
    return out


def project_spend(runs: Path, cfg: Config) -> dict:
    """API spend over every run directory, grouped by purpose."""
    r = cfg.report
    groups: dict[str, float] = {}

    def add(key: str, v: float) -> None:
        groups[key] = groups.get(key, 0.0) + v

    for d in sorted(p for p in runs.iterdir() if (p / "events.jsonl").exists()):
        evs = load_jsonl(d / "events.jsonl")
        judge = api_cost(evs, "judge")
        rest = api_cost(evs) - judge
        name = d.name
        add("Judge (eval runs, pilot and re-score)", judge)
        if name == r.eval_set:
            add("Eval set drafting", rest)
        elif name in (r.eval_pre, r.eval_post):
            add("Scored eval runs (answers)", rest)
        elif name == r.rag_ingest:
            add("RAG build (contexts)", rest)
        elif name in r.memo_datagen:
            add("MeMo build (training data)", rest)
        elif name in (r.rag_update, r.memo_update):
            add("Update experiment", rest)
        else:
            add("Development and checks (pilots, dev and mechanics runs, smoke tests)", rest)
    groups = {k: v for k, v in groups.items() if v > 0}
    return {"groups": groups, "total": sum(groups.values())}


def spotcheck(results: Path) -> dict | None:
    path = results / "judge_spotcheck" / "agreement.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["summary"]


def cost_summary(items: list[dict]) -> dict:
    """Per system: build once, add one filing, answer 100 questions (pre-update run); API spend
    plus GPU time at the cloud-GPU rate. The shared parse is counted in both systems' builds,
    since each needs it on its own."""
    shared = [i for i in items if i["phase"] == "build" and i["system"] == "shared"]
    per_q = per_question(items, "query-pre")
    out = {}
    for s in ("rag", "memo"):
        build = shared + [i for i in items if i["phase"] == "build" and i["system"] == s]
        update = [i for i in items if i["phase"] == "update" and i["system"] == s]
        out[s] = {
            "build_api": sum(i["api_usd"] for i in build),
            "build_gpu_cloud": sum(i["gpu_cloud_usd"] for i in build),
            "build_gpu_h": sum(i["gpu_h"] for i in build),
            "build_energy_usd": _sampled(build),
            "update_api": sum(i["api_usd"] for i in update),
            "update_gpu_cloud": sum(i["gpu_cloud_usd"] for i in update),
            "update_energy_usd": _sampled(update),
            "update_elapsed_s": sum(i["elapsed_s"] or 0.0 for i in update),
            "per_100_api": 100 * per_q[s]["api_usd"],
            "per_100_gpu_cloud": 100 * per_q[s]["gpu_cloud_usd"],
        }
        for k in ("build", "update", "per_100"):
            out[s][f"{k}_total"] = out[s][f"{k}_api"] + out[s][f"{k}_gpu_cloud"]
    out["closed_book"] = {
        "per_100_api": 100 * per_q["closed_book"]["api_usd"],
        "per_100_gpu_cloud": 0.0,
        "per_100_total": 100 * per_q["closed_book"]["total_cloud_usd"],
    }
    return out


def _sampled(items: list[dict]) -> float | None:
    """Electricity cost of the items whose power draw was sampled; None if none was."""
    vals = [i["energy_usd"] for i in items if i["energy_usd"] is not None]
    return sum(vals) if vals else None
