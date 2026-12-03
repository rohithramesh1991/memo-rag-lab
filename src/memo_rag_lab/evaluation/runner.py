"""Running systems over questions for the record: one system at a time, models warm, resumable.

A run directory ``results/runs/<run_id>/`` holds ``run_config.json`` (config, git commit, question
file digests, what each system served), ``answers.jsonl`` (one record per system and question,
appended as answered, so a rerun with the same ``--run-id`` skips what is done) and the run's
telemetry ``events.jsonl``.

Phases of the update experiment: ``pre`` serves the base index and the pre-update adapter;
``post`` serves the updated index copy (``evaluation.rag_table_updated``) and the updated adapter
(``models/<memo_update.run_id>/<memo_update.serve_adapter>``).
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from memo_rag_lab.config import REPO_ROOT, Config, load_pricing
from memo_rag_lab.evaluation.questions import file_digests
from memo_rag_lab.evaluation.systems import SYSTEM_NAMES, build_system
from memo_rag_lab.llm import LLM, Usage, cost_usd
from memo_rag_lab.schemas import Question
from memo_rag_lab.telemetry import Telemetry

Phase = Literal["pre", "post"]


def served(cfg: Config, phase: Phase) -> dict[str, Any]:
    """What each system serves in a phase: the RAG table and the MeMo adapter directory."""
    models = cfg.paths.resolve("models")
    if phase == "pre":
        return {
            "rag_table": cfg.retrieval.table,
            "memo_adapter": models / cfg.memo_protocol.adapter,
        }
    mu = cfg.memo_update
    return {
        "rag_table": cfg.evaluation.rag_table_updated,
        "memo_adapter": models / mu.run_id / mu.serve_adapter,
    }


def git_state(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
    }


def done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                keys.add((r["system"], r["question_id"]))
    return keys


def write_run_config(
    cfg: Config,
    tel: Telemetry,
    phase: Phase,
    systems: list[str],
    question_files: list[Path],
    described: dict,
) -> Path:
    import torch
    import transformers

    path = tel.run_dir / "run_config.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    snap = {
        "run_id": tel.run_id,
        "phase": phase,
        "systems": systems,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(REPO_ROOT),
        "question_files": file_digests(question_files),
        "served": described,
        "config": cfg.model_dump(mode="json"),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    if previous:  # a resumed run keeps its first snapshot and records each restart
        previous.setdefault("restarts", []).append({k: snap[k] for k in ("started", "git")})
        snap = previous
    path.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
    return path


def run(
    cfg: Config,
    tel: Telemetry,
    systems: list[str],
    questions: list[Question],
    question_files: list[Path],
    phase: Phase,
    on_record=None,
) -> list[dict]:
    """Each system in turn: load (cold start logged), answer every question not yet done, free."""
    for s in systems:
        if s not in SYSTEM_NAMES:
            raise ValueError(f"unknown system {s!r}")
    srv = served(cfg, phase)
    llm = LLM(cfg, telemetry=tel)
    out_path = tel.run_dir / "answers.jsonl"
    done = done_keys(out_path)
    built = {
        s: build_system(
            s, cfg, llm, tel, rag_table=srv["rag_table"], memo_adapter=srv["memo_adapter"]
        )
        for s in systems
    }
    write_run_config(
        cfg, tel, phase, systems, question_files, {s: b.describe() for s, b in built.items()}
    )
    records = []
    for name, system in built.items():
        todo = [q for q in questions if (name, q.id) not in done]
        if not todo:
            continue
        load = system.load()
        print(f"{name}: loaded in {load.get('wall_s', 0):.1f}s; {len(todo)} questions", flush=True)
        try:
            with out_path.open("a", encoding="utf-8") as f:
                for q in todo:
                    rec = system.answer(q)
                    rec["phase"] = phase
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                    records.append(rec)
                    if on_record:
                        on_record(rec)
        finally:
            system.close()
    return records


def summarise_records(records: list[dict]) -> dict[str, dict]:
    out = {}
    for s in sorted({r["system"] for r in records}):
        rs = [r for r in records if r["system"] == s]
        ok = [r for r in rs if r.get("ok")]
        lat = sorted(r["latency_s"] for r in ok)
        out[s] = {
            "answered": len(rs),
            "ok": len(ok),
            "abstained": sum(bool(r.get("abstained")) for r in ok),
            "failed": len(rs) - len(ok),
            "fallback_used": sum(bool(r.get("fallback_used")) for r in ok),
            "latency_p50_s": statistics.median(lat) if lat else None,
            "latency_p95_s": lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))] if lat else None,
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rs), 4),
        }
    return out


# --- dry-run estimate --------------------------------------------------------------------------

_REFERENCE_PREFIX = {"rag": "rag-answer-", "memo": "memo-answer-"}


def measured_cost_per_question(cfg: Config, system: str) -> tuple[float | None, str | None]:
    """Mean API cost per answered question in the latest earlier run of this system."""
    runs = cfg.paths.resolve("runs")
    candidates = []
    for d in runs.iterdir() if runs.exists() else []:
        f = d / "answers.jsonl"
        if not f.exists():
            continue
        if d.name.startswith("eval-") or d.name.startswith(_REFERENCE_PREFIX.get(system, "-")):
            candidates.append(d)
    for d in sorted(candidates, key=lambda p: p.name.split("-", 2)[-1], reverse=True):
        costs = []
        for line in (d / "answers.jsonl").open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("system", system) == system and r.get("ok") and r.get("cost_usd"):
                    costs.append(r["cost_usd"])
        if costs:
            return statistics.mean(costs), d.name
    return None, None


def estimate_answers(cfg: Config, systems: list[str], n: int) -> dict[str, dict]:
    """Expected (measured per-question cost where available) and ceiling cost per system."""
    from memo_rag_lab.memo.executive import estimate_question_cost

    pricing = load_pricing()
    rows = {}
    for s in systems:
        measured, source = measured_cost_per_question(cfg, s)
        if s == "memo":
            est = estimate_question_cost(cfg)
            planned, ceiling = est["expected"]["cost_usd"], est["heavy"]["cost_usd"]
        else:
            route = cfg.route("rag_answer" if s == "rag" else "closed_book")
            max_out = route.max_tokens or cfg.llm.default_max_tokens
            inp = 5200 if s == "rag" else 800
            planned = cost_usd(route.model, Usage(input_tokens=inp, output_tokens=300), pricing)
            ceiling = cost_usd(route.model, Usage(input_tokens=inp, output_tokens=max_out), pricing)
        per_q = measured if measured is not None else planned
        rows[s] = {
            "questions": n,
            "per_question": per_q,
            "basis": f"measured in {source}" if source else "planning estimate",
            "expected": per_q * n,
            "ceiling": (ceiling or 0) * n,
        }
    return rows
