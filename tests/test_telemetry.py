import pytest

from memo_rag_lab.telemetry import Telemetry, read_events

SCHEMA_KEYS = {
    "ts",
    "run_id",
    "system",
    "stage",
    "step",
    "question_id",
    "wall_s",
    "peak_vram_mb",
    "model",
    "served_model",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cost_usd",
}


def test_event_has_every_schema_key(tmp_path):
    tel = Telemetry("r1", runs_dir=tmp_path)
    tel.log(system="rag", stage="ingest", step="contextualize", model="m")
    (event,) = read_events(tel.path)
    assert set(event) >= SCHEMA_KEYS
    assert event["run_id"] == "r1" and event["step"] == "contextualize"


def test_timed_records_wall_time_and_errors(tmp_path):
    tel = Telemetry("r2", runs_dir=tmp_path)
    with tel.timed(system="shared", stage="smoke", step="ok") as ev:
        ev["note"] = "x"
    with pytest.raises(RuntimeError), tel.timed(system="shared", stage="smoke", step="boom"):
        raise RuntimeError("bad")
    ok, boom = read_events(tel.path)
    assert ok["wall_s"] >= 0 and ok["note"] == "x" and "error" not in ok
    assert boom["error"] == "RuntimeError: bad"
    # The caller reads measured values from the yielded dict after the block.
    assert ev["wall_s"] == ok["wall_s"]


def test_unknown_system_or_stage_is_rejected(tmp_path):
    tel = Telemetry("r3", runs_dir=tmp_path)
    with pytest.raises(ValueError):
        tel.log(system="raag", stage="ingest")
    with pytest.raises(ValueError):
        tel.log(system="rag", stage="ingestion")
