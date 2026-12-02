from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from memo_rag_lab.config import load_config
from memo_rag_lab.llm import LLM, Usage, account, cost_usd
from memo_rag_lab.telemetry import Telemetry, read_events

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


def _usage(inp=10, out=5, cache_read=0, cache_write=0, iterations=None):
    return NS(
        input_tokens=inp,
        output_tokens=out,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
        cache_creation=None,
        iterations=iterations,
    )


def _msg(text="hi", stop="end_turn", model=SONNET, usage=None, stop_details=None):
    content = [] if text is None else [NS(type="thinking", thinking=""), NS(type="text", text=text)]
    return NS(
        model=model,
        stop_reason=stop,
        stop_details=stop_details,
        content=content,
        usage=usage or _usage(),
        _request_id="req_test",
    )


class FakeClient:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **req):
        self.requests.append(req)
        return self.reply


@pytest.fixture
def tel(tmp_path):
    return Telemetry("test-run", runs_dir=tmp_path)


# --- pricing -----------------------------------------------------------------


def test_cost_sonnet_input_output_and_cache_read():
    assert cost_usd(
        SONNET, Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    ) == pytest.approx(12.0)
    assert cost_usd(SONNET, Usage(cache_read_tokens=1_000_000)) == pytest.approx(0.10)


def test_haiku_tier_counts_cache_tokens_toward_threshold():
    low = Usage(input_tokens=50_000, cache_read_tokens=50_000)  # prompt = 100,000 -> low tier
    high = Usage(input_tokens=50_001, cache_read_tokens=50_000)  # prompt = 100,001 -> high tier
    assert cost_usd(HAIKU, low) == pytest.approx((50_000 * 0.10 + 50_000 * 0.01) / 1e6)
    assert cost_usd(HAIKU, high) == pytest.approx((50_001 * 0.50 + 50_000 * 0.05) / 1e6)


def test_unknown_model_cost_is_none():
    assert cost_usd("claude-unknown", Usage(input_tokens=1)) is None


def test_account_sums_fallback_iterations_at_each_models_rate():
    iters = [
        NS(
            type="message",
            model=SONNET,
            input_tokens=1000,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            cache_creation=None,
        ),
        NS(
            type="fallback_message",
            model="claude-sonnet-5",
            input_tokens=1000,
            output_tokens=100,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            cache_creation=None,
        ),
    ]
    msg = _msg(model="claude-sonnet-5", usage=_usage(1000, 100, iterations=iters))
    usage, cost, fallback = account(msg, SONNET)
    assert fallback is True
    assert usage.input_tokens == 2000 and usage.output_tokens == 100
    assert cost == pytest.approx((1000 * 2 + 1000 * 2 + 100 * 10) / 1e6)


# --- request shaping ----------------------------------------------------------


def test_sonnet_request_has_effort_and_fallback_and_no_sampling(tel):
    client = FakeClient(_msg())
    LLM(load_config(), telemetry=tel, client=client).call(
        "rag_answer", [{"role": "user", "content": "q"}]
    )
    req = client.requests[0]
    assert req["model"] == SONNET
    assert req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert not {"temperature", "top_p", "top_k"} & set(req)


def test_haiku_request_has_no_fallback(tel):
    client = FakeClient(_msg(model=HAIKU))
    LLM(load_config(), telemetry=tel, client=client).call(
        "contextualize", [{"role": "user", "content": "q"}]
    )
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


def test_sampling_params_are_rejected(tel):
    llm = LLM(load_config(), telemetry=tel, client=FakeClient(_msg()))
    with pytest.raises(ValueError, match="temperature"):
        llm.call("rag_answer", [{"role": "user", "content": "q"}], temperature=0)


# --- outcomes -----------------------------------------------------------------


class Facts(BaseModel):
    year: int


def test_text_skips_thinking_blocks_and_logs_event(tel):
    llm = LLM(load_config(), telemetry=tel, client=FakeClient(_msg("pong")))
    r = llm.call(
        "rag_answer", [{"role": "user", "content": "q"}], run_system="rag", question_id="sh-1"
    )
    assert r.ok and r.text == "pong" and r.served_model == SONNET
    (event,) = read_events(tel.path)
    assert event["system"] == "rag" and event["question_id"] == "sh-1"
    assert event["served_model"] == SONNET and event["cost_usd"] == pytest.approx(r.cost_usd)


def test_log_fields_tag_telemetry_but_never_reach_the_api(tel):
    client = FakeClient(_msg("ok"))
    LLM(load_config(), telemetry=tel, client=client).call(
        "contextualize",
        [{"role": "user", "content": "q"}],
        log_fields={"doc_id": "d1", "chunk_id": "c1"},
    )
    (req,) = client.requests
    assert "doc_id" not in req and "chunk_id" not in req and "log_fields" not in req
    (event,) = read_events(tel.path)
    assert event["doc_id"] == "d1" and event["chunk_id"] == "c1"


def test_structured_output_is_sent_and_parsed(tel):
    client = FakeClient(_msg('{"year": 2025}'))
    r = LLM(load_config(), telemetry=tel, client=client).call(
        "rag_answer", [{"role": "user", "content": "q"}], output_format=Facts
    )
    assert client.requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert client.requests[0]["output_config"]["effort"] == "low"
    assert r.ok and r.parsed == Facts(year=2025)


def test_refusal_is_recorded_not_raised(tel):
    reply = _msg(text=None, stop="refusal", stop_details=NS(category="cyber"))
    r = LLM(load_config(), telemetry=tel, client=FakeClient(reply)).call(
        "rag_answer", [{"role": "user", "content": "q"}], output_format=Facts
    )
    assert r.refused and not r.ok and r.text is None and r.parsed is None
    assert r.refusal_category == "cyber"
    assert read_events(tel.path)[0]["stop_reason"] == "refusal"


def test_truncated_structured_output_keeps_usage(tel):
    reply = _msg('{"ye', stop="max_tokens", usage=_usage(100, 16000))
    llm = LLM(load_config(), telemetry=tel, client=FakeClient(reply))
    r = llm.call("rag_answer", [{"role": "user", "content": "q"}], output_format=Facts)
    assert r.truncated and not r.ok and r.parse_error
    assert r.usage.output_tokens == 16000 and r.cost_usd > 0
    assert llm.ledger_rows()[0]["truncated"] == 1
