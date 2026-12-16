"""Which usage field the reasoning count comes from, under every shape seen in the wild."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from evolv.graph.meter import Meter, reasoning_tokens_from


def response(usage_metadata=None, token_usage=None):
    return SimpleNamespace(
        content="{}",
        usage_metadata=usage_metadata,
        response_metadata={"token_usage": token_usage} if token_usage else {},
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"completion_tokens_details": {"reasoning_tokens": 1_500}},
        {"output_tokens_details": {"reasoning_tokens": 1_500}},
        {"output_token_details": {"reasoning": 1_500}},
    ],
    ids=["chat-completions", "responses-api", "langchain-normalised"],
)
def test_every_usage_shape_yields_the_reasoning_count(payload):
    assert reasoning_tokens_from(payload) == 1_500


def test_a_chat_completions_payload_reaches_the_meter():
    meter = Meter()
    meter.llm([], response(usage_metadata={"input_tokens": 10, "output_tokens": 90}))
    meter.last_usage = {}
    resp = SimpleNamespace(
        content="{}",
        usage_metadata={"input_tokens": 10, "output_tokens": 90},
        response_metadata={
            "token_usage": {
                "prompt_tokens": 10,
                "completion_tokens": 90,
                "completion_tokens_details": {"reasoning_tokens": 40},
            }
        },
    )
    meter.llm([], resp)
    assert meter.reasoning_tokens == 40
    assert meter.last_usage["reasoning_tokens"] == 40


def test_a_responses_api_payload_reaches_the_meter():
    meter = Meter()
    resp = SimpleNamespace(
        content="{}",
        usage_metadata={"input_tokens": 10, "output_tokens": 90},
        response_metadata={"token_usage": {"output_tokens_details": {"reasoning_tokens": 70}}},
    )
    meter.llm([], resp)
    assert meter.reasoning_tokens == 70


def test_both_shapes_present_are_not_added_together():
    assert (
        reasoning_tokens_from(
            {"completion_tokens_details": {"reasoning_tokens": 30}},
            {"output_tokens_details": {"reasoning_tokens": 30}},
        )
        == 30
    )


def test_no_usage_shape_is_zero_and_does_not_raise():
    meter = Meter()
    meter.llm([], SimpleNamespace(content="{}", usage_metadata=None, response_metadata={}))
    assert meter.reasoning_tokens == 0
    assert meter.last_usage["reasoning_tokens"] == 0


def test_a_boolean_is_not_read_as_a_token_count():
    assert reasoning_tokens_from({"output_token_details": {"reasoning": True}}) == 0


def test_the_record_keeps_the_raw_usage_of_each_call():
    from evolv.eval.harness import Caps, run_scenario
    from evolv.eval.harness import Meter as EvalMeter

    meter = EvalMeter(caps=Caps(run_usd=10.0, session_usd=10.0), model="gpt-6-luna")
    resp = SimpleNamespace(
        content="{}",
        usage_metadata={"input_tokens": 100, "output_tokens": 40},
        response_metadata={"token_usage": {"completion_tokens_details": {"reasoning_tokens": 25}}},
    )

    def run() -> dict:
        meter.llm([], resp)
        meter.record_call("rca", 100, 40)
        return {"steps": 1, "rca": {"status": "likely", "root_cause": {"cls": "crash_oom"}}}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)

    call = record.calls[0]
    assert call["usage"]["reasoning_tokens"] == 25
    assert call["usage"]["token_usage"]["completion_tokens_details"]["reasoning_tokens"] == 25
    assert record.reasoning_tokens == 25
