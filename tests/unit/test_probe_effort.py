"""The effort probe is bounded before the first call and prints only accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from evolv.eval import probe_effort as probe


def reply(inp=20, out=5, reasoning=None, shape="completion_tokens_details"):
    usage = {"input_tokens": inp, "output_tokens": out}
    token_usage = {}
    if reasoning is not None:
        token_usage[shape] = {"reasoning_tokens": reasoning}
    return SimpleNamespace(
        content="ready", usage_metadata=usage, response_metadata={"token_usage": token_usage}
    )


def test_the_ceiling_is_checked_before_any_call():
    called = []
    with pytest.raises(ValueError, match="ceiling"):
        probe.probe("gpt-6-luna", call=lambda *a: called.append(a), cap_usd=0.000001)
    assert called == [], "nothing may be spent once the ceiling cannot pay for the probe"


def test_an_unpriced_model_is_refused_rather_than_probed():
    with pytest.raises(ValueError, match="no price"):
        probe.probe("no-such-model", call=lambda *a: reply())


def test_every_effort_is_called_once_and_reported():
    seen = []

    def call(effort, prompt, allowance):
        seen.append((effort, allowance))
        return reply(reasoning=3)

    rows, spend = probe.probe("gpt-6-luna", call=call)

    assert [r.effort for r in rows] == list(probe.EFFORTS)
    assert seen == [(e, probe.PROBE_ALLOWANCE) for e in probe.EFFORTS]
    assert all(r.reasoning_tokens == 3 for r in rows)
    assert spend == pytest.approx(sum(r.usd for r in rows))


@pytest.mark.parametrize(
    "shape", ["completion_tokens_details", "output_tokens_details"], ids=["chat", "responses"]
)
def test_both_reasoning_shapes_are_read(shape):
    rows, _ = probe.probe(
        "gpt-6-luna", efforts=("low",), call=lambda *a: reply(reasoning=7, shape=shape)
    )
    assert rows[0].reasoning_tokens == 7


def test_a_failed_call_is_reported_without_losing_the_others():
    def call(effort, prompt, allowance):
        if effort == "medium":
            raise RuntimeError("boom")
        return reply()

    rows, _ = probe.probe("gpt-6-luna", call=call)
    assert rows[1].error.startswith("RuntimeError")
    assert rows[0].completion_tokens == 5


def test_the_table_prints_usage_and_paste_ready_totals():
    rows, spend = probe.probe("gpt-6-luna", efforts=("low",), call=lambda *a: reply(reasoning=2))
    text = "\n".join(probe.table(rows, spend, "gpt-6-luna"))
    assert "in=20 out=5 reasoning=2" in text
    assert text.strip().splitlines()[-1].startswith("TOTAL in=20 out=5 reasoning=2 usd=")


def test_the_default_ceiling_covers_three_allowance_sized_calls():
    bound = probe.worst_case_usd("gpt-6-luna")
    assert bound is not None and bound <= probe.PROBE_CAP_USD
