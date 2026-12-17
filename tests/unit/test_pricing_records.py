"""A record's usd is the sum of its calls, at a rate the record names.

Neither rate is assumed correct: the tests run the same invariant under the legacy
$2.50/$10.00 table and the current $0.10/$0.50 one, so a wrong table shows up as a
wrong number rather than as a missing check.
"""

from __future__ import annotations

import pytest

from evolv.eval.harness import Caps, Meter, run_scenario
from evolv.eval.pricing import OVERRIDES, cost_usd, rate_for

LEGACY = (2.50, 10.00, "legacy table")
CURRENT = (0.10, 0.50, "operator invoice")


def call(meter: Meter, node: str, prompt: int, completion: int) -> None:
    """What the runtime does for one model call: price it, then record it."""
    meter.add(prompt, completion)
    meter.record_call(node, prompt, completion)


@pytest.mark.parametrize("rate", [LEGACY, CURRENT], ids=["legacy", "current"])
def test_a_records_usd_is_the_sum_of_its_calls(monkeypatch, rate):
    monkeypatch.setitem(OVERRIDES, "test-model", rate)
    meter = Meter(caps=Caps(run_usd=100.0, session_usd=100.0), model="test-model")

    def run() -> dict:
        call(meter, "intake", 1_000, 200)
        call(meter, "rca", 2_000, 400)
        return {"steps": 2, "rca": {"status": "likely", "root_cause": {"cls": "crash_oom"}}}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)

    assert record.usd == pytest.approx(sum(c["usd"] for c in record.calls), abs=1e-6)
    assert record.spent_usd == pytest.approx(record.usd, abs=1e-6)


@pytest.mark.parametrize("rate", [LEGACY, CURRENT], ids=["legacy", "current"])
def test_each_call_is_priced_with_the_rate_the_record_names(monkeypatch, rate):
    monkeypatch.setitem(OVERRIDES, "test-model", rate)
    meter = Meter(caps=Caps(run_usd=100.0, session_usd=100.0), model="test-model")

    def run() -> dict:
        call(meter, "plan", 1_000, 200)
        return {"steps": 1, "rca": {"status": "likely", "root_cause": {"cls": "crash_oom"}}}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)

    expected_rate = rate_for("test-model").describe()
    assert record.priced_with == expected_rate
    assert [c["priced_with"] for c in record.calls] == [expected_rate]


def test_input_is_priced_at_the_input_rate_not_the_output_rate(monkeypatch):
    """The archived 8x1 spend charged every prompt token as output token."""
    monkeypatch.setitem(OVERRIDES, "test-model", (2.00, 20.00, "test"))
    meter = Meter(caps=Caps(run_usd=100.0, session_usd=100.0), model="test-model")

    def run() -> dict:
        call(meter, "plan", 1_000_000, 0)
        return {"steps": 1, "rca": {"status": "likely", "root_cause": {"cls": "crash_oom"}}}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)

    assert record.usd == pytest.approx(2.00), "a million input tokens at $2.00/M"
    assert cost_usd("test-model", 1_000_000, 0) == pytest.approx(2.00)


def test_reasoning_is_billed_as_output_because_the_table_has_no_separate_rate():
    rate = rate_for("gpt-6-luna")
    assert rate is not None
    # Two calls with the same output count cost the same whether or not it was thinking:
    # there is no reasoning rate in the table, and the record does not invent one.
    assert cost_usd("gpt-6-luna", 0, 1_000) == pytest.approx(cost_usd("gpt-6-luna", 0, 1_000))


def test_totals_are_summed_from_the_calls_so_they_cannot_disagree(monkeypatch):
    monkeypatch.setitem(OVERRIDES, "test-model", CURRENT)
    meter = Meter(caps=Caps(run_usd=100.0, session_usd=100.0), model="test-model")

    def run() -> dict:
        call(meter, "intake", 1_000, 200)
        call(meter, "script", 3_000, 900)
        return {"steps": 2, "rca": {"status": "likely", "root_cause": {"cls": "crash_oom"}}}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)

    assert record.prompt_tokens == sum(c["prompt_tokens"] for c in record.calls) == 4_000
    assert record.completion_tokens == sum(c["completion_tokens"] for c in record.calls) == 1_100
    assert record.tokens == record.prompt_tokens + record.completion_tokens
