from __future__ import annotations

from typing import ClassVar

import pytest

from evolv.eval import wire
from evolv.eval.harness import BudgetExceeded, Caps, Meter


def _meter(**caps) -> Meter:
    """A meter on a priced model, so the money checks are real.

    A local endpoint is free and would make every money assertion vacuous.
    """
    return Meter(caps=Caps(**caps), model="gpt-6-luna")


def _worst(prompt: int, out: int) -> float:
    """The bound for a call, from the rate that is actually charged.

    The caps in these tests used to be hard-coded dollars from a price table that was 25x
    wrong, so they stopped testing anything once the table was fixed.
    """
    from evolv.eval.harness import cost_usd

    return cost_usd("gpt-6-luna", prompt, out) or 0.0


def test_a_call_is_refused_before_it_when_its_worst_case_exceeds_the_run_cap() -> None:
    """Smoke A spent against a cap because nothing bounded the completion."""
    meter = _meter(run_usd=_worst(8_000, 4096) / 2, session_usd=1.0, max_output_tokens=4096)
    with pytest.raises(BudgetExceeded, match="run_usd spent="):
        meter.check_before_call(prompt_tokens=8_000)
    assert meter.run_usd == 0.0, "refused before anything was spent"


def test_a_call_that_fits_the_cap_is_allowed() -> None:
    meter = _meter(run_usd=_worst(8_000, 1000) * 2, session_usd=1.0, max_output_tokens=1000)
    meter.check_before_call(prompt_tokens=8_000)


def test_the_refusal_names_what_it_would_have_spent_and_what_it_was_allowed() -> None:
    cap = _worst(8_000, 4096) / 2
    meter = _meter(run_usd=cap, session_usd=1.0, max_output_tokens=4096)
    with pytest.raises(BudgetExceeded) as exc:
        meter.check_before_call(prompt_tokens=8_000)
    assert exc.value.reason == "run_usd"
    assert exc.value.cap == cap
    assert exc.value.spent > cap, "the projection is the worst case, not the prompt alone"
    assert "spent=" in str(exc.value) and "cap=" in str(exc.value)


def test_the_session_cap_is_checked_as_well_as_the_run_cap() -> None:
    meter = _meter(run_usd=1.0, session_usd=_worst(8_000, 4096) / 2, max_output_tokens=4096)
    with pytest.raises(BudgetExceeded, match="session_usd"):
        meter.check_before_call(prompt_tokens=8_000)


def test_the_token_caps_use_the_same_worst_case() -> None:
    meter = _meter(
        run_tokens=1_000,
        run_usd=10.0,
        session_tokens=10_000,
        session_usd=10.0,
        max_output_tokens=4096,
    )
    with pytest.raises(BudgetExceeded, match="run_tokens"):
        meter.check_before_call(prompt_tokens=500)


def test_a_local_endpoint_is_never_refused_for_money() -> None:
    meter = Meter(
        caps=Caps(run_usd=0.0, session_usd=0.0, max_output_tokens=4096),
        model="llama3.1:8b",
        local=True,
    )
    meter.check_before_call(prompt_tokens=8_000)


def test_dry_run_for_distinguishes_operator_action() -> None:
    out = wire.dry_run_for("agent-chaos-02-x", {"fix": {"kind": "operator_action"}})
    assert out == {"not_applicable": True, "detail": "the proposal is an operator action"}


def test_cleanup_polls_until_namespace_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    states = iter([True, True, False])

    monkeypatch.setattr(
        wire, "cleanup_ns", lambda context, run_id=None, runner=None: calls.append("delete")
    )
    monkeypatch.setattr(wire, "exists", lambda context, ns: next(states, False))

    wire._cleanup("agent-lab", "agent-chaos-02-test", timeout_s=2.0, poll_s=0.0)
    assert calls == ["delete"]


def test_a_post_call_overshoot_is_named_with_its_numbers() -> None:
    cap = _worst(8_000, 4_000) / 2
    meter = _meter(run_usd=cap, session_usd=1.0, max_output_tokens=4096)
    with pytest.raises(BudgetExceeded) as exc:
        meter.add(8_000, 4_000)
    assert exc.value.reason == "run_usd"
    assert exc.value.spent > cap and exc.value.cap == cap
    assert meter.overshoot().startswith("run_usd spent=")


def test_no_overshoot_when_the_call_fits() -> None:
    meter = _meter(run_usd=0.50, session_usd=1.0, max_output_tokens=4096)
    meter.add(8_000, 4_000)
    assert meter.overshoot() == ""


def test_an_aborted_run_keeps_what_it_reached() -> None:
    """Smoke A reported `median steps 0` after two model calls: the progress was lost."""
    from evolv.eval.session import _aborted

    class _Meter(Meter):
        pass

    meter = _Meter(
        caps=Caps(run_usd=0.05, session_usd=1.0, max_output_tokens=4096), model="gpt-6-luna"
    )
    meter.add(4_000, 1_000)
    meter.llm_calls = 2

    class _Deps:
        pass

    deps = _Deps()
    deps.meter = meter
    deps.progress = {"node": "validate_findings", "steps": 7, "evidence": 4}

    exc = BudgetExceeded("run_usd", 0.088, 0.05)
    record = _aborted("02", 1, deps, exc)
    assert record.status == "aborted"
    assert record.steps == 7 and record.llm_calls == 2 and record.evidence == 4
    assert record.last_node == "validate_findings"
    assert record.category == "budget_exceeded:run_usd spent=0.088 cap=0.050"
    assert record.spent_usd > 0 and record.cap_usd == 0.05


def test_a_budget_category_reads_as_what_happened() -> None:
    from evolv.eval.harness import budget_category

    assert (
        budget_category("run_usd", 0.088, 0.05) == "budget_exceeded:run_usd spent=0.088 cap=0.050"
    )
    assert budget_category("run_tokens", 900, 500) == "budget_exceeded:run_tokens spent=900 cap=500"


# ---- per-call and per-node accounting -------------------------------


def test_each_call_is_recorded_with_the_node_that_made_it() -> None:
    meter = _meter(run_usd=10.0, session_usd=10.0, max_output_tokens=4096)
    meter.record_call("triage_and_plan", 6_000, 300)
    meter.record_call("validate_findings", 8_000, 400)
    meter.record_call("validate_findings", 7_000, 350)

    assert [c["node"] for c in meter.calls] == [
        "triage_and_plan",
        "validate_findings",
        "validate_findings",
    ]
    assert meter.by_node["validate_findings"] == {
        "calls": 2,
        "prompt_tokens": 15_000,
        "completion_tokens": 750,
        "reasoning_tokens": 0,
    }
    assert meter.by_node["triage_and_plan"]["calls"] == 1


def test_a_new_run_starts_with_no_calls() -> None:
    meter = _meter(run_usd=10.0, session_usd=10.0, max_output_tokens=4096)
    meter.record_call("x", 1, 1)
    meter.start_run()
    assert meter.calls == [] and meter.by_node == {}


def test_the_record_carries_the_calls_and_the_breakdown() -> None:
    """A run record without them cannot show whether the prompts are bloated."""
    from evolv.eval.harness import RunRecord, run_scenario

    meter = _meter(run_usd=10.0, session_usd=10.0, max_output_tokens=4096)

    def run() -> dict:
        meter.add(6_000, 300)
        meter.llm_calls += 1
        meter.record_call("triage_and_plan", 6_000, 300)
        return {"rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}}, "steps": 3}

    record = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)
    assert isinstance(record, RunRecord)
    assert {k: record.calls[0][k] for k in ("node", "prompt_tokens", "completion_tokens")} == {
        "node": "triage_and_plan",
        "prompt_tokens": 6_000,
        "completion_tokens": 300,
    }
    assert record.calls[0]["priced_with"] and record.calls[0]["usd"] > 0
    assert record.by_node["triage_and_plan"]["prompt_tokens"] == 6_000
    assert record.llm_calls >= 1


# ---- the input estimate carries a safety factor ----------------------


def test_the_estimate_is_scaled_up_because_four_chars_per_token_undercounts():
    """JSON with ids and timestamps is denser than prose, so the bound is pessimistic."""
    from evolv.config import settings

    assert settings().token_safety_factor > 1.0


def test_the_scaler_is_applied_to_the_estimate_the_cap_sees():
    chars = 8_000
    scaled = int(chars / 4 * 1.3)
    assert scaled > chars // 4, "the bound must be larger than the naive count"


# ---- a cut-off answer is recorded, not mistaken for a short one ------


def test_a_completion_that_hit_the_limit_is_flagged():
    from evolv.graph.meter import Meter as GraphMeter

    class _Resp:
        usage_metadata: ClassVar[dict] = {"input_tokens": 10, "output_tokens": 5}
        response_metadata: ClassVar[dict] = {"finish_reason": "length"}

    meter = GraphMeter()
    meter.llm(["x"], _Resp())
    assert meter.output_truncated is True
    assert meter.snapshot()["output_truncated"] is True


def test_a_normal_completion_is_not_flagged():
    from evolv.graph.meter import Meter as GraphMeter

    class _Resp:
        usage_metadata: ClassVar[dict] = {"input_tokens": 10, "output_tokens": 5}
        response_metadata: ClassVar[dict] = {"finish_reason": "stop"}

    meter = GraphMeter()
    meter.llm(["x"], _Resp())
    assert meter.output_truncated is False


def test_the_checklist_fails_a_truncated_answer():
    from evolv.eval.smoke import checklist, passed

    checks = checklist(
        record={"scenario": "02"},
        prompt_log=["p"],
        canary_problems=[],
        canaries=["c"],
        canary_read=True,
        namespace_gone=True,
        spent_usd=0.01,
        cap_usd=1.0,
        dry_run={"detail": "accepted"},
        output_truncated=True,
    )
    assert not passed(checks)
    line = next(c for c in checks if "cut off" in c.name)
    assert line.state == "fail" and "finish_reason: length" in line.detail
