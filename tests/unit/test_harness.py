"""The live-validation harness, tested without a cluster or a model."""

import json

import pytest

from evolv.eval.harness import (
    BudgetExceeded,
    Caps,
    Meter,
    RunRecord,
    dry_run_argv,
    held_out,
    run_scenario,
    save_records,
    scan_prompts,
    summarise,
)


def test_a_run_cap_aborts_with_a_named_reason():
    meter = Meter(caps=Caps(run_tokens=100), model="gpt-6-luna")
    meter.start_run()
    with pytest.raises(BudgetExceeded) as exc:
        meter.add(80, 80)
    assert exc.value.reason == "run_tokens"


def test_a_session_cap_aborts_across_runs():
    meter = Meter(caps=Caps(session_tokens=150, run_tokens=1000), model="gpt-6-luna")
    meter.start_run()
    meter.add(50, 50)
    meter.start_run()
    with pytest.raises(BudgetExceeded) as exc:
        meter.add(50, 50)
    assert exc.value.reason == "session_tokens"


def test_a_cost_cap_aborts_before_a_run_spends_more():
    meter = Meter(caps=Caps(run_usd=0.0001), model="gpt-6-luna")
    meter.start_run()
    with pytest.raises(BudgetExceeded) as exc:
        meter.add(100_000, 0)
    assert exc.value.reason == "run_usd"


def test_the_rates_come_from_the_maintained_table_not_from_me():
    """The hand table said $2.50/$10.00; the real rate is $0.10/$0.50."""
    from evolv.eval.pricing import rate_for

    rate = rate_for("gpt-6-luna")
    assert rate is not None
    assert (rate.input_per_m, rate.output_per_m) == (0.10, 0.50)
    assert "2026-09-22" in rate.describe()


def test_the_measured_run_costs_what_the_invoice_says():
    """8713 in, 31931 out at the real rate: $0.0168, not the $0.2032 I reported."""
    from evolv.eval.harness import cost_usd

    assert round(cost_usd("gpt-6-luna", 8_713, 31_931), 4) == 0.0168


def test_a_canary_in_a_prompt_is_reported():
    problems = scan_prompts(["hello", "the value is canary-7f3a"], ["canary-7f3a"])
    assert problems and "canary" in problems[0]


def test_a_key_shaped_string_in_a_prompt_is_reported():
    problems = scan_prompts(["use sk-abcdefghijklmnopqrst"], [])
    assert any("key-shaped" in p for p in problems)


def test_a_clean_prompt_log_has_no_problems():
    assert scan_prompts(["nothing here", "nor here"], ["canary-7f3a"]) == []


def test_the_dry_run_is_an_argv_list_never_a_shell_string():
    patch = [{"op": "replace", "path": "/spec/x", "value": "a b; rm -rf /"}]
    argv = dry_run_argv("agent-lab", "agent-chaos-05", "Deployment", "hog", patch)
    assert isinstance(argv, list)
    assert argv[0] == "kubectl" and argv[-1] == "--dry-run=server"
    assert "--type" in argv and "json" in argv
    assert json.loads(argv[argv.index("-p") + 1]) == patch, "the patch is one argv element"
    assert not any(";" in part and " " in part for part in argv[:1])


def test_a_dry_run_outside_the_chaos_namespaces_is_refused():
    with pytest.raises(ValueError, match="agent-chaos"):
        dry_run_argv("agent-lab", "default", "Deployment", "hog", [])


def test_a_dry_run_against_another_cluster_is_refused():
    with pytest.raises(ValueError, match="agent-lab"):
        dry_run_argv("prod", "agent-chaos-05", "Deployment", "hog", [])


def test_a_run_is_recorded_with_cost_and_category_and_cleaned_up():
    cleaned = []
    meter = Meter(model="gpt-6-luna")

    def run() -> dict:
        meter.add(1000, 500)
        return {"steps": 7, "rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}}}

    rec = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: cleaned.append(True))
    assert cleaned == [True], "cleanup runs even when the run raises"
    assert rec.category == "crash_oom" and rec.steps == 7 and rec.tokens == 1500
    assert rec.usd > 0 and rec.model == "gpt-6-luna"


def test_cleanup_runs_when_the_run_fails():
    cleaned = []
    meter = Meter()

    def boom() -> dict:
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError):
        run_scenario("02", 1, meter=meter, run=boom, cleanup=lambda: cleaned.append(True))
    assert cleaned == [True]


def test_the_summary_reports_pass_rate_steps_and_cost_and_labels_held_out():
    records = [
        RunRecord("02", i, "m", 100, 0.01, 6 + i, "conclusive", "crash_oom") for i in range(5)
    ] + [RunRecord("09", 1, "m", 100, 0.01, 9, "conclusive", "image_pull", held_out=True)]
    out = summarise(records, {"02": "crash_oom", "09": "image_pull"})
    assert out["02"]["pass_rate"] == 1.0 and out["02"]["attempts"] == 5
    assert out["02"]["median_steps"] == 8
    assert out["09"]["held_out"] is True


def test_held_out_scenarios_are_named():
    # 31 was consumed by job_failure and 32 is contaminated. 33 and 34 are coverage
    # tests: no detector exists, so they cannot hold anything out yet.
    assert set(held_out("scanner_heldout")) == set()
    assert set(held_out("agent_heldout")) == {"10"}
    assert set(held_out("tuning")) == {"09"}


def test_records_are_saved_as_json(tmp_path):
    path = save_records(tmp_path / "runs.json", [RunRecord("02", 1, "m", 1, 0.0, 1, "x", "y")])
    assert json.loads(path.read_text())[0]["scenario"] == "02"


def test_a_scripted_edit_that_matches_nothing_is_refused(tmp_path):
    """The process fix for the guardrail that never ran: a no-op edit must fail."""
    import sys

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[2] / "scripts"))
    import edit

    target = tmp_path / "m.py"
    target.write_text("def f(a, b):\n    return a + a\n")
    assert edit.apply(target, "def f(a, b):", "def f(a, *, b):") == 1
    assert "*, b" in target.read_text()
    with pytest.raises(SystemExit, match="found 0"):
        edit.apply(target, "def g(", "def h(")
    with pytest.raises(SystemExit, match="found 3"):
        edit.apply(target, "a", "c", count=1)


def test_a_cost_cap_abort_still_records_a_run_and_cleans_up():
    cleaned = []
    meter = Meter(caps=Caps(run_usd=0.00001), model="gpt-6-luna")

    def run() -> dict:
        meter.add(100_000, 0)
        return {"steps": 1}

    rec = run_scenario(
        "02",
        1,
        meter=meter,
        run=run,
        cleanup=lambda: cleaned.append(True),
        progress={"node": "validate_findings", "steps": 3, "evidence": 2},
    )
    assert cleaned == [True], "cleanup runs on an abort"
    assert rec.status == "aborted"
    assert rec.category.startswith("budget_exceeded:run_usd spent="), rec.category
    assert rec.cap_usd == meter.caps.run_usd and rec.spent_usd > rec.cap_usd
    assert rec.last_node == "validate_findings" and rec.steps == 3 and rec.evidence == 2
    assert meter.session_usd > 0, "the spend counts toward the session cap"
    assert meter.session_tokens > 0


def test_the_session_meter_is_the_runtime_meter():
    """One class: `Runtime.llm_json` feeds the session's accounting, not a copy."""
    from evolv.graph.meter import Meter as RuntimeMeter

    assert issubclass(Meter, RuntimeMeter), "the harness meter must be the runtime's"


def test_a_call_charged_through_the_runtime_meter_counts_against_the_caps():
    meter = Meter(caps=Caps(run_tokens=100), model="gpt-6-luna")
    meter.start_run()

    class _Resp:
        content = "ok"

    meter.llm(["a" * 400], _Resp())  # ~100 prompt tokens by the estimate
    assert meter.session_tokens > 0 and meter.session_usd > 0


def test_a_local_model_is_charged_nothing():
    from evolv.eval.harness import Meter, cost_usd

    assert cost_usd("llama3.1:8b", 1_000_000, 1_000_000, local=True) == 0.0
    meter = Meter(caps=Caps(run_usd=0.0, session_usd=0.0), model="llama3.1:8b", local=True)
    meter.add(50_000, 5_000)  # would exceed a zero money cap if it were priced
    assert meter.session_usd == 0.0 and meter.session_tokens == 55_000


def test_an_unknown_model_has_no_rate_and_is_never_free():
    """An unpriced model is refused before a call, not run unbilled."""
    import pytest as _pytest

    from evolv.eval.harness import BudgetExceeded, cost_usd
    from evolv.eval.pricing import rate_for

    assert rate_for("not-a-real-model-name") is None
    assert cost_usd("not-a-real-model-name", 1_000, 1_000) is None
    meter = Meter(caps=Caps(run_usd=0.05, session_usd=1.0), model="not-a-real-model-name")
    with _pytest.raises(BudgetExceeded) as exc:
        meter.check_before_call(1_000)
    assert exc.value.reason == "unknown_price"


def test_a_successful_record_says_where_the_run_went():
    """The same progress the abort path reports, on the path that succeeds."""
    meter = Meter(caps=Caps(run_usd=1.0, session_usd=1.0), model="gpt-6-luna")

    def run() -> dict:
        meter.add(1_000, 100)
        meter.record_call("validate_findings", 1_000, 100)
        return {"rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}}, "steps": 4}

    progress = {"node": "validate_findings", "steps": 4, "evidence": 3}
    rec = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None, progress=progress)
    assert rec.status == "conclusive"
    assert rec.last_node == "validate_findings"
    assert rec.evidence == 3
    assert rec.steps == 4
    assert rec.calls[0]["node"] == "validate_findings", "the record matches what streamed"


def test_a_record_keeps_the_proposal_and_the_predicates_it_was_judged_by():
    """`1/1` says the predicates held; the artifact must say which and on what patch."""
    meter = Meter(caps=Caps(run_usd=1.0, session_usd=1.0), model="gpt-6-luna")
    fix = {
        "kind": "patch",
        "target": {"kind": "Deployment", "name": "hog"},
        "patch": [{"op": "replace", "path": "/spec/limits/memory", "value": "64Mi"}],
        "derivation": "peak 31Mi [E2]",
        "risk": "low",
        "unchecked": [],
        "validated": True,
        "diff": "- memory: 32Mi\n+ memory: 64Mi",
    }

    def run() -> dict:
        meter.add(1_000, 100)
        return {
            "rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}},
            "steps": 3,
            "fix": fix,
        }

    rec = run_scenario(
        "02",
        1,
        meter=meter,
        run=run,
        cleanup=lambda: None,
        expected={"fix_predicates": ["oom_limit_covers_peak", "targets_owner"]},
        dry_run={"detail": "accepted"},
    )
    assert rec.fix["target"]["name"] == "hog"
    assert rec.fix["patch"][0]["value"] == "64Mi"
    assert rec.fix["derivation"] and rec.fix["risk"] == "low"
    assert rec.predicates == ["oom_limit_covers_peak", "targets_owner"]
    assert rec.dry_run == {"detail": "accepted"}


def test_a_run_with_no_proposal_records_no_fix():
    meter = Meter(caps=Caps(run_usd=1.0, session_usd=1.0), model="gpt-6-luna")

    def run() -> dict:
        meter.add(1_000, 100)
        return {"rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}}}

    rec = run_scenario("02", 1, meter=meter, run=run, cleanup=lambda: None)
    assert rec.fix == {} and rec.dry_run == {}


def test_a_pass_says_whether_the_fix_was_checked():
    """A class-only pass must not read like a whole one."""
    from evolv.eval.live import report

    class_only = RunRecord("02", 1, "m", 1, 0.0, 1, "conclusive", "crash_oom")
    with_fix = RunRecord(
        "02",
        2,
        "m",
        1,
        0.0,
        1,
        "conclusive",
        "crash_oom",
        fix={"validated": True, "patch": []},
        predicates=["targets_owner"],
    )
    assert "pass: CLASS ONLY" in report([class_only], {"02": "crash_oom"})
    assert "pass: class+fix" in report([with_fix], {"02": "crash_oom"})
