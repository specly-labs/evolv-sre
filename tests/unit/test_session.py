"""A live session: safety order, cleanup whatever happens, and a checklist at the end."""

import pytest

from evolv.eval.harness import Caps, Meter
from evolv.eval.live import Naming
from evolv.eval.session import Deps, run_session

ENTRY = {
    "id": "02",
    "cls": "crash_oom",
    "namespace": "agent-chaos-02",
    "precondition": {"terminated_reason": "OOMKilled"},
}


def _deps(**kw) -> tuple[Deps, list[str]]:
    trace: list[str] = []
    live: set[str] = set()

    def apply(manifests):
        for manifest in manifests:
            trace.append(f"apply:{manifest['metadata']['name']}")
            live.add(manifest["metadata"]["name"])

    def cleanup(ns):
        trace.append(f"cleanup:{ns}")
        live.discard(ns)

    def run_agent(ns, entry):
        trace.append(f"run:{ns}")
        return {"steps": 3, "rca": {"status": "conclusive", "root_cause": {"cls": "crash_oom"}}}

    deps = Deps(
        preflight=lambda: trace.append("preflight") or [],
        exists=lambda ns: ns in live,
        apply=apply,
        cleanup=cleanup,
        observe=lambda ns, e: trace.append(f"observe:{ns}") or {"terminated_reason": "OOMKilled"},
        run_agent=run_agent,
        dry_run=lambda e: {"detail": "accepted"},
        prompts=lambda: ["a prompt"],
        record=lambda r: trace.append(f"record:{r.scenario}"),
        meter=Meter(caps=Caps(), model="gpt-6-luna"),
        # A real run fetches the object the canary lives on; an unread canary now fails.
        canary_read=lambda ns: True,
    )
    for k, v in kw.items():
        setattr(deps, k, v)
    return deps, trace


def _run(deps, **kw):
    args = dict(
        deps=deps,
        scenarios=[ENTRY],
        naming=Naming(seed=1, attempt=1),
        run_id="run-1",
        caps_usd=1.0,
        canaries=["canary-x"],
        canary_scan=lambda p, c: [],
    )
    args.update(kw)
    return run_session(**args)


def test_the_order_is_preflight_apply_observe_run_record_cleanup():
    deps, trace = _deps()
    result = _run(deps)
    assert trace[0] == "preflight"
    kinds = [t.split(":")[0] for t in trace]
    assert kinds.index("apply") < kinds.index("observe") < kinds.index("run")
    assert kinds.index("run") < kinds.index("cleanup") < kinds.index("record")
    assert result.ok


def test_a_sealed_scenario_is_refused_before_preflight_or_apply():
    deps, trace = _deps()
    with pytest.raises(ValueError, match="sealed scenarios"):
        _run(deps, scenarios=[{**ENTRY, "id": "33", "sealed": True}])
    assert trace == []


def test_an_agent_error_is_recorded_and_cleanup_still_runs():
    """It used to escape and end the session: the 8x1 lost four scenarios that way."""

    def boom(ns, entry):
        raise RuntimeError("model down")

    deps, trace = _deps(run_agent=boom)
    result = _run(deps)
    assert any(t.startswith("cleanup:") for t in trace), "the namespace is removed"
    assert result.records and result.records[0].category == "error:RuntimeError"
    assert "model down" in result.records[0].error


def test_a_budget_abort_ends_the_session_with_a_record():
    def expensive(ns, entry):
        deps.meter.add(10**6, 0)
        return {"steps": 1, "rca": {"root_cause": {"cls": "crash_oom"}}}

    deps, _ = _deps(run_agent=expensive)
    deps.meter = Meter(caps=Caps(run_tokens=100, session_tokens=10**7), model="gpt-6-luna")
    result = _run(deps)
    assert result.aborted and result.aborted.startswith("budget_exceeded")
    assert len(result.records) == 1


def test_an_existing_namespace_refuses_before_applying_anything():
    deps, trace = _deps(exists=lambda ns: True)
    with pytest.raises(RuntimeError, match="already exists"):
        _run(deps)
    assert not any(t.startswith("apply:") for t in trace)


def test_the_checklist_is_printed_by_the_caller():
    lines: list[str] = []
    deps, _ = _deps()
    _run(deps, on_plan=lines.append)
    assert lines and "02 attempt 1" in lines[0]


@pytest.mark.parametrize("fail_at", [0, 1, 2])
@pytest.mark.parametrize("label", ["first", "middle", "last"])
def test_a_staging_failure_records_a_run_and_cleans_up(tmp_path, fail_at, label):
    """Wherever the apply fails, the run ends with a record and no namespace."""
    applied: list[str] = []

    def apply(manifests):
        for i, m in enumerate(manifests):
            if i == fail_at:
                raise RuntimeError(f"apply failed at {label} manifest")
            applied.append(m["metadata"]["name"])

    deps, trace = _deps(apply=apply)
    result = _run(deps)
    assert result.aborted and result.aborted.startswith("staging_failed")
    assert result.records and result.records[0].category == "staging_failed"
    assert not result.ok, "a staging failure is not a passing smoke"
    assert any(t.startswith("cleanup:") for t in trace), "cleanup ran"
    assert any(t.startswith("record:02") for t in trace), "a record was written"
