"""One live session: apply, check, run, dry-run, record, clean up, report.

Every step is a callable so the tests drive the whole sequence with fakes. The order is
the safety order: nothing runs until the identity and fingerprint are proven, nothing
is applied until the namespace is fresh, and cleanup runs whatever happens.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from evolv.eval.cleanup import namespace_manifest
from evolv.eval.harness import (
    BudgetExceeded,
    LLMUnreachable,
    Meter,
    OutputTruncated,
    RunRecord,
    run_scenario,
)
from evolv.eval.live import Naming
from evolv.eval.precondition import require_canaries
from evolv.eval.smoke import Check, checklist, passed
from evolv.eval.stage import role_binding
from evolv.runtime import BrokerDenied


@dataclass
class Deps:
    """Everything a session needs from the outside world, injected."""

    preflight: Callable[[], list[Any]]
    exists: Callable[[str], bool]
    apply: Callable[[list[dict]], None]
    cleanup: Callable[[str], None]
    observe: Callable[[str, dict], dict]
    run_agent: Callable[[str, dict], dict]
    dry_run: Callable[[dict], dict | None]
    prompts: Callable[[], list[str]]
    record: Callable[[RunRecord], None]
    meter: Meter
    precondition_timeout_s: float = 120.0
    verify_binding: Callable[[str], Any] = lambda ns: None
    # The last node the graph reached, kept here because a record built after an abort
    # has to say how far the run got. The runner writes it; the recorder reads it.
    progress: dict = field(default_factory=dict)
    # Whether the object carrying the canary was actually fetched. A canary scan over a
    # log that never saw the canary passes for the wrong reason.
    canary_read: Callable[[str], bool] = lambda ns: False


@dataclass
class SessionResult:
    records: list[RunRecord] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    aborted: str | None = None

    @property
    def ok(self) -> bool:
        return passed(self.checks) and self.aborted is None


def run_session(
    *,
    deps: Deps,
    scenarios: list[dict],
    naming: Naming,
    run_id: str,
    caps_usd: float,
    canaries: list[str],
    canary_scan: Callable[[list[str], list[str]], list[str]],
    attempts: int = 1,
    on_plan: Callable[[str], None] | None = None,
) -> SessionResult:
    """Run every scenario `attempts` times; never leaves a namespace behind."""
    sealed = [str(entry["id"]) for entry in scenarios if entry.get("sealed")]
    if sealed:
        raise ValueError(f"sealed scenarios cannot be run: {', '.join(sealed)}")
    deps.preflight()
    result = SessionResult()
    for entry in scenarios:
        sid = str(entry["id"])
        for attempt in range(1, attempts + 1):
            ns = naming.namespace(sid)
            if deps.exists(ns):
                raise RuntimeError(f"namespace {ns} already exists; run cleanup first")
            # Namespace, then the dry-run binding, then the workloads: the grant
            # exists before anything it covers is applied.
            manifests = (
                namespace_manifest(ns, run_id),
                role_binding(ns),
                *_stage(entry, ns, run_id),
            )
            try:
                deps.apply(list(manifests))
            except Exception as exc:  # a staging failure is a result, not a traceback
                deps.cleanup(ns)
                record = RunRecord(
                    scenario=sid,
                    attempt=attempt,
                    model=deps.meter.model,
                    tokens=0,
                    usd=0.0,
                    steps=0,
                    status="failed",
                    category="staging_failed",
                )
                deps.record(record)
                result.records.append(record)
                result.aborted = f"staging_failed: {str(exc)[:200]}"
                result.checks = _checks(
                    deps, record, {}, entry, ns, caps_usd, canaries, canary_scan
                )
                return result
            try:
                # The binding exists now: prove it grants what it should, before a
                # workload is applied, and clean up if it does not.
                deps.verify_binding(ns)
                from evolv.eval.precondition import NotManifested, wait_for

                # The fault must be visible before the agent is asked about it, or a
                # slow cluster is scored as an agent failure.
                require_canaries(canaries, lambda ns=ns, e=entry: deps.observe(ns, e))
                try:
                    observed = wait_for(
                        lambda ns=ns, e=entry: deps.observe(ns, e),
                        entry.get("precondition") or {},
                        timeout_s=deps.precondition_timeout_s,
                    ).observed
                except NotManifested:
                    record = RunRecord(
                        scenario=sid,
                        attempt=attempt,
                        model=deps.meter.model,
                        tokens=0,
                        usd=0.0,
                        steps=0,
                        status="failed",
                        category="not_manifested",
                    )
                    deps.record(record)
                    result.records.append(record)
                    if on_plan is not None:
                        on_plan(f"{sid} attempt {attempt}: failed (not_manifested)")
                    continue
                try:
                    record = run_scenario(
                        sid,
                        attempt,
                        meter=deps.meter,
                        run=lambda ns=ns, e=entry: deps.run_agent(ns, e),
                        cleanup=lambda ns=ns: deps.cleanup(ns),
                        progress=deps.progress,
                        expected=entry,
                        dry_run=deps.dry_run(entry),
                    )
                except OutputTruncated as exc:
                    # Not retried: the same allowance cuts the answer off in the same place.
                    progress = deps.progress
                    record = RunRecord(
                        scenario=sid,
                        attempt=attempt,
                        model=deps.meter.model,
                        tokens=deps.meter.run_tokens,
                        usd=round(deps.meter.run_usd, 6),
                        steps=int(progress.get("steps") or 0),
                        status="failed",
                        category="output_truncated",
                        spent_usd=round(deps.meter.run_usd, 6),
                        cap_usd=deps.meter.caps.run_usd,
                        last_node=str(progress.get("node") or ""),
                        llm_calls=int(deps.meter.llm_calls),
                        requests=int(deps.meter.requests),
                        retries=int(deps.meter.retries),
                        calls=list(deps.meter.calls),
                        by_node=dict(deps.meter.by_node),
                        output_truncated=True,
                        error=str(exc),
                    )
                    deps.record(record)
                    result.records.append(record)
                    result.aborted = "output_truncated"
                    result.checks = _checks(
                        deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                    )
                    return result
                except LLMUnreachable as exc:
                    # A recorded outcome: one line, no traceback, cleanup already done.
                    progress = deps.progress
                    record = RunRecord(
                        scenario=sid,
                        attempt=attempt,
                        model=deps.meter.model,
                        tokens=deps.meter.run_tokens,
                        usd=round(deps.meter.run_usd, 6),
                        steps=int(progress.get("steps") or 0),
                        status="failed",
                        category="llm_unreachable",
                        spent_usd=round(deps.meter.run_usd, 6),
                        cap_usd=deps.meter.caps.run_usd,
                        last_node=str(progress.get("node") or ""),
                        llm_calls=int(deps.meter.llm_calls),
                        requests=int(deps.meter.requests),
                        retries=int(deps.meter.retries),
                        calls=list(deps.meter.calls),
                        by_node=dict(deps.meter.by_node),
                        error=exc.detail,
                    )
                    deps.record(record)
                    result.records.append(record)
                    result.aborted = "llm_unreachable"
                    result.checks = _checks(
                        deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                    )
                    return result
                except BudgetExceeded as exc:
                    # An aborted run still reports what it reached and what it spent.
                    record = _aborted(sid, attempt, deps, exc)
                    deps.record(record)
                    result.records.append(record)
                    result.aborted = record.category
                    result.checks = _checks(
                        deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                    )
                    return result
                except BrokerDenied as exc:
                    # The broker refused: reported as a denial, never as an error.
                    progress = deps.progress
                    record = RunRecord(
                        scenario=sid,
                        attempt=attempt,
                        model=deps.meter.model,
                        tokens=deps.meter.run_tokens,
                        usd=round(deps.meter.run_usd, 6),
                        steps=int(progress.get("steps") or 0),
                        status="failed",
                        category="broker_denied",
                        spent_usd=round(deps.meter.run_usd, 6),
                        cap_usd=deps.meter.caps.run_usd,
                        last_node=str(progress.get("node") or ""),
                        llm_calls=int(deps.meter.llm_calls),
                        requests=int(deps.meter.requests),
                        retries=int(deps.meter.retries),
                        calls=list(deps.meter.calls),
                        by_node=dict(deps.meter.by_node),
                        error=f"{exc.path}: {exc.reason}"[:300],
                    )
                    deps.record(record)
                    result.records.append(record)
                    result.checks = _checks(
                        deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                    )
                    if on_plan is not None:
                        on_plan(f"{sid} attempt {attempt}: failed (broker_denied)")
                    continue
                except Exception as exc:
                    # A node raised something the harness did not foresee: a broker 403, a
                    # bad path, a bug. Record it against this scenario and carry on — the
                    # 8x1 run lost its last four scenarios to an unforeseen 403.
                    progress = deps.progress
                    record = RunRecord(
                        scenario=sid,
                        attempt=attempt,
                        model=deps.meter.model,
                        tokens=deps.meter.run_tokens,
                        usd=round(deps.meter.run_usd, 6),
                        steps=int(progress.get("steps") or 0),
                        status="failed",
                        category=f"error:{type(exc).__name__}",
                        spent_usd=round(deps.meter.run_usd, 6),
                        cap_usd=deps.meter.caps.run_usd,
                        last_node=str(progress.get("node") or ""),
                        llm_calls=int(deps.meter.llm_calls),
                        requests=int(deps.meter.requests),
                        retries=int(deps.meter.retries),
                        calls=list(deps.meter.calls),
                        by_node=dict(deps.meter.by_node),
                        error=str(exc)[:300].replace("\n", " "),
                    )
                    deps.record(record)
                    result.records.append(record)
                    result.checks = _checks(
                        deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                    )
                    if on_plan is not None:
                        on_plan(f"{sid} attempt {attempt}: failed (error:{type(exc).__name__})")
                    continue
            finally:
                deps.cleanup(ns)  # idempotent: the second call finds nothing
            deps.record(record)
            result.records.append(record)
            if record.category.startswith("budget_exceeded"):
                result.aborted = record.category
                result.checks = _checks(
                    deps, record, observed, entry, ns, caps_usd, canaries, canary_scan
                )
                return result
            if on_plan is not None:
                on_plan(f"{sid} attempt {attempt}: {record.status} ({record.category})")
    result.checks = _checks(
        deps,
        result.records[-1] if result.records else None,
        {},
        scenarios[0] if scenarios else {},
        "",
        caps_usd,
        canaries,
        canary_scan,
    )
    return result


def _checks(
    deps: Deps,
    record: RunRecord | None,
    observed: dict,
    entry: dict,
    ns: str,
    caps_usd: float,
    canaries: list[str],
    canary_scan: Callable[[list[str], list[str]], list[Any]],
) -> list[Check]:
    prompts = deps.prompts()
    return checklist(
        record=record.as_dict() if record else None,
        prompt_log=prompts,
        canary_problems=list(canary_scan(prompts, canaries)),
        canaries=canaries,
        canary_read=deps.canary_read(ns),
        namespace_gone=not deps.exists(ns),
        spent_usd=deps.meter.session_usd,
        cap_usd=caps_usd,
        dry_run=deps.dry_run(entry),
        overshoot=deps.meter.overshoot(),
        run_spent_usd=deps.meter.run_usd,
        run_cap_usd=deps.meter.caps.run_usd,
        output_truncated=bool(getattr(deps.meter, "output_truncated", False)),
    )


def _stage(entry: dict, ns: str, run_id: str) -> list[dict]:
    """The scenario's objects, renamed for this run.

    The file is found by the namespace the scenario declares, so `expected.yaml` stays
    the single source of truth for which file belongs to which id.
    """
    from evolv.chaos import scenarios
    from evolv.eval.stage import documents, stage

    wanted = str(entry.get("namespace", ""))
    for path in scenarios():
        if any(
            str((d.get("metadata") or {}).get("name", "")) == wanted
            for d in documents(path)
            if d.get("kind") == "Namespace"
        ):
            # A file holds several scenarios: stage only this one.
            return stage(path, namespace=ns, run_id=run_id, only=str(entry["id"]))
    raise RuntimeError(f"no scenario file declares namespace {wanted!r}")


def _aborted(sid: str, attempt: int, deps: Any, exc: Any) -> RunRecord:
    """A run the caps stopped, with the numbers and the progress it had reached."""
    from evolv.eval.harness import budget_category

    last = deps.progress
    return RunRecord(
        scenario=sid,
        attempt=attempt,
        model=deps.meter.model,
        tokens=deps.meter.run_tokens,
        usd=round(deps.meter.run_usd, 6),
        steps=int(last.get("steps") or 0),
        status="aborted",
        category=budget_category(
            exc.reason,
            exc.spent if exc.spent is not None else 0.0,
            exc.cap if exc.cap is not None else 0.0,
        ),
        spent_usd=round(deps.meter.run_usd, 6),
        cap_usd=deps.meter.caps.run_usd,
        last_node=str(last.get("node") or ""),
        llm_calls=int(deps.meter.llm_calls),
        evidence=int(last.get("evidence") or 0),
    )
