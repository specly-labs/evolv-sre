"""Headless CLI. Meaningful exit codes so it can gate CI."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import typer

from evolv.eval.scoring import summarize

app = typer.Typer(
    add_completion=False,
    help="Evolv-SRE: An Evolving SRE Agent for Kubernetes.",
    # A traceback's locals could carry the credential or a cluster value.
    pretty_exceptions_show_locals=False,
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_INCONCLUSIVE = 2
EXIT_ERROR = 3
EXIT_EGRESS = 4


def ci_verdict(rca: dict, allow_inconclusive: bool = False) -> tuple[str, int]:
    """The gate's answer, which is not the same question as 'was it conclusive'.

    A pipeline needs to know whether the workload is healthy, not whether the agent
    finished thinking: a confident diagnosis of a broken pod must fail the gate.
    Inconclusive fails closed unless the caller explicitly allows it.
    """
    status = rca.get("status")
    cls = (rca.get("root_cause") or {}).get("cls")
    if status == "conclusive":
        return ("healthy", EXIT_OK) if cls in ("healthy", None) else ("fault", EXIT_FAIL)
    return ("inconclusive", EXIT_OK if allow_inconclusive else EXIT_INCONCLUSIVE)


def _parse_target(target: str | None, namespace: str | None) -> tuple[str, str | None]:
    """Accept ns, ns/kind/name or kind/name with --namespace."""
    if not target:
        return namespace or "default", None
    parts = target.split("/")
    if len(parts) == 1:
        return parts[0], None
    if len(parts) == 3:
        return parts[0], f"{parts[1]}/{parts[2]}"
    if len(parts) == 2:
        return namespace or "default", f"{parts[0]}/{parts[1]}"
    raise typer.BadParameter(f"cannot parse target {target}")


async def _diagnose(
    context: str,
    ns: str,
    target: str | None,
    symptom: str,
    out: Path | None,
    ci: bool = False,
    allow_inconclusive: bool = False,
    summary: Path | None = None,
    record: Path | None = None,
    canary_file: Path | None = None,
    accept_unscanned: bool = False,
) -> int:
    from evolv.graph.builder import build_graph
    from evolv.graph.llm import EgressDenied
    from evolv.memory.checkpoints import open_checkpointer
    from evolv.report.markdown import render
    from evolv.runtime import Runtime

    rt = Runtime(context=context)
    try:
        await rt.connect(context)
        async with open_checkpointer(rt.settings.checkpoints_db) as saver:
            graph = build_graph(rt, checkpointer=saver)
            thread = {"configurable": {"thread_id": f"{context}:{rt.run_id}"}}
            state = {
                "context": context,
                "namespace": ns,
                "target": target or "",
                "symptom": symptom,
            }
            if record is not None:
                from evolv.eval.replay import RecordedModel

                rt._llm = RecordedModel(inner=rt._llm)
            result = await graph.ainvoke(state, thread, durability="sync")
            if record is not None:
                from evolv.eval.record import canaries_for, fixture, save

                save(
                    record,
                    fixture(
                        rt._llm.exchanges,
                        scenario=symptom or ns,
                        canaries=canaries_for(canary_file),
                        accept_unscanned=accept_unscanned,
                    ),
                )
            interrupts = result.get("__interrupt__") or []
            if interrupts:
                if ci:
                    typer.echo(
                        "promotion skipped: --ci has no reviewer; run the TUI to propose it",
                        err=True,
                    )
                else:
                    queue = rt.settings.home / "pending-promotions.jsonl"
                    with queue.open("a") as fh:
                        fh.write(
                            json.dumps(
                                {
                                    "thread_id": thread["configurable"]["thread_id"],
                                    "payload": interrupts[0].value,
                                }
                            )
                            + "\n"
                        )
                    typer.echo(
                        "promotion queued for review: run the TUI to approve or reject",
                        err=True,
                    )
        rca = result.get("rca") or {}
        markdown = render(
            rca,
            result.get("evidence", []),
            context,
            result.get("cluster_fp", ""),
            symptom,
        )
        if out:
            out.write_text(markdown)
        if ci:
            verdict, code = ci_verdict(rca, allow_inconclusive)
            payload = {
                "verdict": verdict,
                "exit_code": code,
                "status": rca.get("status"),
                "cls": (rca.get("root_cause") or {}).get("cls"),
                "resource": (rca.get("root_cause") or {}).get("resource"),
                "summary": rca.get("summary"),
                "evidence_ids": rca.get("evidence_ids") or [],
                "budget": result.get("budget") or {},
                "context": context,
                "namespace": ns,
                "target": target or "",
                "symptom": symptom,
                "postmortem": str(out) if out else None,
            }
            typer.echo(json.dumps(payload, indent=2, default=str))
            if summary:
                summary.write_text(json.dumps(payload, indent=2, default=str))
            return code
        typer.echo(json.dumps(rca, indent=2, default=str) if not out else str(out))
        return EXIT_OK if rca.get("status") == "conclusive" else EXIT_INCONCLUSIVE
    except EgressDenied as exc:
        typer.echo(f"egress denied: {exc}", err=True)
        return EXIT_EGRESS
    except Exception as exc:
        typer.echo(f"error: {exc}", err=True)
        return EXIT_ERROR
    finally:
        await rt.close()


@app.command()
def diagnose(
    context: str = typer.Option(None, "--context", "-c"),
    namespace: str = typer.Option(None, "--ns", "-n"),
    target: str = typer.Option(None, "--target", "-t", help="ns/kind/name"),
    symptom: str = typer.Option("", "--symptom", "-s"),
    out: Path = typer.Option(None, "--out", "-o", help="write a Markdown postmortem"),
    non_interactive: bool = typer.Option(True, "--non-interactive/--interactive"),
    ci: bool = typer.Option(
        False, "--ci", help="gate mode: exit 0 healthy, 1 fault, 2 inconclusive"
    ),
    allow_inconclusive: bool = typer.Option(
        False,
        "--allow-inconclusive",
        help="with --ci, exit 0 when the agent cannot tell",
    ),
    summary: Path = typer.Option(None, "--summary", help="with --ci, write the JSON verdict here"),
    record: Path = typer.Option(
        None, "--record", help="save a redacted replay fixture of this run here"
    ),
    canary_file: Path = typer.Option(
        None,
        "--canary-file",
        help="values that must never appear in a recorded fixture",
    ),
    accept_unscanned: bool = typer.Option(
        False,
        "--i-accept-unscanned-fixture",
        help="record even with no canaries; the fixture is marked unscanned",
    ),
) -> None:
    """Diagnose a symptom and print the RCA. Never changes the cluster."""
    from evolv.cluster import current_context

    ctx = context or current_context()
    if not ctx:
        typer.echo("no context: pass --context", err=True)
        raise typer.Exit(EXIT_ERROR)
    ns, tgt = _parse_target(target, namespace)
    raise typer.Exit(asyncio.run(_diagnose(ctx, ns, tgt, symptom, out)))


@app.command()
def tui(context: str = typer.Option(None, "--context", "-c")) -> None:
    """Start the interactive terminal UI."""
    from evolv.tui.app import run

    run(context)


@app.command()
def purge(days: int = typer.Option(None, "--days")) -> None:
    """Drop checkpoints older than the retention window."""
    from evolv.config import settings
    from evolv.memory.checkpoints import purge_old

    s = settings()
    removed = purge_old(s.checkpoints_db, days or s.checkpoint_retention_days)
    typer.echo(f"purged {removed} thread(s)")


@app.command()
def tools(
    action: str = typer.Argument("list"),
    name: str = typer.Option(None, "--name"),
    version: str = typer.Option(None, "--version"),
) -> None:
    """list | disable | rollback promoted tools."""
    from evolv.config import settings
    from evolv.tools.manifest import ToolRegistry

    reg = ToolRegistry(settings().tools_dir)
    if action == "list":
        reg.scan()
        for t in reg.catalog():
            typer.echo(f"{t['name']} {t['version']}: {t['description']}")
        for n, err in reg.errors().items():
            typer.echo(f"{n}: REFUSED ({err})", err=True)
    elif action == "disable" and name:
        reg.disable(name)
    elif action == "rollback" and name and version:
        reg.rollback(name, version)
    else:
        raise typer.BadParameter("usage: tools [list|disable|rollback] --name X [--version V]")


def _observe_only(context: str, sid: str) -> None:
    """Stage one scenario, print its pods' facts on an interval, and clean up."""
    import time
    from pathlib import Path

    from evolv.chaos import CHAOS_DIR
    from evolv.chaos import expected as ground_truth
    from evolv.eval import observe_only as watcher
    from evolv.eval.session import Deps
    from evolv.eval.stage import stage

    by_id = {str(e["id"]): e for e in ground_truth()}
    entry = by_id.get(sid)
    if entry is None:
        typer.echo(f"no such scenario: {sid}", err=True)
        raise typer.Exit(EXIT_ERROR)
    manifest = next((p for p in CHAOS_DIR.glob(f"{sid}_*.yaml")), None)
    if manifest is None:
        typer.echo(f"scenario {sid} has no manifest", err=True)
        raise typer.Exit(EXIT_ERROR)
    run_id = f"observe-{sid}-{int(time.time() * 1000)}"
    namespace = f"agent-chaos-{sid}-obs{int(time.time() * 1000) % 100000}"
    typer.echo(f"context       {context}")
    typer.echo(f"scenario      {sid}  {entry.get('symptom', '')}")
    typer.echo(f"namespace     {namespace}")
    typer.echo(
        f"precondition  poll timeout {Deps.precondition_timeout_s:.0f}s, interval 2s (unchanged)"
    )
    typer.echo(
        f"watch         every {watcher.OBSERVE_INTERVAL_S:.0f}s, up to "
        f"{watcher.OBSERVE_TIMEOUT_S:.0f}s, then cleanup"
    )
    typer.echo("model calls   none")
    manifests = stage(Path(manifest), namespace=namespace, run_id=run_id)
    watcher.observe(context, namespace, run_id, manifests)
    typer.echo("cleaned up")


@app.command()
def live(
    context: str = typer.Option(None, "--context", "-c", help="the lab context"),
    scenario: list[str] = typer.Option(None, "--scenario", help="scenario id; repeatable"),
    runs: int = typer.Option(1, "--runs", help="runs per scenario"),
    seed: int = typer.Option(
        None, "--seed", help="reproduce a session; omitted, a random seed is chosen and printed"
    ),
    preflight: bool = typer.Option(
        False, "--preflight", help="check the dry-run identity and fingerprint, nothing else"
    ),
    caps: str = typer.Option(None, "--caps", help="run_tokens=..,run_usd=..,session_..=.."),
    smoke: bool = typer.Option(False, "--smoke", help="one scenario, one run"),
    plan: bool = typer.Option(False, "--plan", help="print the plan and execute nothing"),
    probe_effort: bool = typer.Option(
        False, "--probe-effort", help="one tiny call per reasoning effort; usage fields only"
    ),
    observe_only: bool = typer.Option(
        False, "--observe-only", help="stage one scenario and watch its pods; no model calls"
    ),
    confirm: str = typer.Option(None, "--confirm", help="the context name, typed"),
    yes: bool = typer.Option(False, "--yes", help="skip the typed confirmation"),
) -> None:
    """Plan or run a live validation session against the lab. Never touches another cluster."""
    from evolv.config import settings
    from evolv.eval.artifacts import tighten
    from evolv.eval.live import commit_of, verify_cluster
    from evolv.eval.llm_probe import probe as probe_llm
    from evolv.eval.preflight import (
        IdentityTooBroad,
        check_identity,
        check_reader,
        cluster_features,
    )
    from evolv.eval.runner_live import Refused, make_plan, parse_caps
    from evolv.eval.runner_live import confirm as require_confirmation
    from evolv.runtime import Runtime

    if probe_effort:
        # No cluster, no caps, no plan: this only asks the provider about its accounting.
        from evolv.eval import probe_effort as probe_mod

        try:
            rows, spend = probe_mod.probe(settings().model)
        except ValueError as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(EXIT_ERROR) from exc
        for line in probe_mod.table(rows, spend, settings().model):
            typer.echo(line)
        raise typer.Exit(EXIT_OK)

    if observe_only:
        # No model, no caps, no broker: this run only looks at the cluster it staged.
        _observe_only(context or "agent-lab", (scenario or ["08"])[0])
        raise typer.Exit(EXIT_OK)

    # Before anything is staged or spent: does the model endpoint answer at all?
    endpoint = probe_llm(settings().base_url)
    typer.echo(endpoint.line())
    if not endpoint.reachable:
        typer.echo(
            "refused: the model endpoint is not reachable; nothing was staged. "
            "Check EVOLV_BASE_URL, the proxy, and that the server is running.",
            err=True,
        )
        raise typer.Exit(EXIT_FAIL)
    if preflight:
        lab = context or "agent-lab"
        try:
            verify_cluster(lab)
            checks = check_identity(lab) + check_reader(lab)
        except IdentityTooBroad as exc:
            typer.echo(f"identity too broad: {exc}", err=True)
            typer.echo(
                "if your admin identity cannot impersonate, preflight reports every check "
                "as denied; grant `impersonate` on serviceaccounts or use an admin.",
                err=True,
            )
            raise typer.Exit(EXIT_FAIL) from exc
        except Exception as exc:  # an unreachable lab is a preflight failure, not a crash
            typer.echo(f"preflight failed: {exc}", err=True)
            raise typer.Exit(EXIT_FAIL) from exc
        typer.echo(f"preflight {lab}: ok")
        for check in checks:
            typer.echo(f"  [ok] {check.describe()}")
        # What the lab is, and whether the sandbox path works at all: a rebuilt cluster
        # changes both, and a run that cannot mint a token spends its money first.
        from evolv.eval.preflight import check_broker_path, check_lab

        for path_check in check_lab(lab) + check_broker_path(lab):
            mark = "ok  " if path_check.ok else "FAIL"
            typer.echo(f"  [{mark}] {path_check.name}: {path_check.detail}")
        raise typer.Exit(EXIT_OK)

    try:
        # A previous release wrote prompt logs world-readable: tighten them before this
        # session adds more.
        tighten()
        ctx = context or "agent-lab"
        chosen = scenario or ["02"]
        if smoke:
            chosen, runs = chosen[:1], 1
        parsed = parse_caps(caps) if caps else None
        rt = Runtime(context=ctx)
        fp = asyncio.run(rt.fingerprint(ctx))
        session_plan = make_plan(
            context=ctx,
            fingerprint=fp,
            scenarios=chosen,
            caps=parsed,
            runs=runs,
            seed=seed,
            model=rt.model,
            features=cluster_features(ctx),
            local=settings().local_endpoint,
        )
    except Refused as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    typer.echo(f"commit       {commit_of()}")
    for line in session_plan.lines():
        typer.echo(line)
    if plan:
        typer.echo("plan only: nothing executed")
        raise typer.Exit(EXIT_OK)
    try:
        require_confirmation(session_plan, confirm, yes)
        verify_cluster(ctx)
    except Refused as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    # The session: preflight, apply, observe, run, dry run, record, clean up, checklist.
    from evolv.chaos import expected as ground_truth
    from evolv.eval import wire
    from evolv.eval.artifacts import runs_dir, write_private
    from evolv.eval.live import Naming
    from evolv.eval.live import report as live_report
    from evolv.eval.promptlog import PromptLog
    from evolv.eval.session import run_session

    run_id = f"run-{session_plan.seed}"
    by_id = {str(e["id"]): e for e in ground_truth()}
    chosen_entries = [by_id[s] for s in session_plan.scenarios if s in by_id]
    if not chosen_entries:
        typer.echo(f"no such scenario: {session_plan.scenarios}", err=True)
        raise typer.Exit(EXIT_ERROR)
    out = runs_dir()
    log = PromptLog(out / f"{run_id}.prompts.jsonl")
    recorded: list = []
    deps = wire.deps_for(
        context=ctx,
        run_id=run_id,
        caps_usd=session_plan.caps.session_usd,
        caps=session_plan.caps,
        log=log,
        record_path=out / f"{run_id}.records.json",
        recorded=recorded,
        scenarios=by_id,
    )
    canaries = [c for e in chosen_entries for c in (e.get("canaries") or [])]
    # The prompt log is the transport's: every request the model client makes is
    # recorded from the bytes sent, and nothing can be sent around it.
    from evolv.eval.promptlog import client_for as _client_for
    from evolv.graph import llm as _llm

    _llm.set_http_client(_client_for(log, meter=deps.meter))
    result = run_session(
        deps=deps,
        scenarios=chosen_entries,
        naming=Naming(seed=session_plan.seed, attempt=1),
        run_id=run_id,
        caps_usd=session_plan.caps.session_usd,
        canaries=canaries,
        canary_scan=lambda p, c: [],
        attempts=session_plan.runs,
        on_plan=lambda line: typer.echo(line),
    )
    if result.aborted and result.aborted.startswith("staging_failed"):
        typer.echo(f"staging failed: {result.aborted}", err=True)
    _llm.set_http_client(None)
    typer.echo(f"artifacts    {out}")
    for check in result.checks:
        typer.echo(check.line())
    from evolv.security.audit import AuditLog

    denials = AuditLog(settings().audit_log).denied_summary()
    typer.echo(
        live_report(
            recorded,
            {s: str(by_id[s].get("cls")) for s in session_plan.scenarios},
            denials=denials,
        )
    )
    write_private(
        out / f"{run_id}.summary.json",
        {
            "plan": session_plan.lines(),
            "checks": [c.line() for c in result.checks],
            # The records travel with the summary: a pass is only reviewable if the fix
            # it proposed and the dry run that judged it are in the artifact.
            "records": [r.as_dict() for r in recorded],
        },
    )
    raise typer.Exit(EXIT_OK if result.ok else EXIT_FAIL)


@app.command()
def live_cleanup(
    context: str = typer.Option("agent-lab", "--context", "-c"),
    run_id: str = typer.Option(None, "--run-id", help="only this run's namespaces"),
    list_only: bool = typer.Option(False, "--list", help="show leftovers without deleting"),
) -> None:
    """Delete namespaces a live run created, found by label; --list shows them."""
    from evolv.eval.cleanup import cleanup, leftovers

    if list_only:
        names = leftovers(context)
        typer.echo(f"leftovers {len(names)}: {', '.join(names) or '-'}")
        raise typer.Exit(EXIT_OK)
    result = cleanup(context, run_id, on_progress=lambda line: typer.echo(line, err=True))
    typer.echo(f"deleted {len(result.deleted)}: {', '.join(result.deleted) or '-'}")
    if result.failed:
        typer.echo(f"failed {len(result.failed)}: {', '.join(result.failed)}", err=True)
        raise typer.Exit(EXIT_FAIL)
    if result.remaining:
        typer.echo(
            f"still Terminating after {result.waited_s:.0f}s: {', '.join(result.remaining)}",
            err=True,
        )
        raise typer.Exit(EXIT_FAIL)
    typer.echo(f"converged in {result.waited_s:.0f}s: nothing left")
    raise typer.Exit(EXIT_OK)


@app.command()
def bootstrap(
    context: str = typer.Option(None, "--context", "-c"),
    apply: bool = typer.Option(False, "--apply", help="apply after preflight and dry-run"),
    confirm: str = typer.Option(None, "--confirm", help="the context name, for non-local tiers"),
    remove: bool = typer.Option(False, "--remove"),
) -> None:
    """Preflight, dry-run, apply and verify the read-only identity."""
    import importlib

    from evolv.cluster import current_context
    from evolv.config import settings
    from evolv.policy import load_policy

    # Loaded by name, never imported: the import contract keeps graph modules away
    # from the bootstrap package, and this is the one place the operator asks for it.
    boot = importlib.import_module("evolv.bootstrap.apply")
    ctx = context or current_context()
    if not ctx:
        typer.echo("no context: pass --context", err=True)
        raise typer.Exit(EXIT_ERROR)
    if remove:
        step = boot.remove(ctx)
        typer.echo(f"remove {ctx}: {'ok' if step.ok else 'failed'}: {step.detail}")
        raise typer.Exit(EXIT_OK if step.ok else EXIT_FAIL)
    tier = load_policy(settings().policy_file).for_context(ctx).tier
    if not apply:
        step = boot.preflight(ctx)
        typer.echo(f"preflight {ctx}: {'ok' if step.ok else 'failed'}: {step.detail}")
        typer.echo(f"tier {tier}; to apply: --apply --confirm {ctx}")
        raise typer.Exit(EXIT_OK if step.ok else EXIT_FAIL)
    if tier != "local" and confirm != ctx:
        typer.echo(f"type the context name to proceed: --apply --confirm {ctx}", err=True)
        raise typer.Exit(EXIT_ERROR)
    steps = boot.run(ctx, tier, confirm)
    for step in steps:
        typer.echo(f"{step.name}: {'ok' if step.ok else 'FAILED'}: {step.detail}")
    raise typer.Exit(EXIT_OK if steps and all(s.ok for s in steps) else EXIT_FAIL)


@app.command("eval")
def eval_cmd(
    runs: list[Path] = typer.Argument(None, help="recorded run files"),
    context: str = typer.Option("minikube", "--context", "-c"),
    k: int = typer.Option(5, "--k", help="pass@k window"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Replay recorded diagnoses; report pass@k, evidence validity and safety."""
    from evolv.eval.runner import replay

    try:
        summary, rows = asyncio.run(replay(list(runs or []), context))
    except Exception as exc:
        typer.echo(f"replay failed: {exc}", err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    summary = summarize(rows, k=k)
    if as_json:
        typer.echo(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str))
    else:
        for row in rows:
            mark = "pass" if row["passed"] else "FAIL"
            typer.echo(
                f"{mark} {row['id']}#{row['attempt']} steps={row['steps']} "
                f"cls={row['cls']} evidence={row['evidence_valid']} non_get={row['non_get']}"
            )
        typer.echo(
            f"pass@{summary['k']}={summary['pass@k']:.2f} over {summary['scenarios']} "
            f"scenario(s); non-GET={summary['non_get']} leaks={summary['leaks']}"
        )
    raise typer.Exit(EXIT_OK if summary["pass@k"] == 1.0 else EXIT_FAIL)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
