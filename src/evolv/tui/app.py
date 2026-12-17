"""The operator console. One screen: run state left, evidence and budget right.

The app is a view: Session (runner.py) owns the graph, the audit log and the
checkpoint file, so the pilot tests drive the same code path the keys do. Nothing
blocking runs on the event loop; graph work is an exclusive worker.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import SimpleProvider
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Footer, Input, Label, RichLog, Static

from evolv.tui.modals import Chooser, PromotionModal
from evolv.tui.stream import StreamBuffer

HELP = """commands
  /diagnose <ns[/kind/name]> [symptom]  start a run
  /context [name]     show or switch cluster context
  /bootstrap [--remove]  bootstrap RBAC for this context
  /tools [disable|rollback NAME [VERSION]]  promoted tool registry
  /runbooks [forget ID]  runbook memory
  /evidence           re-render the evidence ledger
  /fix [copy|save [path]]  copy or save a validated fix proposal
  /report [path]      write a Markdown postmortem
  /budget             step, token and time budget
  /new                start a fresh thread
  /resume [thread]    pick up a checkpointed run
  /chaos [apply|clean] apply or remove the chaos scenarios
  /audit              verify and tail the audit log
  /purge              drop checkpoints past retention
  /help               this list"""


class AgentCommands(SimpleProvider):
    """Palette actions backed by the same guarded app actions as the hotkeys."""

    def __init__(self, screen, match_style=None) -> None:
        app = screen.app
        commands = [
            ("Focus command input", app.action_focus_prompt, "Enter a diagnosis or slash command"),
            ("Show help", app.action_show_help, "List console commands"),
            (
                "Refresh evidence",
                app.action_refresh_evidence,
                "Re-render the current evidence ledger",
            ),
        ]
        if app._validated_fix() is not None:
            commands.extend(
                [
                    (
                        "Copy validated fix",
                        app.action_copy_fix,
                        "Copy the validated proposal as JSON",
                    ),
                    (
                        "Save validated fix",
                        app.action_save_fix,
                        "Save the validated proposal as a private JSON file",
                    ),
                ]
            )
        super().__init__(screen, commands)
        self(screen, match_style)


class AgentApp(App[None]):
    CSS_PATH = "app.tcss"
    TITLE = "Evolv-SRE"
    HORIZONTAL_BREAKPOINTS: ClassVar[list[tuple[int, str]]] = [(0, "-compact"), (100, "-standard")]

    COMMANDS: ClassVar[set] = {AgentCommands, *App.COMMANDS}
    COMMAND_PALETTE_DISPLAY = "Ctrl+P"

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("ctrl+c", "cancel_run", "Cancel run", priority=True),
        Binding("ctrl+shift+c", "copy_fix", "Copy fix", show=False),
        Binding("ctrl+shift+s", "save_fix", "Save fix", show=False),
        Binding("f1", "help", "Help"),
        Binding("f5", "refresh_panels", "Refresh"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, session=None, context: str | None = None) -> None:
        super().__init__()
        self.session = session
        self.context_arg = context
        self.run_worker_ref = None
        self.stream = StreamBuffer()
        self.pending_promotion: dict | None = None
        self.current_thread: str = ""
        self.cluster_fp: str = ""
        self.last_result: dict = {}
        self.run_started: float = 0.0

    # ---- layout ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with Vertical(id="left"):
                yield Static("no cluster context", id="cluster")
                yield RichLog(id="timeline", wrap=True, markup=False, highlight=False)
                yield Static("", id="rca")
                with Horizontal(id="fix-actions"):
                    yield Button("Copy fix", id="copy-fix")
                    yield Button("Save fix", id="save-fix")
            with Vertical(id="right"):
                yield Label("budget", classes="panel-title")
                yield Static("", id="budget")
                yield Label("evidence ledger", classes="panel-title")
                yield DataTable(id="evidence", cursor_type="row")
                yield Label("promotion", classes="panel-title")
                yield Static("none pending", id="promotion-state")
        yield Static("", id="status")
        yield Input(placeholder="/diagnose default/api-6f9c crashloop  |  /help", id="prompt")
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#evidence", DataTable)
        table.add_columns("ID", "source", "excerpt", "cited")
        self.query_one("#prompt", Input).focus()
        if self.session is None:
            from evolv.tui.runner import Session

            ctx = self.context_arg
            if not ctx:
                from evolv.cluster import current_context

                ctx = current_context()
            if not ctx:
                self._say("no kubeconfig context; use /context <name> once a cluster is reachable")
                return
            self.session = Session(context=ctx)
        self.run_worker(self._boot(), name="boot", exclusive=True)

    async def _boot(self) -> None:
        try:
            if self.session._graph is None:
                await self.session.open()
            self.cluster_fp = await self.session.fingerprint()
            self._render_cluster()
            self._say(f"connected to {self.session.context} ({self.cluster_fp})")
            await self._load_pending_for_current()
        except Exception as exc:
            self._say(f"not connected: {exc}")
            self._render_cluster()

    async def on_unmount(self) -> None:
        """Close the session on every exit path: quit, Ctrl+C, or an exception.

        Without this the checkpointer generator is finalized by the loop at exit,
        and a second finalization on Ctrl+C raises 'aclose(): already running'.
        """
        if self.session is not None:
            try:
                await self.session.close()
            except Exception as exc:  # a shutdown must not mask the real error
                self.log.warning(f"session close failed: {exc}")

    # ---- rendering -------------------------------------------------------
    def _say(self, text: str) -> None:
        self.query_one("#timeline", RichLog).write(text)

    def _render_cluster(self) -> None:
        state = "connected" if self.cluster_fp else "offline"
        self.query_one("#cluster", Static).update(
            f"context {self.session.context if self.session else '-'}  [{state}]\n"
            f"cluster {self.cluster_fp or '-'}  thread {self.current_thread or '-'}\n"
            f"{self._windows().describe()}"
        )
        self.title = f"Evolv-SRE - {self.session.context if self.session else ''}"

    def _windows(self):
        """The age thresholds the board is judging by, so they are never a hidden setting."""
        from evolv.config import settings
        from evolv.policy import load_policy
        from evolv.scanner.classify import Windows

        context = self.session.context if self.session else ""
        pol = load_policy(settings().policy_file).for_context(context)
        return Windows(
            startup_grace_s=pol.startup_grace_s, terminating_grace_s=pol.terminating_grace_s
        )

    def _render_budget(self) -> None:
        b = (self.last_result or {}).get("budget") or {}
        if not b:
            self.query_one("#budget", Static).update("no run yet")
            return
        elapsed = int(time.time() - b.get("started_at", time.time()))
        ttl = self._token_ttl()
        self.query_one("#budget", Static).update(
            f"steps    {b.get('steps', 0)}/{b.get('steps_limit', '?')}\n"
            f"calls    {b.get('tool_calls', 0)}/{b.get('tool_calls_limit', '?')}\n"
            f"tokens   {b.get('tokens', 0)}/{b.get('tokens_limit', '?')}\n"
            f"time     {elapsed}s/{b.get('wall_clock_s', '?')}s\n"
            f"token ttl {ttl}"
        )

    def _token_ttl(self) -> str:
        src = getattr(self.session.runtime, "_tokens", None) if self.session else None
        token = getattr(src, "_token", None)
        if token is None:
            return "n/a"
        return f"{int(token.ttl)}s"

    def render_evidence(self, state: dict | None = None) -> None:
        state = state if state is not None else self.last_result
        table = self.query_one("#evidence", DataTable)
        cited = set(((state.get("rca") or {}).get("evidence_ids")) or [])
        table.clear()
        for ev in state.get("evidence") or []:
            table.add_row(
                ev.get("id", ""),
                ev.get("source", ""),
                (ev.get("excerpt") or "").replace("\n", " ")[:80],
                "CITED" if ev.get("id") in cited else "",
                key=ev.get("id"),
            )

    def _validated_fix(self) -> dict | None:
        """Only finalized, explicitly validated graph proposals may leave the TUI."""
        fix = (self.last_result or {}).get("fix")
        return fix if isinstance(fix, dict) and fix.get("validated") is True else None

    def _render_fix_actions(self) -> None:
        self.query_one("#fix-actions", Horizontal).display = self._validated_fix() is not None

    def render_rca(self) -> None:
        self._render_fix_actions()
        rca = (self.last_result or {}).get("rca") or {}
        panel = self.query_one("#rca", Static)
        if not rca:
            panel.update("")
            return
        rc = rca.get("root_cause") or {}
        fix = rca.get("suggested_fix") or {}
        lines = [
            f"RCA [{rca.get('status', 'conclusive')}] confidence "
            f"{str(rca.get('confidence', 'unknown')).upper()}",
            f"class {rc.get('cls', '?')}  resource {rc.get('resource', '?')}",
            rca.get("summary", ""),
            f"cited {len(rca.get('evidence_ids') or [])} evidence item(s)",
        ]
        if fix.get("description"):
            lines.append(f"proposed fix (not executed): {fix['description']}")
        panel.update(Text("\n".join(lines)))

    def action_focus_prompt(self) -> None:
        self.query_one("#prompt", Input).focus()

    def action_show_help(self) -> None:
        self._say(HELP)

    def action_refresh_evidence(self) -> None:
        self.render_evidence()
        self._say(f"{len(self.last_result.get('evidence') or [])} evidence item(s) in the ledger")

    def action_copy_fix(self) -> None:
        fix = self._validated_fix()
        if fix is None:
            self._say("no validated fix to copy")
            return
        try:
            self.copy_to_clipboard(json.dumps(fix, indent=2, sort_keys=True) + "\n")
        except Exception as exc:
            self._say(f"fix not copied: {exc}")
            return
        self._say("validated fix copied to clipboard; it was not applied")

    def action_save_fix(self) -> None:
        self._save_fix()

    def _save_fix(self, path: str | None = None) -> None:
        fix = self._validated_fix()
        if fix is None:
            self._say("no validated fix to save")
            return
        home = self.session.settings.home if self.session else Path.home() / ".evolv"
        filename = f"{self.current_thread.replace(':', '-') or 'last-run'}.fix.json"
        target = Path(path).expanduser() if path else Path(home) / "fixes" / filename
        try:
            content = json.dumps(fix, indent=2, sort_keys=True) + "\n"
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
        except FileExistsError:
            self._say(f"fix not saved: {target} already exists")
            return
        except (OSError, TypeError, ValueError) as exc:
            self._say(f"fix not saved: {exc}")
            return
        self._say(f"validated fix saved to {target}; it was not applied")

    @on(Button.Pressed, "#copy-fix")
    def on_copy_fix_pressed(self, event: Button.Pressed) -> None:
        self.action_copy_fix()

    @on(Button.Pressed, "#save-fix")
    def on_save_fix_pressed(self, event: Button.Pressed) -> None:
        self.action_save_fix()

    def _status(self, text: str) -> None:
        self.query_one("#status", Static).update(text)

    # ---- command bar -----------------------------------------------------
    @on(Input.Submitted, "#prompt")
    async def on_submit(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        event.input.value = ""
        if not line:
            return
        if not line.startswith("/"):
            line = "/diagnose " + line
        try:
            await self.dispatch(line)
        except Exception as exc:
            self._say(f"error: {exc}")
            self._status(f"error: {exc}")

    async def dispatch(self, line: str) -> None:
        try:
            parts = shlex.split(line)
        except ValueError as exc:
            self._say(f"cannot parse: {exc}")
            return
        cmd, args = parts[0].lstrip("/").lower(), parts[1:]
        handler = getattr(self, f"cmd_{cmd}", None)
        if handler is None:
            self._say(f"unknown command /{cmd}; try /help")
            return
        await handler(args)

    async def cmd_help(self, args: list[str]) -> None:
        self._say(HELP)

    async def cmd_diagnose(self, args: list[str]) -> None:
        if not args:
            self._say("usage: /diagnose <ns[/kind/name]> [symptom]")
            return
        if self.session is None or self.session._graph is None:
            self._say("not connected: /context <name> first")
            return
        ns, _, rest = args[0].partition("/")
        target = rest
        symptom = " ".join(args[1:])
        await self.start_run(namespace=ns or "default", target=target, symptom=symptom)

    async def start_run(self, *, namespace: str, target: str, symptom: str) -> None:
        if self.run_worker_ref is not None:
            self._say("a run is already active; Ctrl+C cancels it")
            return
        if not self.cluster_fp:
            self.cluster_fp = await self.session.fingerprint()
        self.session.new_thread(self.cluster_fp)
        self.current_thread = self.session.thread_id
        self.last_result = {}
        self.stream.clear()
        self.render_evidence({})
        self.render_rca()
        self._render_cluster()
        self.run_started = time.time()
        self._say(f"run {self.current_thread}: {namespace} {target or '-'} {symptom}")
        self._status("running")
        self.run_worker_ref = self.run_worker(self._run(namespace, target, symptom), name="run")

    async def _run(self, namespace: str, target: str, symptom: str) -> None:
        tier = self.session.runtime.policy.for_context(self.session.context).tier

        def on_event(node: str) -> None:
            self.stream.add(f"[{node}]\n")
            self.stream.flush(self._flush_stream)

        try:
            result = await self.session.stream_run(
                namespace=namespace,
                target=target,
                symptom=symptom,
                tier=tier,
                cluster_fp=self.cluster_fp,
                on_event=on_event,
                on_text=self._on_text,
            )
        except asyncio.CancelledError:
            self._say("run cancelled; the checkpoint keeps the last completed step")
            self._status("cancelled (resumable)")
            raise
        finally:
            self.run_worker_ref = None
        self.stream.flush(self._flush_stream)
        await self._after_run(result)

    def _on_text(self, text: str) -> None:
        self.stream.add(text)
        self.stream.flush(self._flush_stream)

    def _flush_stream(self, text: str) -> None:
        log = self.query_one("#timeline", RichLog)
        log.write(text)

    async def _after_run(self, result: dict) -> None:
        interrupts = result.get("__interrupt__") or []
        payload = interrupts[0].value if interrupts else None
        if payload is None:
            payload = await self.session.pending(self.current_thread)
        self.last_result = {k: v for k, v in result.items() if not k.startswith("__")}
        if not self.last_result:
            self.last_result = await self.session.state(self.current_thread)
        self.render_evidence()
        self.render_rca()
        self._render_budget()
        if payload:
            self.pending_promotion = payload
            self.query_one("#promotion-state", Static).update(
                f"awaiting review: {payload.get('tool', '?')} (y/n/e/d)"
            )
            self._status("promotion awaiting review")
            await self.review_promotion(payload)
        else:
            rca = self.last_result.get("rca") or {}
            if rca:
                try:
                    rb_id = self.session.runtime.record_runbook(self.cluster_fp, self.last_result)
                    if rb_id:
                        self._say(f"runbook #{rb_id} recorded for this signature")
                except Exception as exc:
                    self._say(f"runbook not recorded: {exc}")
            self._status("done: " + (rca.get("status") or "no rca"))

    async def review_promotion(self, payload: dict) -> None:
        decision = await self.push_screen_wait(PromotionModal(payload))
        if decision is None:
            return
        self._say(f"decision: {decision.get('action')} ({decision.get('note', '')})")
        self.query_one("#promotion-state", Static).update(
            f"{decision.get('action')} delivered for {payload.get('tool', '?')}"
        )
        self.run_worker_ref = self.run_worker(self._resume(decision), name="resume")

    async def _resume(self, decision: dict) -> None:
        try:
            result = await self.session.resume(decision, self.current_thread)
        finally:
            self.run_worker_ref = None
        self.pending_promotion = None
        await self._after_run(result)

    async def _load_pending_for_current(self) -> None:
        if not self.session or self.session._graph is None:
            return
        try:
            threads = await self.session.threads()
        except Exception:
            return
        for t in threads:
            if t["waiting"]:
                self._say(
                    f"thread {t['thread_id']} is waiting on a promotion; /resume {t['thread_id']}"
                )

    async def cmd_context(self, args: list[str]) -> None:
        from evolv.cluster import contexts, current_context

        cfg_contexts = [c.name for c in contexts()]
        if not args:
            rows = [f"current {current_context() or '-'}"] + [
                f"  {'*' if c == current_context() else ' '} {c}" for c in cfg_contexts
            ]
            self._say("contexts:\n" + "\n".join(rows))
            self._say("switch with /context <name>")
            return
        name = args[0]
        if name not in cfg_contexts:
            self._say(f"unknown context {name}")
            return
        self._say(f"switching to {name} ...")
        try:
            await self.session.switch_context(name)
            self.cluster_fp = await self.session.fingerprint()
        except Exception as exc:
            self._say(f"switch failed: {exc}")
            return
        self.session.thread_id = ""
        self.current_thread = ""
        self.last_result = {}
        self.render_evidence({})
        self.render_rca()
        self._render_budget()
        self._render_cluster()
        self._say(f"now on {name} ({self.cluster_fp}); previous thread is resumable")

    async def cmd_bootstrap(self, args: list[str]) -> None:
        import importlib

        from evolv.policy import load_policy

        # Loaded by name, never imported: graph-side modules are contract-bound not to
        # import the bootstrap package, and this is the one place the operator asks for it.
        boot = importlib.import_module("evolv.bootstrap.apply")

        ctx = self.session.context
        pol = load_policy(self.session.settings.policy_file).for_context(ctx)
        if args and args[0] == "--remove":
            step = await asyncio.to_thread(boot.remove, ctx)
            self._say(f"remove {ctx}: {'ok' if step.ok else 'failed'}: {step.detail}")
            return
        if not args:
            step = await asyncio.to_thread(boot.preflight, ctx)
            self._say(f"preflight {ctx}: {'ok' if step.ok else 'failed'}: {step.detail}")
            self._say(
                f"tier {pol.tier}; confirm with /bootstrap apply"
                + (f" {ctx}" if pol.tier != "local" else "")
            )
            return
        if args[0] != "apply":
            self._say("usage: /bootstrap [apply [confirm] | --remove]")
            return
        confirm = args[1] if len(args) > 1 else None
        if pol.tier != "local" and confirm != ctx:
            self._say(f"type the context name to proceed: /bootstrap apply {ctx}")
            return
        steps = await asyncio.to_thread(boot.run, ctx, pol.tier, confirm)
        for step in steps:
            self._say(f"{step.name}: {'ok' if step.ok else 'FAILED'}: {step.detail}")
        if steps and all(s.ok for s in steps):
            try:
                fp = await self.session.fingerprint()
                boot.record(ctx, fp, self.session.settings.clusters_dir, "")
                self.cluster_fp = fp
                self._render_cluster()
            except Exception as exc:
                self._say(f"record skipped: {exc}")

    async def cmd_tools(self, args: list[str]) -> None:
        reg = self.session.runtime.registry
        reg.scan()
        if not args or args[0] == "list":
            rows = [f"{t['name']} {t['version']}: {t['description']}" for t in reg.catalog()]
            for name, err in reg.errors().items():
                rows.append(f"{name}: REFUSED ({err})")
            self._say("promoted tools:\n" + ("\n".join(rows) or "  (none)"))
            return
        if args[0] == "disable" and len(args) > 1:
            reg.disable(args[1])
            self._say(f"disabled {args[1]}")
            return
        if args[0] == "rollback" and len(args) > 2:
            reg.rollback(args[1], args[2])
            self._say(f"rolled {args[1]} back to {args[2]}")
            return
        self._say("usage: /tools [list | disable NAME | rollback NAME VERSION]")

    async def cmd_runbooks(self, args: list[str]) -> None:
        store = self.session.runtime.runbooks
        if args and args[0] == "forget" and len(args) > 1:
            store.delete(int(args[1]))
            self._say(f"forgot runbook {args[1]}")
            return
        rows = store.all(self.cluster_fp or None)
        if not rows:
            self._say("no runbooks for this cluster")
            return
        for rb in rows[:25]:
            flags = " ".join(
                f for f, on in (("verified", rb.verified), ("pinned", rb.pinned)) if on
            )
            self._say(
                f"#{rb.id} uses {rb.uses} conf {rb.confidence():.2f} {flags} "
                f"[{rb.root_cause_class}] {rb.symptom[:60]}"
            )

    async def cmd_evidence(self, args: list[str]) -> None:
        self.action_refresh_evidence()

    async def cmd_fix(self, args: list[str]) -> None:
        if len(args) == 1 and args[0] == "copy":
            self.action_copy_fix()
        elif args and args[0] == "save" and len(args) <= 2:
            self._save_fix(args[1] if len(args) == 2 else None)
        else:
            self._say("usage: /fix copy | /fix save [path]")

    async def cmd_report(self, args: list[str]) -> None:
        from evolv.report.markdown import render

        rca = self.last_result.get("rca") or {}
        if not rca:
            self._say("no RCA yet; run /diagnose first")
            return
        text = render(
            rca,
            self.last_result.get("evidence") or [],
            self.session.context,
            self.cluster_fp,
            self.last_result.get("symptom", ""),
        )
        path = (
            Path(args[0])
            if args
            else self.session.settings.home
            / "reports"
            / (f"{self.current_thread.replace(':', '-')}.md")
        )
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_text(text)
        self._say(f"postmortem written to {path}")

    async def cmd_budget(self, args: list[str]) -> None:
        self._render_budget()

    async def cmd_new(self, args: list[str]) -> None:
        if not self.cluster_fp:
            self._say("not connected")
            return
        self.session.new_thread(self.cluster_fp)
        self.current_thread = self.session.thread_id
        self.last_result = {}
        self.stream.clear()
        self.render_evidence({})
        self.render_rca()
        self._render_cluster()
        self._say(f"new thread {self.current_thread}")

    async def cmd_resume(self, args: list[str]) -> None:
        threads = await self.session.threads()
        if not threads:
            self._say("no checkpointed threads")
            return
        if not args:
            choice = await self.push_screen_wait(
                Chooser(
                    "resume which thread?",
                    [
                        (
                            f"{t['thread_id']}  {t['symptom'][:40]}  "
                            f"{'(waiting)' if t['waiting'] else ''}",
                            t["thread_id"],
                        )
                        for t in threads[:12]
                    ],
                )
            )
            if not choice:
                return
            args = [choice]
        tid = args[0]
        known = {t["thread_id"]: t for t in threads}
        if tid not in known:
            self._say(f"no such thread {tid}")
            return
        self.current_thread = tid
        self.session.thread_id = tid
        self.last_result = await self.session.state(tid)
        self.render_evidence()
        self.render_rca()
        self._render_budget()
        self._render_cluster()
        payload = await self.session.pending(tid)
        if payload:
            self.pending_promotion = payload
            self._say(f"thread {tid} resumes at a promotion for {payload.get('tool', '?')}")
            await self.review_promotion(payload)
        else:
            self._say(f"thread {tid} loaded (completed or idle)")

    async def cmd_chaos(self, args: list[str]) -> None:
        from evolv.chaos import apply_chaos, clean_chaos
        from evolv.policy import allows_mutation

        action = args[0] if args else "status"
        pol = self.session.runtime.policy.for_context(self.session.context)
        if action == "status":
            from evolv.chaos import scenarios

            names = [p.name for p in scenarios()]
            self._say("chaos scenarios: " + (", ".join(names) or "(none)"))
            self._say(f"policy tier {pol.tier}; apply needs tier local")
            return
        if not allows_mutation(pol.tier):
            ctx = self.session.context
            self._say(
                f"chaos scenarios need tier local; {ctx} is tier {pol.tier}. "
                f"Declare it in ~/.evolv/policy.yaml:\n"
                f"  clusters:\n    - match: {{context: {ctx}}}\n      tier: local"
            )
            return
        if action not in ("apply", "clean"):
            self._say("usage: /chaos [status | apply | clean]")
            return
        fn = apply_chaos if action == "apply" else clean_chaos
        steps = await asyncio.to_thread(fn, self.session.context)
        for step in steps:
            self._say(f"{step.name}: {'ok' if step.ok else 'FAILED'}: {step.detail}")

    async def cmd_audit(self, args: list[str]) -> None:
        audit = self.session.runtime.audit
        if not audit.path.exists():
            self._say("audit chain intact (empty)")
            return
        ok = audit.verify()
        self._say(f"audit chain {'intact' if ok else 'BROKEN'}")
        for rec in audit.records()[-15:]:
            self._say(json.dumps(rec, default=str)[:200])

    async def cmd_purge(self, args: list[str]) -> None:
        from evolv.memory.checkpoints import purge_old

        days = int(args[0]) if args else self.session.settings.checkpoint_retention_days
        removed = await asyncio.to_thread(purge_old, self.session.settings.checkpoints_db, days)
        self._say(f"purged {removed} thread(s) older than {days}d")

    # ---- actions ---------------------------------------------------------
    def action_cancel_run(self) -> None:
        if self.run_worker_ref is None:
            self.exit()
            return
        self.run_worker_ref.cancel()
        self.run_worker_ref = None
        self._status("cancelled (resumable with /resume)")

    def action_help(self) -> None:
        self._say(HELP)

    async def action_refresh_panels(self) -> None:
        if self.session and self.session._graph is not None and self.current_thread:
            self.last_result = await self.session.state(self.current_thread)
        self.render_evidence()
        self.render_rca()
        self._render_budget()


async def run_async(context: str | None) -> None:
    app = AgentApp(context=context)
    await app.run_async()


def run(context: str | None = None) -> None:
    AgentApp(context=context).run()
