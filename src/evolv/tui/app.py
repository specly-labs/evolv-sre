"""The tabbed operator console for triage, runs, reports, evidence, and tools.

The app is a view: Session (runner.py) owns the graph, audit log, and checkpoint
file, so pilot tests drive the same code path as keyboard use. Graph work is an
exclusive worker; blocking work never runs on the event loop.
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
from textual.command import CommandListItem, SimpleProvider
from textual.containers import Horizontal
from textual.widgets import (
    Button,
    DataTable,
    Input,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from evolv.scanner.model import Finding
from evolv.tui.modals import Chooser, PromotionModal
from evolv.tui.stream import StreamBuffer

MAX_FINDING_ROWS = 500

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
        commands: list[CommandListItem] = [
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
                        "Copy the active validated Fix section",
                    ),
                    (
                        "Save validated fix",
                        app.action_save_fix,
                        "Save the active Fix section as a private text file",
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
        Binding("ctrl+q", "quit_or_cancel", "Quit"),
        Binding("q", "quit_or_cancel", "Quit / cancel"),
        Binding("ctrl+c", "copy_fix", "Copy fix"),
        Binding("c", "copy_fix", "Copy fix"),
        Binding("s", "save_fix", "Save fix"),
        Binding("r", "refresh_panels", "Refresh"),
        Binding("n", "focus_filter", "Namespace", show=False),
        Binding("h", "toggle_healthy", "Healthy", show=False),
        Binding("o", "cycle_sort", "Sort", show=False),
        Binding("v", "toggle_verbose", "Verbosity", show=False),
        Binding("space", "select_finding", "Select", show=False),
        Binding("escape", "escape_view", "Back / cancel"),
        Binding("left", "previous_fix_section", "Fix section", show=False),
        Binding("right", "next_fix_section", "Fix section", show=False),
        Binding("1", "tab_triage", show=False, priority=True),
        Binding("2", "tab_run", show=False, priority=True),
        Binding("3", "tab_report", show=False, priority=True),
        Binding("4", "tab_evidence", show=False, priority=True),
        Binding("5", "tab_tools", show=False, priority=True),
        Binding("tab", "next_tab", "Next tab", priority=True),
        Binding("shift+tab", "previous_tab", "Previous tab", priority=True),
        Binding("/", "focus_prompt", "Command"),
        Binding("?", "show_help", "Help"),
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
        self.findings: dict[str, Finding] = {}
        self.selected_findings: set[str] = set()
        self.namespace_filter = ""
        self.include_healthy = False
        self.sort_mode = 0
        self.verbose = False
        self._scanning = False
        self.run_started: float = 0.0

    # ---- layout ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static("no cluster context", id="cluster")
        with TabbedContent(initial="triage-tab", id="views"):
            with TabPane("Triage", id="triage-tab"):
                yield DataTable(id="findings", cursor_type="row")
                yield Input(placeholder="Filter namespace (empty = all)", id="namespace-filter")
            with TabPane("Run", id="run-tab"):
                yield RichLog(id="timeline", wrap=True, markup=False, highlight=False)
                yield Static("", id="rca")
                yield Static("", id="budget")
                yield Static("none pending", id="promotion-state")
            with TabPane("Report", id="report-tab"):
                yield RichLog(id="report-view", wrap=True, markup=False, highlight=False)
                with TabbedContent(initial="patch-section", id="fix-tabs"):
                    with TabPane("Patch", id="patch-section"):
                        yield RichLog(id="fix-patch", wrap=True, markup=False, highlight=False)
                    with TabPane("Commands", id="commands-section"):
                        yield RichLog(id="fix-commands", wrap=True, markup=False, highlight=False)
                    with TabPane("Verify", id="verify-section"):
                        yield RichLog(id="fix-verify", wrap=True, markup=False, highlight=False)
                    with TabPane("Rollback", id="rollback-section"):
                        yield RichLog(id="fix-rollback", wrap=True, markup=False, highlight=False)
                with Horizontal(id="fix-actions"):
                    yield Button("Copy fix", id="copy-fix")
                    yield Button("Save fix", id="save-fix")
            with TabPane("Evidence", id="evidence-tab"):
                yield DataTable(id="evidence", cursor_type="row")
                yield RichLog(id="evidence-detail", wrap=True, markup=False, highlight=False)
            with TabPane("Tools", id="tools-tab"):
                yield DataTable(id="tools", cursor_type="row")
        yield Static("", id="status")
        yield Input(placeholder="/diagnose ns/kind/name symptom  |  /help", id="prompt")
        yield Static("", id="key-hint")

    async def on_mount(self) -> None:
        table = self.query_one("#evidence", DataTable)
        table.add_columns("ID", "source", "excerpt", "cited")
        findings = self.query_one("#findings", DataTable)
        findings.add_columns(
            "SEV", "NAMESPACE", "WORKLOAD", "ISSUE", "DETAIL", "COUNT", "STATE", "SEL"
        )
        tools = self.query_one("#tools", DataTable)
        tools.add_columns("TIER", "NAME", "VERSION", "DESCRIPTION")
        findings.focus()
        self._footer_hint()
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
        self.set_interval(10, self.action_refresh_findings)

    async def _boot(self) -> None:
        try:
            if self.session._graph is None:
                await self.session.open()
            self.cluster_fp = await self.session.fingerprint()
            self._render_cluster()
            self._say(f"connected to {self.session.context} ({self.cluster_fp})")
            await self._load_pending_for_current()
            await self.refresh_findings()
            await self._render_tools()
        except Exception as exc:
            self._say(f"not connected: {exc}")
            self._render_cluster()

    async def refresh_findings(self) -> None:
        """Refresh deterministic findings; every object read goes through Runtime.fetch/GET."""
        if not self.session or self.session._graph is None:
            return
        from evolv.scanner.scan import scan
        from evolv.scanner.snapshot import triage_snapshot

        if self._scanning:
            return
        self._scanning = True
        table = self.query_one("#findings", DataTable)
        cursor_key = (
            table.coordinate_to_cell_key(table.cursor_coordinate).row_key
            if table.row_count
            else None
        )
        self._status("scanning namespaces via broker GET …")
        try:
            namespaces, token = [], None
            while True:
                query = "?limit=500" + (f"&continue={token}" if token else "")
                listing = await self.session.runtime.fetch("/api/v1/namespaces" + query)
                namespaces.extend(
                    str((item.get("metadata") or {}).get("name") or "")
                    for item in listing.get("items") or []
                )
                token = (listing.get("metadata") or {}).get("continue")
                if not token:
                    break
            if self.namespace_filter:
                namespaces = [n for n in namespaces if self.namespace_filter.lower() in n.lower()]
            results: list[Finding] = []
            known = {book.signature for book in self.session.runtime.runbooks.all(self.cluster_fp)}
            for namespace in namespaces:
                snapshot = await triage_snapshot(self.session.runtime.fetch, namespace)
                namespace_findings = scan(
                    snapshot, self.cluster_fp, self.session.runtime.windows_for()
                )
                if self.include_healthy:
                    from evolv.refs import ObjRef
                    from evolv.scanner.model import Finding

                    for kind, workloads in (
                        ("Deployment", snapshot.deployments),
                        ("StatefulSet", snapshot.statefulsets),
                        ("DaemonSet", snapshot.daemonsets),
                    ):
                        for workload in workloads:
                            desired = int(workload.get("replicas") or 0)
                            if desired and int(workload.get("ready") or 0) >= desired:
                                ref = ObjRef(
                                    kind=kind,
                                    name=workload["name"],
                                    namespace=namespace,
                                    uid=workload.get("uid", ""),
                                )
                                namespace_findings.append(
                                    Finding.build(
                                        cluster_fp=self.cluster_fp,
                                        issue="healthy",
                                        workload=ref,
                                        detail=f"{desired}/{desired} Ready",
                                        signature="healthy:Ready",
                                    )
                                )
                for finding in namespace_findings:
                    state = "known" if finding.signature in known else finding.state
                    if self.last_result.get("signature") == finding.signature:
                        state = "diagnosed"
                    results.append(finding.model_copy(update={"state": state}))
            rank = {"CRIT": 0, "WARN": 1, "INFO": 2}
            if self.sort_mode == 1:
                results.sort(key=lambda f: (f.namespace, f.workload.name, f.issue))
            elif self.sort_mode == 2:
                results.sort(key=lambda f: f.since)
            else:
                results.sort(
                    key=lambda f: (rank[f.severity], f.since, f.namespace, f.workload.name)
                )
            total_findings = len(results)
            results = results[:MAX_FINDING_ROWS]
            self.findings = {finding.id: finding for finding in results}
            table.clear()
            for finding in results:
                table.add_row(
                    finding.severity,
                    finding.namespace,
                    f"{finding.workload.kind}/{finding.workload.name}",
                    finding.issue,
                    finding.detail,
                    str(finding.count),
                    finding.state,
                    "✓" if finding.id in self.selected_findings else "",
                    key=finding.id,
                )
            if cursor_key is not None and table.row_count:
                try:
                    table.move_cursor(row=table.get_row_index(cursor_key))
                except Exception:
                    table.move_cursor(row=0)
            label = (
                f"showing {len(results)} of {total_findings} findings"
                if total_findings > len(results)
                else f"{len(results)} findings"
            )
            self._status(f"{label} · refreshed just now · reads via broker GET")
        except Exception as exc:
            self._status(f"triage refresh failed: {exc}")
        finally:
            self._scanning = False

    async def _render_tools(self) -> None:
        if not self.session or not self.session._graph:
            return
        table = self.query_one("#tools", DataTable)
        table.clear()
        for tier, entries in (await self.session.runtime.catalog()).items():
            for item in entries:
                table.add_row(
                    tier.upper(),
                    item.get("name", ""),
                    item.get("version", ""),
                    item.get("description", ""),
                )

    @on(DataTable.RowSelected, "#findings")
    async def on_finding_selected(self, event: DataTable.RowSelected) -> None:
        finding = self.findings.get(str(event.row_key.value))
        if finding is None:
            return
        selected = sorted(self.selected_findings)
        related = [self.findings[key] for key in selected if key in self.findings]
        if finding.id not in self.selected_findings:
            related = [finding]
        namespace = finding.namespace
        targets = [f"{item.workload.kind.lower()}/{item.workload.name}" for item in related]
        self._switch_tab("run-tab")
        symptom = "Investigate findings: " + ", ".join(
            f"{item.namespace}/{item.workload.kind}/{item.workload.name} ({item.issue})"
            for item in related
        )
        await self.start_run(namespace=namespace, target=targets[0], symptom=symptom)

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

    @on(DataTable.RowSelected, "#evidence")
    def on_evidence_selected(self, event: DataTable.RowSelected) -> None:
        evidence_id = str(event.row_key.value)
        evidence = next(
            (
                item
                for item in self.last_result.get("evidence") or []
                if item.get("id") == evidence_id
            ),
            None,
        )
        detail = self.query_one("#evidence-detail", RichLog)
        detail.clear()
        if evidence is None:
            return
        detail.write(json.dumps(evidence, indent=2, ensure_ascii=False))

    def _type_in_input(self, text: str) -> bool:
        if isinstance(self.focused, Input):
            self.focused.insert_text_at_cursor(text)
            return True
        return False

    def _numeric_tab(self, key: str, tab: str) -> None:
        if isinstance(self.focused, Input):
            self.focused.insert_text_at_cursor(key)
        else:
            self._switch_tab(tab)

    def action_tab_triage(self) -> None:
        self._numeric_tab("1", "triage-tab")

    def action_tab_run(self) -> None:
        self._numeric_tab("2", "run-tab")

    def action_tab_report(self) -> None:
        self._numeric_tab("3", "report-tab")

    def action_tab_evidence(self) -> None:
        self._numeric_tab("4", "evidence-tab")

    def action_tab_tools(self) -> None:
        self._numeric_tab("5", "tools-tab")

    def _footer_hint(self) -> None:
        """Only advertise keys that work in the current view; never more than six."""
        if not self.is_mounted:
            return
        active = self.query_one("#views", TabbedContent).active
        hints = {
            "triage-tab": (
                "↑↓ move · Enter diagnose · Space select · n namespace · h healthy · ? help"
            ),
            "run-tab": "Tab next view · / command · ? help · Ctrl+Q quit",
            "report-tab": "←→ Fix section · c copy · s save · r export · ? help",
            "evidence-tab": "↑↓ move · Enter inspect · r refresh · Tab next · ? help",
            "tools-tab": "↑↓ move · r refresh · Tab next · / command · ? help",
        }
        self.query_one("#key-hint", Static).update(
            hints.get(active, "Tab switch view · / command · ? help")
        )

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        self._footer_hint()

    def _switch_tab(self, tab: str) -> None:
        self.query_one("#views", TabbedContent).active = tab
        focus_targets = {
            "triage-tab": "#findings",
            "run-tab": "#timeline",
            "report-tab": "#report-view",
            "evidence-tab": "#evidence",
            "tools-tab": "#tools",
        }
        self.query_one(focus_targets[tab]).focus()
        self._footer_hint()

    def action_next_tab(self) -> None:
        tabs = ["triage-tab", "run-tab", "report-tab", "evidence-tab", "tools-tab"]
        active = self.query_one("#views", TabbedContent).active
        self._switch_tab(tabs[(tabs.index(active) + 1) % len(tabs)])

    def action_previous_tab(self) -> None:
        tabs = ["triage-tab", "run-tab", "report-tab", "evidence-tab", "tools-tab"]
        active = self.query_one("#views", TabbedContent).active
        self._switch_tab(tabs[(tabs.index(active) - 1) % len(tabs)])

    def action_focus_filter(self) -> None:
        if self._type_in_input("n"):
            return
        self._switch_tab("triage-tab")
        self.query_one("#namespace-filter", Input).focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "namespace-filter":
            self.namespace_filter = event.value.strip()
            await self.refresh_findings()
            self.query_one("#findings", DataTable).focus()

    async def action_refresh_findings(self) -> None:
        await self.refresh_findings()

    def action_toggle_healthy(self) -> None:
        if self._type_in_input("h"):
            return
        self.include_healthy = not self.include_healthy
        self.run_worker(self.refresh_findings(), name="triage-refresh")

    def action_cycle_sort(self) -> None:
        if self._type_in_input("o"):
            return
        self.sort_mode = (self.sort_mode + 1) % 3
        self.run_worker(self.refresh_findings(), name="triage-refresh")

    def action_select_finding(self) -> None:
        table = self.query_one("#findings", DataTable)
        if not table.row_count:
            return
        key = str(table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value)
        if key in self.selected_findings:
            self.selected_findings.remove(key)
        else:
            self.selected_findings.add(key)
        finding = self.findings.get(key)
        if finding:
            self._status(
                f"{len(self.selected_findings)} selected · "
                f"{finding.namespace}/{finding.workload.name}"
            )

    def render_report(self) -> None:
        from evolv.report.markdown import render

        rca = (self.last_result or {}).get("rca") or {}
        report = self.query_one("#report-view", RichLog)
        report.clear()
        if rca:
            report.write(
                render(
                    rca,
                    self.last_result.get("evidence") or [],
                    self.session.context if self.session else "",
                    self.cluster_fp,
                    self.last_result.get("symptom", ""),
                )
            )
        else:
            report.write("No completed report yet. Diagnose a finding from Triage.")
        fix = self._validated_fix() or {}
        target = fix.get("target") or {}
        values = {
            "patch-section": (
                f"{target.get('kind', '')}/{target.get('name', '')} · resourceVersion "
                f"{target.get('resource_version', '?')}\n" + self._patch_content(fix)
            ),
            "commands-section": "\n".join(
                fix.get("operator_steps")
                or [fix.get("dry_run_command") or "Patch is proposed only; no command is executed."]
            ),
            "verify-section": "\n".join(fix.get("verify") or ["No verification steps"]),
            "rollback-section": "\n".join(fix.get("rollback") or ["No rollback steps"]),
        }
        for section, value in values.items():
            log_id = {
                "patch-section": "fix-patch",
                "commands-section": "fix-commands",
                "verify-section": "fix-verify",
                "rollback-section": "fix-rollback",
            }[section]
            log = self.query_one(f"#{log_id}", RichLog)
            log.clear()
            log.write(
                value if fix else "No validated fix proposal; nothing can be copied or saved."
            )
        self._render_fix_actions()

    def _validated_fix(self) -> dict | None:
        """Only finalized, explicitly validated graph proposals may leave the TUI."""
        fix = (self.last_result or {}).get("fix")
        return fix if isinstance(fix, dict) and fix.get("validated") is True else None

    @staticmethod
    def _patch_content(fix: dict) -> str:
        return fix.get("diff") or (
            json.dumps(fix.get("patch") or fix.get("new_manifest"), indent=2)
            if fix.get("patch") is not None or fix.get("new_manifest") is not None
            else fix.get("detail")
            or fix.get("operator_action")
            or fix.get("derivation")
            or "No patch; review operator steps."
        )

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

    def _active_fix_section(self) -> tuple[str, str]:
        fix = self._validated_fix() or {}
        section = self.query_one("#fix-tabs", TabbedContent).active
        if section == "patch-section":
            text = self._patch_content(fix)
        elif section == "commands-section":
            text = "\n".join(
                fix.get("operator_steps") or [fix.get("dry_run_command") or "No operator command"]
            )
        elif section == "verify-section":
            text = "\n".join(fix.get("verify") or ["No verification steps"])
        else:
            text = "\n".join(fix.get("rollback") or ["No rollback steps"])
        return section.removesuffix("-section"), text

    def _cycle_fix_section(self, direction: int) -> None:
        tabs = ["patch-section", "commands-section", "verify-section", "rollback-section"]
        view = self.query_one("#fix-tabs", TabbedContent)
        view.active = tabs[(tabs.index(view.active) + direction) % len(tabs)]
        self._footer_hint()

    def action_previous_fix_section(self) -> None:
        if isinstance(self.focused, Input):
            self.focused.action_cursor_left()
        elif self.query_one("#views", TabbedContent).active == "report-tab":
            self._cycle_fix_section(-1)
        else:
            self.action_previous_tab()

    def action_next_fix_section(self) -> None:
        if isinstance(self.focused, Input):
            self.focused.action_cursor_right()
        elif self.query_one("#views", TabbedContent).active == "report-tab":
            self._cycle_fix_section(1)
        else:
            self.action_next_tab()

    def action_toggle_verbose(self) -> None:
        if self._type_in_input("v"):
            return
        self.verbose = not self.verbose
        self._status("debug raw model output " + ("enabled" if self.verbose else "disabled"))

    async def action_quit_or_cancel(self) -> None:
        if self.run_worker_ref is None:
            self.exit()
            return
        choice = await self.push_screen_wait(
            Chooser(
                "A run is active. Cancel it and keep its checkpoint?",
                [("Cancel run (checkpoint remains resumable)", "cancel"), ("Keep running", "stay")],
            )
        )
        if choice == "cancel":
            self.run_worker_ref.cancel()

    async def action_escape_view(self) -> None:
        if self.run_worker_ref is not None:
            await self.action_quit_or_cancel()
            return
        self._switch_tab("triage-tab")
        self.query_one("#findings", DataTable).focus()

    def action_focus_prompt(self) -> None:
        prompt = self.query_one("#prompt", Input)
        prompt.focus()
        prompt.insert_text_at_cursor("/")
        prompt.call_after_refresh(
            lambda: setattr(prompt, "selection", type(prompt.selection).cursor(len(prompt.value)))
        )

    def action_show_help(self) -> None:
        self._switch_tab("run-tab")
        self._say(
            "Keymap: Tab/Shift+Tab or 1–5 switch views; ↑/↓ move; Enter diagnose/inspect; "
            "Space select; / opens commands; n namespace; h healthy; o sort; "
            "←/→ Fix section; c copy and s save active Fix section; r refresh/export; "
            "v debug output; Ctrl+P palette; Esc back/confirm cancel; q quit or confirm cancel; "
            "Ctrl+Q quit; Ctrl+C copies and never cancels."
        )

    def action_refresh_evidence(self) -> None:
        self.render_evidence()
        self._say(f"{len(self.last_result.get('evidence') or [])} evidence item(s) in the ledger")

    def action_copy_fix(self) -> None:
        fix = self._validated_fix()
        if fix is None:
            self._say("no validated fix to copy")
            return
        _, content = self._active_fix_section()
        try:
            self.copy_to_clipboard(content + "\n")
        except Exception as exc:
            self._say(f"clipboard unavailable ({exc}); saving the validated Fix section instead")
            self._save_fix()
            return
        self._status("active validated Fix section copied; it was not applied")

    def action_save_fix(self) -> None:
        self._save_fix()

    def _save_fix(self, path: str | None = None) -> None:
        fix = self._validated_fix()
        if fix is None:
            self._say("no validated fix to save")
            return
        home = self.session.settings.home if self.session else Path.home() / ".evolv"
        section, content = self._active_fix_section()
        filename = f"{self.current_thread.replace(':', '-') or 'last-run'}.fix-{section}.txt"
        target = Path(path).expanduser() if path else Path(home) / "fixes" / filename
        try:
            content = content + "\n"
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
        self._switch_tab("run-tab")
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
        self._switch_tab("run-tab")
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
            labels = {
                "triage_and_plan": "Reading cluster evidence",
                "execute_tools": "Checking targeted evidence",
                "validate_findings": "Validating citations and findings",
                "propose_fix": "Validating proposed fix against live state",
                "reflect": "Checking report completeness",
                "report": "Building report",
            }
            self.stream.add((labels.get(node) or "Investigation step completed") + "\n")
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
        """Raw model tokens are available only after an explicit debug-mode opt-in."""
        if self.verbose:
            self.query_one("#timeline", RichLog).write(text)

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
                f"awaiting review: {payload.get('tool', '?')} "
                "(a approve · e edit · r reject · d defer)"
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
            self.render_report()
            self._status("done: " + (rca.get("status") or "no rca"))
            self._switch_tab("report-tab")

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
        active = self.query_one("#views", TabbedContent).active
        if active == "report-tab":
            await self.cmd_report([])
            return
        await self.refresh_findings()
        if self.session and self.session._graph is not None and self.current_thread:
            self.last_result = await self.session.state(self.current_thread)
        self.render_evidence()
        self.render_rca()
        self._render_budget()
        await self._render_tools()


async def run_async(context: str | None) -> None:
    app = AgentApp(context=context)
    await app.run_async()


def run(context: str | None = None) -> None:
    AgentApp(context=context).run()
