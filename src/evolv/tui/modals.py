"""Modals: tool promotion review and a generic chooser.

Promotion rules (spec 9): y approve, n reject, e edit in $EDITOR, d defer. Approval
is refused here, in the view, when a gate failed, so the operator sees why rather
than learning it from the graph's route.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Label, Static


def _gate_line(name: str, value: str) -> str:
    mark = "PASS" if value.startswith("pass") else "FAIL"
    return f"[{mark}] {name}: {value}"


class PromotionModal(ModalScreen[dict | None]):
    """Returns the resume payload, or None when dismissed with no decision."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("a", "decide('approve')", "Approve"),
        Binding("r", "decide('reject')", "Reject"),
        Binding("e", "edit", "Edit"),
        Binding("d", "decide('defer')", "Defer"),
        Binding("y", "decide('approve')", show=False),
        Binding("n", "decide('reject')", show=False),
        Binding("escape", "defer", "Defer"),
    ]

    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload = payload
        self.gates: dict = payload.get("gates") or {}
        self.gates_passed = bool(payload.get("gates_passed")) and all(
            str(v).startswith("pass") for v in self.gates.values()
        )

    def compose(self) -> ComposeResult:
        prov = self.payload.get("provenance") or {}
        calls = self.payload.get("api_calls") or []
        with Vertical(id="promotion"), VerticalScroll(id="promotion-body"):
            yield Label(f"Promote tool: {self.payload.get('tool', '?')}", id="promotion-title")
            yield Static(self.payload.get("description", ""), id="promotion-desc")
            yield Static(
                "provenance  incident "
                f"{prov.get('incident') or '-'}  cluster {prov.get('cluster_fp') or '-'}"
                f"  model {prov.get('model') or '-'}",
                id="promotion-prov",
            )
            yield Static("declared API calls:", classes="section")
            for call in calls or ["(none declared)"]:
                yield Static(f"  {call}", classes="api-call")
            yield Static("gates:", classes="section")
            for name, value in self.gates.items():
                cls = "gate-pass" if str(value).startswith("pass") else "gate-fail"
                yield Static(_gate_line(name, str(value)), classes=cls)
            yield Static("diff against the ephemeral original:", classes="section")
            yield Static(self.payload.get("diff", ""), id="promotion-diff")
        with Horizontal(id="promotion-buttons"):
            yield Button("Approve (a)", id="approve", variant="success")
            yield Button("Reject (r)", id="reject", variant="error")
            yield Button("Edit (e)", id="edit")
            yield Button("Defer (d)", id="defer")
        yield Footer()

    def on_mount(self) -> None:
        if not self.gates_passed:
            self.query_one("#approve", Button).disabled = True

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "edit":
            self.action_edit()
        elif event.button.id:
            self.action_decide(event.button.id)

    def action_decide(self, action: str) -> None:
        if action == "approve" and not self.gates_passed:
            self.notify("a gate failed; approve is unavailable", severity="error")
            return
        note = "approved by operator" if action == "approve" else action
        self.dismiss({"action": action, "note": note, "approver": os.environ.get("USER", "")})

    def action_defer(self) -> None:
        self.dismiss({"action": "defer", "note": "deferred"})

    def action_edit(self) -> None:
        """Open $EDITOR on the script. The result returns to review with fresh gates."""
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
        original = self.payload.get("script") or _script_from_diff(self.payload.get("diff", ""))
        with tempfile.TemporaryDirectory(prefix="evolv-edit-") as td:
            path = Path(td, "run.py")
            path.write_text(original)
            before = original
            try:
                subprocess.run([*shlex.split(editor), str(path)], check=False)
            except OSError as exc:
                self.notify(f"cannot run editor {editor}: {exc}", severity="error")
                return
            edited = path.read_text()
        if edited == before:
            self.notify("no change; still waiting on a decision")
            return
        from evolv.tui.runner import edit_decision

        self.dismiss(edit_decision(self.payload, edited, note=f"edited in {editor}"))


def _script_from_diff(diff: str) -> str:
    """Reconstruct the file from the +/space lines of a unified diff."""
    lines = []
    for line in diff.splitlines():
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            lines.append(line[1:])
        elif line.startswith(" "):
            lines.append(line[1:])
    return "\n".join(lines) + ("\n" if lines else "")


class Chooser(ModalScreen[Any]):
    """Pick one item from a list of (label, value) pairs."""

    BINDINGS: ClassVar[list[Binding]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, items: list[tuple[str, Any]]) -> None:
        super().__init__()
        self.title_text = title
        self.items = items

    def compose(self) -> ComposeResult:
        with Vertical(id="chooser"):
            yield Label(self.title_text, id="chooser-title")
            for i, (label, _) in enumerate(self.items):
                yield Button(label, id=f"choice-{i}")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("choice-"):
            self.dismiss(self.items[int(event.button.id.split("-")[1])][1])

    def action_cancel(self) -> None:
        self.dismiss(None)
