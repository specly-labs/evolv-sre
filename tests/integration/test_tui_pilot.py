"""Pilot tests for the console: the same code paths the keys drive, no terminal."""

import json

import pytest
from rich.text import Text

from evolv.tui.app import AgentApp, AgentCommands
from evolv.tui.modals import PromotionModal, _script_from_diff
from evolv.tui.runner import Session
from evolv.tui.stream import FRAME_S, StreamBuffer
from tests.conftest import FakeRuntime, promotion_llm


class FakeSession(Session):
    """A Session over the fake cluster: same graph wiring, no kubeconfig, no bwrap."""

    def __init__(self, deps):
        self.context = deps.context
        self.settings = _Settings(deps)
        self.runtime = deps
        self.thread_id = ""
        self._graph = None
        self._saver_cm = None
        self._saver = None

    async def fingerprint(self) -> str:
        return "fp-minikube"


class _Settings:
    def __init__(self, deps):
        self.checkpoints_db = deps.tmp / "checkpoints.db"
        self.home = deps.tmp
        self.checkpoint_retention_days = 30


@pytest.fixture()
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    deps = FakeRuntime(tmp_path, promotion_llm())
    deps.tmp = tmp_path
    return FakeSession(deps)


def shown(widget) -> str:
    """The text a Static is displaying, whatever its internal shape."""
    content = getattr(widget, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, Text):
        return content.plain
    return getattr(content, "plain", str(content))


async def test_run_streams_to_the_promotion_modal_and_resume_commits(session):
    app = AgentApp(session=session)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.cluster_fp == "fp-minikube"
        assert "connected" in shown(app.query_one("#cluster"))

        await app.start_run(namespace="default", target="", symptom="web times out")
        # The promotion interrupt opens the modal and the run parks there.
        for _ in range(200):
            await pilot.pause()
            if isinstance(app.screen, PromotionModal):
                break
        modal = app.screen
        assert isinstance(modal, PromotionModal), "promotion review must interrupt the run"
        assert modal.payload["gates_passed"]
        assert modal.query_one("#approve").disabled is False

        await pilot.press("y")
        for _ in range(200):
            await pilot.pause()
            if not isinstance(app.screen, PromotionModal) and app.run_worker_ref is None:
                break

        assert "list_network_policies" in session.runtime.registry.scan()
        assert any(
            r["event"] == "promotion.decision" and r["action"] == "approve"
            for r in session.runtime.audit.records()
        ), "the decision is audited before it is delivered"
        assert app.last_result["rca"]["status"] == "conclusive"
        assert "RCA [conclusive]" in shown(app.query_one("#rca"))
        table = app.query_one("#evidence")
        rows = [table.get_row_at(i) for i in range(table.row_count)]
        assert rows, "the ledger lists the run's evidence"
        assert any(r[3] == "CITED" for r in rows), rows
        assert app.last_result["rca"]["evidence_ids"][0] in {r[0] for r in rows}


async def test_a_failed_gate_blocks_approval(session):
    payload = {
        "kind": "tool_promotion",
        "tool": "list_network_policies",
        "diff": "+++ promoted/run.py\n+print(1)\n",
        "script": "print(1)\n",
        "gates": {"lint": "pass", "fixture_replay": "exit 1: boom"},
        "gates_passed": False,
        "api_calls": ["GET /api/v1/pods"],
        "provenance": {"incident": "inc-1", "cluster_fp": "fp", "model": "m"},
    }
    app = AgentApp(session=session)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.push_screen(PromotionModal(payload))
        await pilot.pause()
        modal = app.screen
        assert modal.query_one("#approve").disabled is True
        await pilot.press("y")
        await pilot.pause()
        assert isinstance(app.screen, PromotionModal), "approve must not dismiss"
        await pilot.press("d")
        await pilot.pause()
        assert app.screen is not modal


async def test_quit_before_deciding_leaves_the_promotion_resumable(session):
    app = AgentApp(session=session)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app.start_run(namespace="default", target="", symptom="web times out")
        for _ in range(200):
            await pilot.pause()
            if isinstance(app.screen, PromotionModal):
                break
        assert isinstance(app.screen, PromotionModal)
        thread = app.current_thread
    # A fresh process on the same checkpoint file finds the pending review.
    again = AgentApp(session=session)
    async with again.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        again.current_thread = thread
        again.session.thread_id = thread
        payload = await again.session.pending(thread)
        assert payload and payload["tool"] == "list_network_policies"
        assert again.session.runtime.registry.scan() == {}


async def test_slash_commands_answer_from_local_state(session):
    app = AgentApp(session=session)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app.dispatch("/help")
        await app.dispatch("/budget")
        await app.dispatch("/tools")
        await app.dispatch("/runbooks")
        await app.dispatch("/audit")
        await app.dispatch("/report")
        await app.dispatch("/nope")
        await pilot.pause()
        log = "\n".join(str(line.text) for line in app.query_one("#timeline").lines)
        assert "/diagnose <ns[/kind/name]>" in log
        assert "no run yet" in shown(app.query_one("#budget"))
        assert "promoted tools" in log
        assert "audit chain intact" in log
        assert "no RCA yet" in log
        assert "unknown command /nope" in log


def test_stream_batches_to_frame_rate():
    got = []
    buf = StreamBuffer()
    t = 1.0
    for i in range(50):
        buf.add(f"tok{i} ")
        buf.flush(got.append, now=t)
        t += 1 / 1000  # 1 ms between tokens
    buf.flush(got.append, now=t + FRAME_S)
    # 50 ms of tokens at 33 ms frames: a handful of repaints, never 50.
    assert 1 < len(got) <= 4, got
    assert got[-1].count("tok") == 50
    buf.add("more")
    assert buf.flush(got.append, now=t + FRAME_S * 1.1) is False
    assert buf.flush(got.append, now=t + FRAME_S * 3) is True
    assert got[-1].endswith("more")


def test_stream_buffer_is_bounded():
    buf = StreamBuffer(max_chars=100)
    for _ in range(20):
        buf.add("x" * 30)
        buf.flush(lambda _t: None, now=1e9)
    assert len(buf.text()) <= 130


def test_script_recovered_from_a_diff():
    diff = "--- /dev/null\n+++ promoted/run.py\n@@ -0,0 +1,2 @@\n+import json\n+print(1)\n"
    assert _script_from_diff(diff) == "import json\nprint(1)\n"


async def test_fix_actions_require_validation_and_export_privately_without_overwrite(
    session, tmp_path
):
    app = AgentApp(session=session)
    path = tmp_path / "handoff.json"
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.last_result = {"fix": {"validated": "true", "detail": "untrusted"}}
        app.render_rca()
        assert app.query_one("#fix-actions").display is False
        app.action_copy_fix()
        app._save_fix(str(path))
        assert not path.exists()

        fix = {
            "kind": "patch",
            "validated": True,
            "target": {"kind": "Deployment", "name": "api", "resource_version": "5"},
            "patch": {"spec": {"replicas": 3}},
            "verify": ["check rollout"],
            "rollback": ["restore replicas"],
        }
        app.last_result = {"fix": fix}
        app.render_report()
        assert app.query_one("#fix-actions").display is True
        copied = []
        app.copy_to_clipboard = copied.append
        await pilot.press("ctrl+c")
        assert json.loads(copied[0]) == fix["patch"]
        await app.dispatch(f"/fix save {path}")
        assert json.loads(path.read_text()) == fix["patch"]
        assert path.stat().st_mode & 0o777 == 0o600
        before = path.read_text()
        app._save_fix(str(path))
        assert path.read_text() == before


async def test_palette_opens_and_only_offers_fix_actions_for_a_validated_fix(session):
    from textual.command import CommandPalette

    app = AgentApp(session=session)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.last_result = {"fix": {"validated": False}}
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPalette)
        provider = AgentCommands(app.screen)
        hits = [hit async for hit in provider.search("fix")]
        assert hits == []
        app.last_result = {"fix": {"validated": True}}
        provider = AgentCommands(app.screen)
        hits = [hit async for hit in provider.search("fix")]
        assert {hit.text for hit in hits} == {"Copy validated fix", "Save validated fix"}
