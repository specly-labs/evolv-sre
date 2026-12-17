from __future__ import annotations

from textual.widgets import DataTable, RichLog, Static, TabbedContent

from evolv.refs import ObjRef
from evolv.scanner.model import Finding
from evolv.tui.app import AgentApp


class _Runtime:
    class _Runbooks:
        def all(self, cluster_fp=None):
            return []

    runbooks = _Runbooks()

    def windows_for(self):
        from evolv.scanner.classify import DEFAULT_WINDOWS

        return DEFAULT_WINDOWS

    async def fetch(self, path):
        raise RuntimeError("offline pilot")

    async def catalog(self):
        return {"t0": [], "t1": []}


class _Session:
    context = "pilot"
    _graph = object()
    runtime = _Runtime()

    async def fingerprint(self):
        return "pilot-fingerprint"

    async def threads(self):
        return []

    async def close(self):
        pass


def _app():
    return AgentApp(session=_Session())


def test_tabbing_key_hints_and_eighty_by_twenty_four_layout():
    async def check():
        app = _app()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            views = app.query_one("#views", TabbedContent)
            assert views.active == "triage-tab"
            assert app.query_one("#findings", DataTable).region.height > 0
            assert str(app.query_one("#key-hint", Static).content)
            table = app.query_one("#findings", DataTable)
            table.add_row(
                "CRIT", "ns", "Deployment/api", "crash_oom", "OOM", "1", "new", "", key="finding"
            )
            table.focus()
            await pilot.press("3")
            assert views.active == "report-tab"
            assert app.query_one("#report-view", RichLog).region.height > 0
            await pilot.press("1")
            assert views.active == "triage-tab"
            await pilot.press("tab")
            assert views.active == "run-tab"

    import asyncio

    asyncio.run(check())


def test_finding_enter_routes_to_run_without_manual_target_entry():
    async def check():
        app = _app()
        finding = Finding.build(
            cluster_fp="cluster",
            issue="crash_oom",
            workload=ObjRef(kind="Deployment", name="api", namespace="agent-lab"),
            detail="OOMKilled",
            signature="Pod:OOMKilled:crash_oom",
        )
        calls = []

        async def start_run(*, namespace: str, target: str, symptom: str):
            calls.append((namespace, target, symptom))

        app.start_run = start_run
        async with app.run_test(size=(120, 40)) as pilot:
            app.findings[finding.id] = finding
            table = app.query_one("#findings", DataTable)
            table.add_row(
                "CRIT",
                "agent-lab",
                "Deployment/api",
                "crash_oom",
                "OOMKilled",
                "1",
                "new",
                "",
                key=finding.id,
            )
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert calls and calls[0][0:2] == ("agent-lab", "deployment/api")
            assert app.query_one("#views", TabbedContent).active == "run-tab"

    import asyncio

    asyncio.run(check())


def test_raw_model_text_is_not_written_until_debug_is_enabled():
    async def check():
        app = _app()
        async with app.run_test():
            from unittest.mock import Mock

            log = app.query_one("#timeline", RichLog)
            log.write = Mock()
            app._on_text('{"script": "untrusted"}')
            log.write.assert_not_called()
            app.verbose = True
            app._on_text("debug text")
            log.write.assert_called_once_with("debug text")

    import asyncio

    asyncio.run(check())


def test_slash_opens_command_input_with_slash_inserted():
    async def check():
        app = _app()
        async with app.run_test() as pilot:
            await pilot.press("/")
            prompt = app.query_one("#prompt")
            assert prompt.has_focus
            assert prompt.value == "/"

    import asyncio

    asyncio.run(check())


def test_typing_after_slash_focus_preserves_the_prefix():
    async def check():
        app = _app()
        async with app.run_test() as pilot:
            await pilot.press("/")
            await pilot.press("d")
            assert app.query_one("#prompt").value == "/d"

    import asyncio

    asyncio.run(check())


def test_evidence_enter_shows_full_selected_record():
    async def check():
        app = _app()
        app.last_result = {
            "evidence": [
                {
                    "id": "ev-1",
                    "source": "pods",
                    "tool_call_id": "call-1",
                    "excerpt": "full evidence details",
                    "sha": "abc123",
                    "tier": "T1",
                    "subjects": [{"kind": "Pod", "name": "api-0"}],
                }
            ]
        }
        async with app.run_test() as pilot:
            app.render_evidence()
            app._switch_tab("evidence-tab")
            await pilot.press("enter")
            await pilot.pause()
            detail = app.query_one("#evidence-detail")
            assert "full evidence details" in " ".join(line.text for line in detail.lines)
            assert "abc123" in " ".join(line.text for line in detail.lines)

    import asyncio

    asyncio.run(check())


def test_findings_table_caps_rows_and_reports_truncation(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from evolv.scanner.snapshot import Snapshot

    async def check():
        app = _app()
        app.cluster_fp = "cluster"
        app._boot = lambda: asyncio.sleep(0)
        app.session.runtime.fetch = AsyncMock(
            return_value={"items": [{"metadata": {"name": "ns"}}]}
        )
        findings = [
            Finding.build(
                cluster_fp="c",
                issue="crash_oom",
                workload=ObjRef(kind="Deployment", name=f"api-{i}", namespace="ns"),
                detail="OOM",
                signature=str(i),
            )
            for i in range(501)
        ]
        monkeypatch.setattr(
            "evolv.scanner.snapshot.triage_snapshot", AsyncMock(return_value=Snapshot("ns"))
        )
        monkeypatch.setattr("evolv.scanner.scan.scan", lambda *args: findings)
        async with app.run_test():
            await app.refresh_findings()
            assert app.query_one("#findings").row_count == 500
            assert "showing 500 of 501" in str(app.query_one("#status").content)

    asyncio.run(check())


def test_command_input_accepts_letters_used_by_shortcuts():
    async def check():
        app = _app()
        async with app.run_test() as pilot:
            await pilot.press("/")
            await pilot.press(
                *["space" if key == " " else key for key in "diagnose ns/qrs-crashloop"]
            )
            assert app.query_one("#prompt").value == "/diagnose ns/qrs-crashloop"

    import asyncio

    asyncio.run(check())


def test_operator_action_is_visible_in_patch_section():
    app = _app()
    fix = {
        "kind": "operator_action",
        "validated": True,
        "operator_action": "adjust_quota",
        "detail": "increase the namespace quota after review",
        "operator_steps": ["review quota limits"],
    }
    assert app._patch_content(fix) == "increase the namespace quota after review"
