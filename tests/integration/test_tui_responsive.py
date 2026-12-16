"""Responsive TUI behavior at compact, typical, and large terminal sizes."""

import pytest

from evolv.tui.app import AgentApp
from evolv.tui.runner import Session
from tests.conftest import FakeRuntime, promotion_llm


class _Settings:
    def __init__(self, deps):
        self.checkpoints_db = deps.tmp / "checkpoints.db"
        self.home = deps.tmp
        self.checkpoint_retention_days = 30


class _Session(Session):
    def __init__(self, deps):
        self.context = deps.context
        self.settings = _Settings(deps)
        self.runtime = deps
        self.thread_id = ""
        self._graph = self._saver_cm = self._saver = None

    async def fingerprint(self):
        return "fp-minikube"


@pytest.fixture()
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    from evolv import config

    config.reset_settings()
    deps = FakeRuntime(tmp_path, promotion_llm())
    deps.tmp = tmp_path
    yield _Session(deps)
    config.reset_settings()


@pytest.mark.parametrize(
    ("size", "stacked", "min_timeline_height"),
    [((80, 24), True, 3), ((120, 40), False, 8), ((160, 50), False, 12)],
)
async def test_responsive_layout_keeps_timeline_evidence_and_report_usable(
    session, tmp_path, size, stacked, min_timeline_height
):
    app = AgentApp(session=session)
    app.cluster_fp = "fp-test"
    app.last_result = {
        "symptom": "test outage",
        "evidence": [{"id": "ev-1", "source": "pod", "excerpt": "container restarted"}],
        "rca": {
            "status": "conclusive",
            "confidence": "high",
            "root_cause": {"cls": "crashloop", "resource": "api"},
            "summary": "Container repeatedly restarted.",
            "evidence_ids": ["ev-1"],
        },
    }
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app.render_evidence()
        app.render_rca()
        left, right = app.query_one("#left"), app.query_one("#right")
        timeline, evidence = app.query_one("#timeline"), app.query_one("#evidence")
        assert (left.region.width == size[0]) is stacked
        assert (right.region.y > left.region.y) is stacked
        assert right.region.width > 0 and evidence.region.height > 0
        assert timeline.region.height >= min_timeline_height
        assert evidence.row_count == 1
        await app.dispatch("/evidence")
        log = "\n".join(str(line.text) for line in timeline.lines)
        assert "1 evidence item(s)" in log
        report = tmp_path / "responsive-report.md"
        await app.dispatch(f"/report {report}")
        assert "container restarted" in report.read_text()
        assert "postmortem written" in "\n".join(str(line.text) for line in timeline.lines)
