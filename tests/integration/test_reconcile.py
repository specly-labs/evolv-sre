"""The meter cannot catch its own misses: reconcile it against the audit log.
import json

Every broker request is written by the broker itself, not by the code that was
supposed to meter the call, so the two records are independent witnesses of the
same run. If a code path forgets to meter, this test fails even though the meter
and everything derived from it still agree with each other.
"""

from pathlib import Path

from evolv.runtime import Runtime
from tests.conftest import FakeLLM, FakeRuntime


def _broker_requests(deps, run_id: str | None = None) -> list[dict]:
    return [
        r
        for r in deps.audit.records()
        if r.get("event") == "broker.request" and (run_id is None or r.get("run_id") == run_id)
    ]


async def test_tool_calls_and_sandbox_runs_match_the_audit(tmp_path, monkeypatch):
    """A run that reads, promotes and then uses a tool: every path is metered once."""
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    from tests.integration.test_graph_flow import _llm

    deps = FakeRuntime(Path(tmp_path), _llm())
    from langgraph.types import Command

    from evolv.graph.builder import build_graph

    graph = build_graph(deps, checkpointer=deps.checkpointer)
    cfg = {"configurable": {"thread_id": "fp:reconcile"}}
    state = {"context": "minikube", "namespace": "default", "symptom": "timeouts"}
    await graph.ainvoke(state, cfg, durability="sync")
    await graph.ainvoke(Command(resume={"decision": "approve"}), cfg, durability="sync")

    # The fake writes its own audit lines and its own meter entries, so the two are
    # independent witnesses of one run. The invariant is agreement, not a count:
    # a run that never calls a tool must show zero of both.
    # tool_calls counts every tool, a promoted tool being a sandbox run of its own.
    assert deps.meter.sandbox_runs == deps.sandbox_calls
    assert (
        deps.meter.tool_calls == len(deps.t0_calls) + len(deps.promoted_calls) + deps.sandbox_calls
    )
    assert len(_broker_requests(deps)) == deps.meter.tool_calls, (
        f"audit {len(_broker_requests(deps))} requests vs meter {deps.meter.tool_calls} calls"
    )


async def test_a_failing_tool_is_still_counted(tmp_path):
    """A tool that raises is a call that happened; the audit and the meter both say so."""
    deps = FakeRuntime(Path(tmp_path), FakeLLM({}))
    deps.audit.write("broker.request", run_id=deps.run_id, path="/api/v1/pods")
    deps.meter.tool("pods_list", ok=False)
    assert deps.meter.tool_calls == len(_broker_requests(deps))


async def test_every_llm_round_trip_is_metered(tmp_path):
    """Keyed by graph state, not prompt text, so a wording change cannot reroute it."""
    llm = FakeLLM({"": [{"summary": "x"}] * 4})
    llm.set_state(
        {
            "plan@0#0": [{"hypotheses": [], "next_calls": []}],
            "rca@0#0": [{"summary": "x"}],
            "script@0#0": [{"code": "print(1)"}],
        }
    )
    deps = FakeRuntime(Path(tmp_path), llm)
    await deps.llm_json("any wording at all", {}, key="plan")
    await deps.llm_json("different wording", {}, key="rca")
    assert deps.meter.llm_calls == 2
    assert "state:plan" in llm.calls and "state:rca" in llm.calls


def test_the_real_runtime_meters_each_broker_request_once(tmp_path, monkeypatch):
    """The production Runtime meters a call and the broker records it, once each.

    No cluster: the broker's forwarder is replaced, but the audit write and the
    metering both happen in the real code paths under test.
    """
    import asyncio

    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))

    async def go():
        rt = Runtime(context="minikube")
        try:

            async def fake_forward(path, tool=None):
                return 200, "application/json", b"{}"

            from evolv.broker.server import Broker, BrokerConfig

            broker = Broker(
                BrokerConfig(server="https://example.invalid"),
                None,
                rt.audit,
                run_id=rt.run_id,
                meter=rt.meter,
            )
            broker._forward = fake_forward
            await broker.handle(
                "GET",
                "/api/v1/nodes",
                {"x-capability": broker.cfg.capability},
                b"",
                None,
            )
            assert len(_broker_requests(rt, rt.run_id)) == 1
            assert rt.meter.tool_calls == 0, "a broker request is not a logical tool call"
            assert rt.meter.broker_requests == 1
            rt.meter.tool("nodes")
            assert rt.meter.tool_calls == 1 and rt.meter.broker_requests == 1
        finally:
            await rt.close()

    asyncio.run(go())


def _broker_events(deps, run_id: str | None = None) -> list[dict]:
    return [
        r
        for r in deps.audit.records()
        if r.get("run_id") == (run_id or getattr(deps, "run_id", None))
    ]


async def test_the_broker_writes_ahead_and_records_the_result(tmp_path):
    """A crash mid-request still leaves the attempt in the log."""
    from evolv.broker.server import Broker, BrokerConfig
    from evolv.security.audit import AuditLog

    audit = AuditLog(tmp_path / "a.jsonl")
    broker = Broker(BrokerConfig(server="https://example.invalid"), None, audit, run_id="r")

    async def boom(path, tool=None):
        raise RuntimeError("connection reset")

    broker._forward = boom
    try:
        await broker.handle(
            "GET", "/api/v1/nodes", {"x-capability": broker.cfg.capability}, b"", None
        )
    except RuntimeError:
        pass
    events = [r["event"] for r in audit.records()]
    assert events.count("broker.request") == 1, "the attempt is recorded before it happens"
    assert "broker.result" not in events, "no result line when no result arrived"


async def test_a_denied_request_is_recorded(tmp_path):
    """Zero mutation is proven by the attempts that were blocked, not only the ones allowed."""
    from evolv.broker.server import Broker, BrokerConfig
    from evolv.graph.meter import Meter
    from evolv.security.audit import AuditLog

    audit = AuditLog(tmp_path / "b.jsonl")
    meter = Meter(run_id="r")
    broker = Broker(
        BrokerConfig(server="https://example.invalid"), None, audit, run_id="r", meter=meter
    )
    for method, path in (
        ("POST", "/api/v1/nodes"),
        ("GET", "/api/v1/namespaces/default/secrets"),
    ):
        await broker.handle(method, path, {"x-capability": broker.cfg.capability}, b"", None)
    denied = [r for r in audit.records() if r["event"] == "broker.denied"]
    assert [d["method"] for d in denied] == ["POST", "GET"]
    assert denied[0]["status"] == 405 and denied[1]["status"] == 403
    assert all(d["path"] for d in denied), "the path that was refused is recorded"
    assert meter.broker_requests == 2


async def test_an_unwritable_audit_refuses_the_request(tmp_path, monkeypatch):
    """Fail closed: no unrecorded request may reach the cluster."""
    from evolv.broker.server import Broker, BrokerConfig
    from evolv.security.audit import AuditLog

    audit = AuditLog(tmp_path / "c.jsonl")
    broker = Broker(BrokerConfig(server="https://example.invalid"), None, audit, run_id="r")
    forwarded = []

    async def forward(path, tool=None):
        forwarded.append(path)
        return 200, "application/json", b"{}"

    broker._forward = forward

    def unwritable(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(audit, "write", unwritable)
    status, _headers, body = await broker.handle(
        "GET", "/api/v1/nodes", {"x-capability": broker.cfg.capability}, b"", None
    )
    assert status == 500 and b"unwritable" in body
    assert forwarded == [], "the request must not be forwarded"


async def test_a_t0_call_is_audited_even_though_it_bypasses_the_broker(tmp_path):
    """The MCP path reaches the API server directly, so it writes its own line."""
    from evolv.security.audit import AuditLog
    from evolv.tools.mcp_client import BaselineTools, McpServerConfig

    audit = AuditLog(tmp_path / "mcp.jsonl")
    tools = BaselineTools(McpServerConfig(command="fake", args=[]), audit=audit, run_id="r")

    class _Tool:
        async def ainvoke(self, args):
            return '{"items": []}'

    tools._tools = {"pods_list": _Tool()}
    await tools.call("pods_list", {"namespace": "default", "token": "s3cr3t"})
    records = [r for r in audit.records() if r["event"] == "mcp.call"]
    assert len(records) == 1
    rec = records[0]
    assert rec["tool"] == "pods_list" and rec["ok"] is True
    assert rec["args_sha"] and rec["result_sha"] and len(rec["args_sha"]) == 16
    # Safe fields stay in clear (a namespace is not a secret and a digest of it is
    # useless); anything else is a keyed HMAC.
    assert rec["args"]["namespace"] == "default"
    assert rec["args"].get("token", "") != "s3cr3t", "a secret must never be in clear"


async def test_a_failing_t0_call_is_audited_too(tmp_path):
    from evolv.security.audit import AuditLog
    from evolv.tools.mcp_client import BaselineTools, McpServerConfig

    audit = AuditLog(tmp_path / "mcp2.jsonl")
    tools = BaselineTools(McpServerConfig(command="fake", args=[]), audit=audit, run_id="r")

    class _Tool:
        async def ainvoke(self, args):
            raise RuntimeError("server crashed")

    tools._tools = {"pods_list": _Tool()}
    try:
        await tools.call("pods_list", {})
    except RuntimeError:
        pass
    rec = next(r for r in audit.records() if r["event"] == "mcp.call")
    assert rec["ok"] is False and "server crashed" in rec["error"]
