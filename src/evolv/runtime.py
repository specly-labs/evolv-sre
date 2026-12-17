"""Wires the graph's dependencies: broker, MCP, registry, sandbox, LLM, memory."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from evolv.broker.server import Broker, BrokerConfig, make_broker
from evolv.broker.token import TokenSource
from evolv.cluster import get_context, load_kubeconfig, tls_for
from evolv.config import Settings, settings
from evolv.eval.harness import OutputTruncated
from evolv.graph import limits
from evolv.graph.llm import chat_model, check_egress
from evolv.graph.meter import Meter
from evolv.graph.prompts.system import SYSTEM_PROMPT
from evolv.memory.runbooks import SqliteRunbookStore
from evolv.policy import Policy, load_policy
from evolv.sandbox.runner import SandboxSpec, run_script
from evolv.scanner.classify import Windows
from evolv.security.audit import AuditLog
from evolv.tools.manifest import ToolRegistry
from evolv.tools.mcp_client import BaselineTools, McpServerConfig, McpUnavailable


class BrokerDenied(RuntimeError):
    """The broker refused the request. Never a crash: a denial to be reported."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"denied {path}: {reason}")


@dataclass
class Runtime:
    context: str
    settings: Settings = field(default_factory=settings)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    policy: Policy = field(init=False)
    audit: AuditLog = field(init=False)
    registry: ToolRegistry = field(init=False)
    runbooks: SqliteRunbookStore = field(init=False)
    broker: Broker | None = None
    broker_addr: str = ""
    mcp: BaselineTools | None = None
    model: str = ""
    approver: str = "operator"
    max_tool_calls: int = 40
    _http: httpx.AsyncClient | None = None
    _llm: Any = None
    # One client per kind of call: reasoning effort and completion allowance differ.
    _llms: dict[str, Any] = field(default_factory=dict, init=False)
    # The graph's checkpointer. None means the hardened sqlite file under home;
    # tests and embedders substitute an in-memory saver.
    checkpointer: Any = None
    meter: Meter = field(init=False)
    # Where the streaming runner is, so a call can be attributed to its node and an
    # aborted run can still report how far it got.
    last_progress: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        s = self.settings
        s.ensure_dirs()
        self.policy = load_policy(s.policy_file)
        self.audit = AuditLog(s.audit_log)
        # Anything left from a crash is in doubt, not success.
        self.audit.mark_interrupted()
        self.registry = ToolRegistry(s.tools_dir)
        self.runbooks = SqliteRunbookStore(s.runbooks_db)
        self.model = s.model
        self.max_tool_calls = s.max_tool_calls
        self.meter = Meter(run_id=self.run_id)

    def begin_run(self) -> None:
        """Reset per-run attribution without rebuilding the broker or its allowlist."""
        self.run_id = uuid.uuid4().hex[:12]
        self.meter = Meter(run_id=self.run_id)
        if self.broker is not None:
            self.broker.run_id = self.run_id
            self.broker.meter = self.meter
        if self.mcp is not None:
            self.mcp.run_id = self.run_id

    # ---- cluster identity ------------------------------------------------
    async def fingerprint(self, context: str) -> str:
        from evolv.cluster import fingerprint

        cfg = load_kubeconfig()
        info = get_context(context, cfg)
        if info is None:
            raise RuntimeError(f"unknown context {context}")
        if self.broker is None:
            await self.connect(context)
        data = await self.fetch("/api/v1/namespaces/kube-system")
        uid = (data.get("metadata") or {}).get("uid", "")
        return fingerprint(uid, info.server)

    async def connect(self, context: str) -> None:
        """Build broker and MCP for a context. Never touches current-context."""
        s = self.settings
        cfg = load_kubeconfig()
        info = get_context(context, cfg)
        if info is None:
            raise RuntimeError(f"unknown context {context}")
        pol = self.policy.for_context(context)
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=20.0, verify=tls_for(context))
        tokens = TokenSource(self._http, info.server, "evolv", "evolv-sa")
        bcfg = BrokerConfig(
            server=info.server,
            socket_path=s.home / "broker.sock",
            extra_groups=pol.extra_api_groups,
            read_configmaps=pol.read_configmaps,
            verify=tls_for(context),
        )
        self.broker = make_broker(bcfg, tokens, self.audit, self.run_id, meter=self.meter)
        for manifest, _ in self.registry.scan().values():
            self.broker.register_tool(manifest.name, manifest.api_calls)
        self.broker_addr = await self.broker.start()
        if os.environ.get("EVOLV_MCP_COMMAND"):
            self.mcp = BaselineTools(
                McpServerConfig(
                    command=os.environ["EVOLV_MCP_COMMAND"],
                    args=os.environ.get("EVOLV_MCP_ARGS", "").split(),
                    allowed_contexts=[context],
                ),
                audit=self.audit,
                run_id=self.run_id,
            )

    async def close(self) -> None:
        if self.broker is not None:
            await self.broker.stop()
        if self._http is not None:
            await self._http.aclose()
        self.runbooks.close()

    # ---- data access -----------------------------------------------------
    async def fetch(self, path: str) -> dict:
        """Broker GET, used by triage and by tools that need raw objects."""
        if self.broker is None:
            raise RuntimeError("broker not connected")
        status, _, body = await self.broker.handle("GET", path, {}, b"")
        if status >= 300:
            if status == 403:
                # The broker refused: that is the zero-mutation guarantee working, not a
                # crash. It must read as a denial in the report, not as an error.
                raise BrokerDenied(path, body[:200].decode("utf-8", "replace"))
            raise RuntimeError(f"broker {status}: {body[:200]!r}")
        return json.loads(body or b"{}")

    async def catalog(self) -> dict[str, list[dict]]:
        t1 = self.registry.catalog()
        t0: list[dict] = []
        if self.mcp is not None:
            try:
                await self.mcp.connect()
                t0 = self.mcp.catalog()
            except McpUnavailable as exc:
                self.audit.write("mcp.unavailable", run_id=self.run_id, error=str(exc))
        return {"t0": t0, "t1": t1}

    async def call_tool(self, tier: str, name: str, args: dict) -> Any:
        try:
            return await self._call_tool(tier, name, args)
        finally:
            self.meter.tool(name)

    async def _call_tool(self, tier: str, name: str, args: dict) -> Any:
        if tier == "T1":
            return await self.run_promoted(name, args)
        if self.mcp is None:
            raise McpUnavailable("no baseline tools")
        return await self.mcp.call(name, args)

    async def run_promoted(self, name: str, args: dict) -> Any:
        entry = self.registry.get(name)
        if entry is None:
            raise RuntimeError(f"tool {name} is not registered or failed hash verification")
        manifest, script = entry
        missing = [k for k, p in manifest.params.items() if p.required and k not in args]
        if missing:
            raise RuntimeError(f"missing required params: {missing}")
        import tempfile

        with tempfile.TemporaryDirectory(prefix="evolv-t1-") as td:
            Path(td, "run.py").write_text(script.read_text())
            Path(td, "args.json").write_text(json.dumps(args))
            spec = SandboxSpec(
                script=script.read_text(),
                broker_addr=self.broker_addr,
                wall_clock_s=self.settings.sandbox_wall_clock_s,
                tool=name,
            )
            result = None
            try:
                result = await run_script(spec, Path(td))
                return {
                    "exit_code": result.exit_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            finally:
                self.meter.sandbox(name, result.exit_code if result is not None else None)

    async def run_sandbox(self, code: str) -> Any:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="evolv-t2-") as td:
            Path(td, "run.py").write_text(code)
            spec = SandboxSpec(
                script=code,
                broker_addr=self.broker_addr,
                wall_clock_s=self.settings.sandbox_wall_clock_s,
            )
            result = None
            try:
                result = await run_script(spec, Path(td))
                return result
            finally:
                self.meter.sandbox("sandbox", result.exit_code if result is not None else None)

    async def run_gates_runner(self, spec: SandboxSpec, workdir: Path) -> Any:
        return await run_script(spec, workdir)

    def windows_for(self, context: str | None = None) -> Windows:
        """The scanner's age thresholds for a context, from its policy."""
        pol = self.policy.for_context(context or self.context)
        return Windows(
            startup_grace_s=pol.startup_grace_s,
            terminating_grace_s=pol.terminating_grace_s,
        )

    def script_paths(self) -> list[str]:
        """Broker paths this run fetched from inside the sandbox, for T2 subjects.

        Read from the audit log, never from the model: a script's subjects are the
        objects it actually asked the API about.
        """
        if not self.audit.path.exists():
            return []
        return [
            r["path"]
            for r in self.audit.records()
            if r.get("run_id") == self.run_id
            and r.get("event") == "broker.request"
            and r.get("tool") in ("sandbox", "")
        ]

    def record_runbook(self, cluster_fp: str, state: dict) -> int | None:
        """Remember a conclusive incident so the next one with this signature starts ahead."""
        from evolv.memory.runbooks import Runbook

        rca = state.get("rca") or {}
        if rca.get("status") != "conclusive" or not state.get("signature"):
            return None
        return self.runbooks.upsert(
            Runbook(
                cluster_fp=cluster_fp,
                signature=state["signature"],
                symptom=state.get("symptom", ""),
                root_cause_class=(rca.get("root_cause") or {}).get("cls", ""),
                evidence_summary=(rca.get("summary") or "")[:2000],
                tools_used=list(rca.get("tools_used") or []),
            )
        )

    # ---- model -----------------------------------------------------------
    async def llm_json(self, prompt: str, state: dict, key: str = "") -> dict:
        pol = self.policy.for_context(state.get("context") or self.context)
        check_egress(pol.llm_egress)
        # Read before the client is built: it is both what the request carries and what
        # the pre-call bound prices, so it must not depend on whether the client exists.
        profile = getattr(getattr(self.meter, "caps", None), "allowance_profile", "per-kind")
        limit = limits.for_kind(key, profile)
        # The session may tighten a kind's allowance, never widen it past the cap.
        capped = getattr(getattr(self.meter, "caps", None), "max_output_tokens", None)
        allowance = (
            min(limit.max_completion_tokens, capped) if capped else limit.max_completion_tokens
        )
        client = self._llms.get(key or "*")
        if client is None:
            client = chat_model(allowance, limit.reasoning_effort)
            self._llms[key or "*"] = client
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        check_before = getattr(self.meter, "check_before_call", None)
        if check_before is not None:
            chars = sum(len(str(getattr(m, "content", m))) for m in messages)
            # Scaled: four characters per token is an average, and a JSON prompt with ids
            # and timestamps is denser than prose.
            from evolv.config import settings as _settings

            est_prompt_tokens = int(chars / 4 * _settings().token_safety_factor)
            # The same allowance the request carries, so the bound is the real worst case.
            check_before(est_prompt_tokens, allowance or _settings().max_output_tokens)
        resp = await client.ainvoke(messages)
        before = self.meter.snapshot()
        self.meter.llm(messages, resp)
        after = self.meter.snapshot()
        record_call = getattr(self.meter, "record_call", None)
        if record_call is not None:
            node = str((getattr(self, "last_progress", None) or {}).get("node") or key or "-")
            record_call(
                node,
                int((after.get("prompt_tokens") or 0) - (before.get("prompt_tokens") or 0)),
                int((after.get("completion_tokens") or 0) - (before.get("completion_tokens") or 0)),
            )
        # Only the delta goes into state; the reducer adds it to what is there.
        state["budget"] = {k: after[k] - before[k] for k in ("tokens", "llm_calls")}
        if getattr(self.meter, "output_truncated", False):
            raise OutputTruncated(key or "*", allowance)
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return _extract_json(text)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.removeprefix("json").strip()
    start = text.find("{")
    if start < 0:
        raise ValueError(f"model returned no JSON object: {text[:200]}")
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(text, start)
    except json.JSONDecodeError:
        cleaned = strip_trailing_commas(text)
        obj, _ = dec.raw_decode(cleaned, start)
    return obj


def strip_trailing_commas(text: str) -> str:
    """Remove a comma that closes a container, leaving commas inside strings alone.

    A regex over the whole text also rewrites string values: `"x,]"` became `"x]"`.
    This walks the text, tracks whether it is inside a string, and drops a comma only
    when the next non-space character outside a string is `}` or `]`.
    """
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] in "}]":
                i += 1  # drop the comma, keep the whitespace and the closer
                continue
        out.append(ch)
        i += 1
    return "".join(out)
