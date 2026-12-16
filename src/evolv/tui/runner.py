"""UI-agnostic glue between the TUI and the graph.

Everything here is awaitable and holds no widget references, so the Textual app can
run it in a worker and the pilot tests can drive it directly. Two invariants live
here rather than in widgets:

- a promotion decision is audited before it is delivered, so an approval can never
take effect unlogged;
- a run is checkpointed before the promotion interrupt, so quitting and resuming
restores the pending review instead of replaying the investigation.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from evolv.config import Settings, settings
from evolv.memory.checkpoints import open_checkpointer
from evolv.runtime import Runtime

DECISIONS = ("approve", "reject", "edit", "defer")


@dataclass
class Session:
    """One TUI process: one runtime, one context, many threads."""

    context: str
    settings: Settings = field(default_factory=settings)
    runtime: Runtime = field(init=False)
    thread_id: str = ""
    _graph: Any = None
    _saver_cm: Any = None
    _saver: Any = None

    def __post_init__(self) -> None:
        self.runtime = Runtime(context=self.context, settings=self.settings)

    # ---- lifecycle -------------------------------------------------------
    async def open(self) -> None:
        await self.runtime.connect(self.context)
        if self.runtime.checkpointer is not None:
            self._saver = self.runtime.checkpointer
        else:
            self._saver_cm = open_checkpointer(self.settings.checkpoints_db)
            self._saver = await self._saver_cm.__aenter__()
        self._rebuild()

    async def close(self) -> None:
        """Idempotent: Ctrl+C, quit and the worker unwinding can all reach it."""
        cm, self._saver_cm = self._saver_cm, None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except RuntimeError as exc:
                # The generator was already finalized by the event loop's shutdown;
                # the connection is gone either way, so this is not an error to raise.
                if "already running" not in str(exc):
                    raise
        await self.runtime.close()

    def _rebuild(self) -> None:
        from evolv.graph.builder import build_graph

        self._graph = build_graph(self.runtime, checkpointer=self._saver)

    @property
    def graph(self) -> Any:
        if self._graph is None:
            raise RuntimeError("session not open")
        return self._graph

    # ---- identity --------------------------------------------------------
    async def fingerprint(self) -> str:
        return await self.runtime.fingerprint(self.context)

    async def switch_context(self, context: str) -> None:
        """Rebind the runtime to another context; threads stay per fingerprint."""
        await self.runtime.close()
        self.context = context
        self.runtime = Runtime(context=context, settings=self.settings)
        await self.runtime.connect(context)
        self._rebuild()

    def new_thread(self, cluster_fp: str) -> str:
        begin_run = getattr(self.runtime, "begin_run", None)
        if begin_run is not None:
            begin_run()
        self.thread_id = f"{cluster_fp[:8]}:{uuid.uuid4().hex[:8]}"
        return self.thread_id

    def config(self, thread_id: str | None = None) -> dict:
        return {"configurable": {"thread_id": thread_id or self.thread_id}}

    # ---- runs ------------------------------------------------------------
    async def start(
        self,
        *,
        namespace: str,
        target: str,
        symptom: str,
        tier: str = "local",
        cluster_fp: str,
    ) -> dict:
        if not self.thread_id:
            self.new_thread(cluster_fp)
        state = {
            "context": self.context,
            "namespace": namespace,
            "target": target,
            "symptom": symptom,
            "tier": tier,
            "cluster_fp": cluster_fp,
        }
        return await self.graph.ainvoke(state, self.config(), durability="sync")

    async def stream_run(
        self,
        *,
        namespace: str,
        target: str,
        symptom: str,
        tier: str,
        cluster_fp: str,
        on_event: Any,
        on_text: Any,
    ) -> dict:
        """Start a run and stream node updates and model text as they arrive.

        astream yields one chunk per mode per step; the pump coalesces text so the
        view repaints at frame rate rather than per token.
        """
        if not self.thread_id:
            self.new_thread(cluster_fp)
        state = {
            "context": self.context,
            "namespace": namespace,
            "target": target,
            "symptom": symptom,
            "tier": tier,
            "cluster_fp": cluster_fp,
        }
        from evolv.tui.stream import StreamPump

        pump = StreamPump(on_event=on_event, on_text=on_text)
        final: dict = {}
        async for mode, chunk in self.graph.astream(
            state,
            self.config(),
            stream_mode=["updates", "messages"],
            durability="sync",
        ):
            if mode == "updates" and isinstance(chunk, dict):
                for _node, update in chunk.items():
                    if isinstance(update, dict):
                        final.update(update)
            pump.handle(mode, chunk)
        final.setdefault("__streamed_nodes__", pump.nodes)
        return final

    async def resume(self, decision: dict, thread_id: str | None = None) -> dict:
        """Deliver a promotion decision and continue the interrupted run."""
        action = decision.get("action")
        if action not in DECISIONS:
            raise ValueError(f"unknown decision {action!r}")
        cfg = self.config(thread_id)
        self.runtime.audit.write(
            "promotion.decision",
            run_id=self.runtime.run_id,
            thread_id=cfg["configurable"]["thread_id"],
            action=action,
            note=decision.get("note", ""),
        )
        from langgraph.types import Command

        return await self.graph.ainvoke(Command(resume=decision), cfg, durability="sync")

    async def pending(self, thread_id: str | None = None) -> dict | None:
        """The interrupt payload a checkpointed thread is waiting on, if any."""
        snap = await self.graph.aget_state(self.config(thread_id))
        for task in getattr(snap, "tasks", ()) or ():
            for item in getattr(task, "interrupts", ()) or ():
                return item.value
        return None

    async def state(self, thread_id: str | None = None) -> dict:
        snap = await self.graph.aget_state(self.config(thread_id))
        return dict(getattr(snap, "values", {}) or {})

    async def threads(self) -> list[dict]:
        """Checkpointed threads, newest first, with the context they ran against.

        Only the sqlite checkpointer is enumerable; an injected one (tests, embedders)
        has no listing, so it reports none rather than guessing.
        """
        import sqlite3

        path = self.settings.checkpoints_db
        if self.runtime.checkpointer is not None or not path.exists():
            return []
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT thread_id, MAX(rowid), COUNT(*) FROM checkpoints GROUP BY thread_id"
                " ORDER BY MAX(rowid) DESC"
            ).fetchall()
        except sqlite3.DatabaseError:
            return []
        finally:
            conn.close()
        out = []
        for tid, _, count in rows:
            snap = await self.graph.aget_state(self.config(tid))
            values = dict(getattr(snap, "values", {}) or {})
            waiting = any(
                bool(getattr(t, "interrupts", ())) for t in (getattr(snap, "tasks", ()) or ())
            )
            out.append(
                {
                    "thread_id": tid,
                    "checkpoints": count,
                    "context": values.get("context", ""),
                    "symptom": values.get("symptom", ""),
                    "namespace": values.get("namespace", ""),
                    "waiting": waiting,
                }
            )
        return out


def edit_decision(payload: dict, script: str, note: str = "") -> dict:
    """An edited script returns to review; the gates re-run on resume."""
    from evolv.security.ast_lint import lint_script

    lint = lint_script(script)
    # The commit node reads the edited script from "code"; an edit re-enters review,
    # so the gates and the diff the operator sees are regenerated from it.
    return {
        "action": "edit",
        "code": script,
        "note": note or ("lint: " + ("ok" if lint.ok else lint.message())),
    }
