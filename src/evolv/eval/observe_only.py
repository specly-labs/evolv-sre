"""Watch one scenario's pods take shape, with no model, no broker and no spend.

`esre live --observe-only --scenario 08` exists to answer one question before a paid
run: does this fault become visible on this cluster, and how long does it take? It
stages the scenario, prints the pods' own facts on a fixed interval, and cleans up.
The precondition is neither read nor waited on here: this is what the operator looks at
when the answer is "not yet".
"""

from __future__ import annotations

import time
from collections.abc import Callable

from evolv.eval import wire

# The watch window and cadence the CLI prints, as constants so a test can assert them.
OBSERVE_TIMEOUT_S = 300.0
OBSERVE_INTERVAL_S = 10.0


def pods(context: str, namespace: str) -> list[dict]:
    """Read-only: the pods' phase, readiness, restarts, waiting reason and conditions."""
    items = wire._items(context, namespace, "pods")
    rows: list[dict] = []
    for pod in items:
        status = pod.get("status") or {}
        meta = pod.get("metadata") or {}
        waiting, restarts = "", 0
        for cs in status.get("containerStatuses") or []:
            restarts += int(cs.get("restartCount") or 0)
            for state in (cs.get("state") or {}).values():
                if isinstance(state, dict) and state.get("reason"):
                    waiting = waiting or str(state["reason"])
        rows.append(
            {
                "name": str(meta.get("name") or ""),
                "phase": str(status.get("phase") or ""),
                "ready": sum(1 for cs in status.get("containerStatuses") or [] if cs.get("ready")),
                "containers": len(status.get("containerStatuses") or []),
                "restarts": restarts,
                "waiting": waiting,
                "conditions": [
                    f"{c.get('type')}={c.get('status')}"
                    + (f"({c['reason']})" if c.get("reason") else "")
                    for c in status.get("conditions") or []
                ],
            }
        )
    return sorted(rows, key=lambda r: r["name"])


def line(elapsed: float, rows: list[dict]) -> str:
    if not rows:
        return f"{elapsed:5.0f}s  no pods"
    parts = [
        f"{r.get('name', '?')} phase={r.get('phase') or '-'} "
        f"ready={r.get('ready', 0)}/{r.get('containers', 0)} "
        f"restarts={r.get('restarts', 0)} waiting={r.get('waiting') or '-'} "
        f"conditions=[{' '.join(r.get('conditions') or ()) or '-'}]"
        for r in rows
    ]
    return f"{elapsed:5.0f}s  " + " | ".join(parts)


def watch(
    context: str,
    namespace: str,
    *,
    timeout_s: float = OBSERVE_TIMEOUT_S,
    interval_s: float = OBSERVE_INTERVAL_S,
    emit: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict]:
    """Print one line per interval until the window closes; return the last observation."""
    start = clock()
    last: list[dict] = []
    while True:
        last = pods(context, namespace)
        emit(line(clock() - start, last))
        if clock() - start >= timeout_s:
            return last
        sleep(interval_s)


def observe(context: str, namespace: str, run_id: str, manifests: list[dict]) -> list[dict]:
    """Stage, watch, and always clean up — even when the watch raises.

    The namespace carries the run label, so cleanup deletes this staging and nothing a
    concurrent session or a sealed scenario created.
    """
    from evolv.eval.cleanup import cleanup, namespace_manifest

    wire.apply(context, [namespace_manifest(namespace, run_id), *manifests])
    try:
        return watch(context, namespace)
    finally:
        cleanup(context, run_id=run_id)
