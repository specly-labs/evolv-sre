"""finalize_status: decide the verdict once the fix exists, and check it is still current.

Spec v3.1 §6. validate_findings can only judge citations and open questions, because
the fix does not exist yet. This node runs after propose_fix, re-reads the target to
catch staleness, and hands the fix to resolve_status, which is the only place a
status is decided.
"""

from __future__ import annotations

from typing import Any

from evolv.graph import arbitration
from evolv.graph import fix as fix_mod
from evolv.graph.nodes.propose import live_path, staleness
from evolv.graph.state import AgentState, budget_exhausted


class ReReadSkipped(RuntimeError):
    """No budget left for the staleness re-read."""


def make_finalize(deps: Any):
    async def finalize_status(state: AgentState) -> dict:
        rca = dict(state.get("rca") or {})
        fix = dict(state.get("fix") or {}) if state.get("fix") else None
        budget = dict(state["budget"])
        exhausted = budget_exhausted({**budget, "steps": state.get("steps", 0)})
        stale_note = ""
        if fix and fix.get("target") and not exhausted:
            ref = fix_mod.ObjRef(
                **{
                    k: fix["target"].get(k, "")
                    for k in ("kind", "name", "namespace", "uid", "resource_version")
                }
            )
            try:
                live = await deps.fetch(live_path(ref))
                stale_note = staleness(fix, live)
            except Exception as exc:  # a failed re-read must not lose the verdict
                fix["stale_unverified"] = str(exc)[:200]
        elif fix and exhausted:
            fix["stale_unverified"] = "no budget for the staleness re-read"
        status, reasons = fix_mod.resolve_status(
            rca,
            state.get("evidence") or [],
            {"exhausted": bool(exhausted), "can_loop": False},
            fix_mod.proposal_from_state({**state, "fix": fix}),
            prior=arbitration.prior_for(state.get("triage")),
        )
        rca["status"] = status
        rca["status_reasons"] = list(reasons)
        rca["status_reasons"] = reasons
        if fix is not None:
            fix["validated"] = status == "conclusive"
            rca["fix"] = fix
        return {
            "rca": rca,
            "fix": fix,
            "steps": 1,
            "notes": [
                *state.get("notes", []),
                f"status {status} ({', '.join(reasons) or 'clean'})",
                *([stale_note] if stale_note else []),
            ],
        }

    return finalize_status
