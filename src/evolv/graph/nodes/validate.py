"""validate_findings: deterministic gate between the model and the report."""

from __future__ import annotations

from typing import Any

from evolv.graph import arbitration
from evolv.graph import confidence as confidence_mod
from evolv.graph import questions as questions_mod
from evolv.graph.evidence import truncate, validate_rca
from evolv.graph.state import AgentState, budget_exhausted

RCA_PROMPT = """\
Symptom: {symptom}
Hypotheses: {hypotheses}
Evidence (cite ids exactly):
{evidence}

Return JSON only, matching this schema:
{{"summary": "...", "root_cause": {{"cls": "...", "resource": "kind/name", "detail": "..."}},
 "confidence": 0.0-1.0, "evidence_ids": ["E..."], "ruled_out": ["..."],
 "blast_radius": "...", "suggested_fix": {{"description": "...", "patch_diff": "...",
 "dry_run_command": "kubectl ... --dry-run=server"}}, "verification_steps": ["..."],
 "rollback_note": "...", "follow_ups": ["..."], "tools_used": ["..."]}}
Every claim must cite an existing evidence id. If the workload is healthy, use cls
"healthy" and an empty suggested_fix description of "none: no fault found".

Classify by what the workload is doing, not by the mechanism behind it: a Deployment
whose rollout is stuck is `rollout_stuck` even when a bad image tag is why, and an
image that will not pull on a healthy rollout is `image_pull`.
"""


def make_validate(deps: Any):
    async def validate_findings(state: AgentState) -> dict:
        prompt = RCA_PROMPT.format(
            symptom=state.get("symptom", ""),
            hypotheses=truncate(str(state.get("hypotheses", [])), 1500),
            evidence=truncate(
                str(
                    [
                        {k: e[k] for k in ("id", "source", "excerpt")}
                        for e in state.get("evidence", [])
                    ]
                ),
                6000,
            ),
        )
        rca = await deps.llm_json(prompt, state, key="rca")
        evidence = state.get("evidence", [])
        # One retry, with a fixed template, when the class ignores the triage prior. The
        # prior is deterministic and already in the snapshot, so a model that names a
        # different class without citing anything for it gets a second, narrower ask.
        windows = deps.windows_for(state.get("context"))
        prior = arbitration.prior_for(state.get("triage"), windows)
        verdict = arbitration.arbitrate_snapshot(rca, evidence, state.get("triage"), windows)
        if verdict.reason and not budget_exhausted(
            {**dict(state["budget"]), "steps": state.get("steps", 0)}
        ):
            retry = f"{prompt}\n\n{verdict.retry_prompt}"
            rca = await deps.llm_json(retry, state, key="correction")
            verdict = arbitration.arbitrate_snapshot(rca, evidence, state.get("triage"), windows)
        rca["triage_prior"] = prior
        rca["class_arbitration"] = verdict.reason
        errors = validate_rca(rca, evidence)
        # Structured questions only: a kind we can map to a tool, or it is dropped.
        calls, dropped = questions_mod.to_calls(rca.get("open_questions") or [], evidence)
        open_questions = [q.get("question") for q in rca.get("open_questions") or [] if q]
        rca["dropped_questions"] = dropped
        budget = dict(state["budget"])
        exhausted = budget_exhausted({**budget, "steps": state.get("steps", 0)})
        rca["answerable_questions"] = len(calls)
        # The loop decision belongs here: it decides routing, not the verdict.
        if calls:
            if questions_mod.may_loop(state):
                errors.append(
                    f"answerable open questions remain ({len(calls)}); answer them with tools"
                )
            else:
                errors.append("open questions unanswered: budget reserved for the report")
        rca["confidence"] = confidence_mod.assess(rca, evidence)["level"]
        rca["confidence_detail"] = confidence_mod.assess(rca, evidence)
        return {
            "rca": rca,
            "validation_errors": errors,
            "open_questions": open_questions if errors else [],
            "next_calls": calls if errors and questions_mod.may_loop(state) else [],
            **(questions_mod.record_loop(state) if errors and calls else {}),
            "inconclusive_reason": exhausted,
            "budget": budget,
            "steps": 1,
        }

    return validate_findings
