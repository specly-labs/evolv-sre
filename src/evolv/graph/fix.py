"""Fix proposals and the actionability gate.

Spec v3.1 §5.2 and §6.2. A `conclusive` verdict means "I can tell you what to change
and how to check it". Until UX-2 builds real patches, the only thing that can carry
that weight is an `operator_action`: a change the agent cannot express as a patch
(add node capacity, ask another team to rotate a credential) with the steps to take.

UX-2 fills in `kind="patch"` with a live-read target and a code-generated diff; this
gate does not change when it does, because it asks the proposal to validate itself.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from evolv.graph.subjects import parse_target
from evolv.refs import ObjRef  # re-exported: callers import it from here

# A closed vocabulary. Free text lives in `detail`; what unlocks a conclusion is an
# action from this list, and only for the classes it can actually fix.
# What each action must be able to point at: an action that names no such subject is
# the model picking the nearest enum value to unlock a conclusion.
REQUIRED_SUBJECTS: dict[str, tuple[str, ...]] = {
    "adjust_quota": ("ResourceQuota", "LimitRange"),
    "add_node_capacity": ("Node", "Pod"),
    "add_node_label_or_taint": ("Node", "Pod"),
    "provision_storage": ("PersistentVolumeClaim", "Pod"),
    "rotate_credential": ("Pod", "Deployment", "Secret"),
    "fix_upstream_source": ("NetworkPolicy", "Ingress", "Deployment", "ConfigMap"),
    "remove_finalizer": ("Pod", "Namespace"),
    "restart_controller": ("CronJob", "Deployment", "StatefulSet"),
    "escalate_owner": ("Job",),
}

OPERATOR_ACTIONS: dict[str, tuple[str, ...]] = {
    "adjust_quota": ("quota", "limits_rejected"),
    "add_node_capacity": ("scheduling_resources", "node_pressure"),
    "add_node_label_or_taint": ("scheduling_taint",),
    "provision_storage": ("scheduling_pvc", "volume_mount"),
    "rotate_credential": ("image_pull", "config_missing_reference", "app_rbac"),
    "fix_upstream_source": (
        "network_policy",
        "ingress_backend",
        "config_missing_reference",
        "admission_webhook",
    ),
    "remove_finalizer": ("finalizer_stuck", "namespace_terminating"),
    "restart_controller": ("cron_stale", "rollout_stuck"),
    "escalate_owner": ("job_failure",),
}

PER_CLASS_ACTIONS: dict[str, tuple[str, ...]] = {
    cls: tuple(action for action, classes in OPERATOR_ACTIONS.items() if cls in classes)
    for cls in dict.fromkeys(cls for classes in OPERATOR_ACTIONS.values() for cls in classes)
}


class FixProposal(BaseModel):
    """What UX-2 will produce. `validate_proposal` decides whether it may conclude."""

    kind: Literal["patch", "new_object", "operator_action"]
    target: ObjRef | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    patch_type: Literal["json_patch", "strategic_merge"] | None = None
    patch: Any = None
    new_manifest: dict | None = None
    operator_action: str | None = None
    operator_steps: list[str] = Field(default_factory=list)
    derivation: str = ""
    risk: Literal["low", "medium", "high"] = "medium"
    verify: list[str] = Field(default_factory=list)
    rollback: list[str] = Field(default_factory=list)
    managed_by: str | None = None
    cls: str = ""  # the failure class the proposal addresses
    detail: str = ""  # free text, never what makes a proposal valid


def proposal_from_state(state: dict) -> FixProposal | None:
    """The one path: whatever propose_fix stored, parsed, or nothing."""
    raw = state.get("fix")
    if not isinstance(raw, dict):
        return None
    try:
        return FixProposal(**raw)
    except ValueError:
        return None


def _action_from_rca(rca: dict) -> FixProposal | None:
    """The structured proposal, when the model gave one, or an operator action."""
    raw = rca.get("fix") or rca.get("fix_proposal")
    if isinstance(raw, dict):
        try:
            return FixProposal(**raw)
        except ValueError:
            return None
    fix = rca.get("suggested_fix") or {}
    steps = fix.get("operator_steps") or []
    if not steps:
        return None
    return FixProposal(
        kind="operator_action",
        operator_action=fix.get("operator_action"),
        operator_steps=steps,
        cls=(rca.get("root_cause") or {}).get("cls", ""),
        target=parse_target(
            (rca.get("root_cause") or {}).get("resource", ""),
            (rca.get("root_cause") or {}).get("namespace", ""),
        ),
        derivation=fix.get("description", ""),
        evidence_ids=list(rca.get("evidence_ids") or []),
        verify=fix.get("verification_steps") or [],
        rollback=[fix["rollback_note"]] if fix.get("rollback_note") else [],
        detail=fix.get("description", ""),
    )


def _evidence_objects(value: Any, key: str = ""):
    pending = [(key, value)]
    while pending:
        current_key, current = pending.pop()
        if isinstance(current, dict):
            yield current_key, current
            pending.extend((str(child_key), child) for child_key, child in current.items())
        elif isinstance(current, list):
            pending.extend((current_key, child) for child in current)


def _parse_evidence_excerpt(text: str) -> Any:
    if len(text) > 8192:
        return None
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
    return None


def _job_subject(item: Mapping[str, Any], target: ObjRef) -> bool:
    return any(
        ref.get("kind") == "Job"
        and ref.get("name") == target.name
        and ref.get("namespace", "") == target.namespace
        for ref in item.get("subjects") or []
    )


def _job_failed_condition(objects, target: ObjRef) -> bool:
    for key, obj in objects:
        if not isinstance(obj, dict):
            continue
        metadata = obj.get("metadata") or {}
        name = obj.get("name") or metadata.get("name")
        namespace = obj.get("namespace") or metadata.get("namespace")
        status = obj.get("status")
        status_conditions = status.get("conditions") if isinstance(status, dict) else []
        conditions = obj.get("conditions") or status_conditions or []
        if (
            (key.lower() in {"job", "jobs"} or obj.get("kind") == "Job")
            and name == target.name
            and namespace == target.namespace
            and any(c.get("type") == "Failed" and c.get("status") == "True" for c in conditions)
        ):
            return True
    return False


def _job_owned_failed_pod(objects, target: ObjRef) -> bool:
    for key, pod in objects:
        if not isinstance(pod, dict):
            continue
        if key.lower() not in {"pod", "pods", "items"} and pod.get("kind") != "Pod":
            continue
        metadata = pod.get("metadata") or {}
        name = pod.get("name") or metadata.get("name")
        owners = [pod.get("owner") or {}, *metadata.get("ownerReferences", [])]
        if (
            metadata.get("namespace") != target.namespace
            or not name
            or not any(
                owner.get("kind") == "Job" and owner.get("name") == target.name for owner in owners
            )
        ):
            continue
        terms = [pod.get("last_termination") or {}]
        status = pod.get("status") or {}
        for container in [
            *(status.get("containerStatuses") or []),
            *(status.get("initContainerStatuses") or []),
        ]:
            terms.extend((container.get("lastState") or {}).values())
            terms.extend((container.get("state") or {}).values())
        if any(
            term
            and (
                term.get("reason") not in (None, "", "Completed")
                or (isinstance(term.get("exitCode"), int) and term["exitCode"] != 0)
            )
            for term in terms
        ):
            return True
    return False


def _job_escalation_errors(
    proposal: FixProposal, evidence: Sequence[Mapping[str, Any]] | None
) -> list[str]:
    if proposal.cls != "job_failure" or proposal.target is None:
        return ["escalate_owner is valid only for job_failure on a Job target"]
    cited = set(proposal.evidence_ids)
    objects = []
    for item in evidence or []:
        if item.get("id") not in cited or not _job_subject(item, proposal.target):
            continue
        payload = _parse_evidence_excerpt(str(item.get("excerpt") or ""))
        if payload is not None:
            objects.extend(_evidence_objects(payload))
    errors = []
    if not objects:
        errors.append("job_failure evidence needs subject_refs on the target Job")
    if not _job_failed_condition(objects, proposal.target):
        errors.append("job_failure evidence needs the Job status Failed condition")
    if not _job_owned_failed_pod(objects, proposal.target):
        errors.append(
            "job_failure evidence needs an owned pod termination reason or nonzero exit code"
        )
    return errors


def validate_proposal(
    proposal: FixProposal | None,
    evidence_ids: set[str],
    evidence: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Reasons a proposal cannot carry a conclusive verdict. Empty means it can."""
    if proposal is None:
        return ["no actionable fix: conclusive needs a proposal or operator_action"]
    errors: list[str] = []
    if proposal.kind == "operator_action":
        # An enumerated action, valid for this failure class, with a target and its
        # evidence: that is what makes an operator action able to conclude.
        action = proposal.operator_action or ""
        cls = proposal.cls or ""
        if action not in OPERATOR_ACTIONS:
            errors.append(
                f"operator_action must be one of {sorted(OPERATOR_ACTIONS)}; got {action!r}"
            )
        elif cls and action not in PER_CLASS_ACTIONS.get(cls, ()):
            errors.append(f"operator_action {action!r} does not fix a {cls!r} failure")
        if not cls:
            errors.append("an operator_action must name the failure class it fixes")
        if action == "escalate_owner":
            errors.extend(_job_escalation_errors(proposal, evidence))
        if proposal.target is None:
            errors.append("an operator_action needs a target")
        if not proposal.evidence_ids:
            errors.append("an operator_action needs the evidence ids it rests on")
        else:
            wanted = REQUIRED_SUBJECTS.get(action, ())
            cited = set(proposal.evidence_ids)
            kinds = {
                str(ref.get("kind", ""))
                for e in evidence
                if e["id"] in cited
                for ref in (e.get("subjects") or [])
            }
            if wanted and not (kinds & set(wanted)):
                errors.append(
                    f"operator_action {action!r} needs evidence about one of {list(wanted)}; "
                    f"cited evidence covers {sorted(kinds) or 'nothing'}"
                )
        if not proposal.operator_steps:
            errors.append("operator_action needs at least one step")
        elif any(not s.strip() for s in proposal.operator_steps):
            errors.append("operator_action steps must not be blank")
    elif proposal.kind == "patch":
        if proposal.target is None:
            errors.append("a patch needs a target read from the live object")
        elif not proposal.target.resource_version:
            errors.append("a patch target must carry the live resourceVersion")
        if proposal.patch_type is None or proposal.patch in (None, [], {}):
            errors.append("a patch needs a patch_type and a patch")
    elif proposal.kind == "new_object" and not proposal.new_manifest:
        errors.append("new_object needs a manifest")
    if not proposal.derivation.strip():
        errors.append("a proposal needs a derivation: how the change was chosen")
    unknown = [i for i in proposal.evidence_ids if i not in evidence_ids]
    if unknown:
        errors.append(f"proposal cites unknown evidence ids: {unknown}")
    if proposal.kind == "patch" and not proposal.verify:
        errors.append("a patch needs verification commands")
    return errors


STATUS_RANK = {"conclusive": 0, "likely": 1, "inconclusive": 2}


def resolve_status(
    rca: dict,
    evidence: Sequence[Mapping[str, Any]],
    budget: dict | None,
    fix: FixProposal | None,
    prior: str = "",
) -> tuple[str, list[str]]:
    """The one place a status is decided. Pure, ordered, and complete.

    Every cap that applies is recorded, not just the first: a report that says
    "inconclusive" because of open questions should also say the fix did not
    validate, when that is true. The result is the lowest status any rule allows,
    so a later rule can only lower it, never lift it.

    Rules, in order:
      1. the model may not claim a status below what the gates allow;
      2. budget exhaustion caps at inconclusive;
      3. unanswered answerable questions cap at likely (or inconclusive if the
         budget cannot answer them);
      4. a conclusion needs a validated fix: no proposal caps at likely;
      5. a proposal that fails validation caps at likely.
    """
    budget = budget or {}
    reasons: list[str] = []
    status = str(rca.get("status") or "conclusive")
    if status not in STATUS_RANK:
        reasons.append("status_unknown")
        status = "inconclusive"

    if budget.get("exhausted"):
        reasons.append("budget_exhausted")
        status = _lowest(status, "inconclusive")

    # The triage class is a prior: naming a different one without citing anything that
    # argues with it is silence, and silence cannot conclude (v3.1.1 §8.1).
    cls = str((rca.get("root_cause") or {}).get("cls") or "")
    if prior and cls and cls != prior:
        from evolv.graph.arbitration import contradicts

        if not contradicts(evidence, set(rca.get("evidence_ids") or []), prior):
            reasons.append("class_disagrees_with_triage")
            status = _lowest(status, "likely")

    # A fallback from a security refusal is not a fix: it cannot conclude.
    if rca.get("fix_refused_by_guardrail"):
        reasons.append("fix_refused_by_guardrail")
        status = _lowest(status, "likely")

    calls = int(rca.get("answerable_questions") or 0)
    if calls:
        if budget.get("can_loop"):
            reasons.append("open_questions_answerable")
            status = _lowest(status, "likely")
        else:
            reasons.append("open_questions_unanswered")
            status = _lowest(status, "inconclusive")

    # The fix cap applies to any status a fix could have justified, so its failure is
    # recorded even when another rule already lowered the status.
    if status == "conclusive" or STATUS_RANK[status] >= STATUS_RANK["likely"]:
        if fix is None:
            reasons.append("no_validated_fix")
            status = _lowest(status, "likely")
        else:
            errors = validate_proposal(fix, {e["id"] for e in evidence}, evidence)
            if errors:
                reasons.append("proposal_invalid")
                rca["proposal_errors"] = errors
                status = _lowest(status, "likely")
            elif fix.operator_action == "escalate_owner":
                reasons.append("escalation_not_remediation")
                status = _lowest(status, "likely")
    rca["actionable"] = status == "conclusive"
    return status, reasons


def _lowest(current: str, cap: str) -> str:
    """The worse of the two: a cap may lower a status, never raise it."""
    return cap if STATUS_RANK[cap] > STATUS_RANK[current] else current
