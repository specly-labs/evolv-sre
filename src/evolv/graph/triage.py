"""Triage for the graph: the failure signature and the prompt summary.

The read model and the rules live in `evolv.scanner`, because the scanner and this
node must classify identically (SPEC-v3.1 §2.1). What stays here is the graph's own
surface: the taxonomy, the signature the runbooks are keyed on, and the text the plan
node puts in front of the model.
"""

from __future__ import annotations

import json

from evolv.memory.runbooks import signature as make_signature
from evolv.scanner.classify import DEFAULT_WINDOWS, Windows, first
from evolv.scanner.snapshot import Snapshot, ingress_backends, triage_snapshot

__all__ = [
    "PENDING_TAXONOMY",
    "TAXONOMY",
    "Snapshot",
    "ingress_backends",
    "signature_for",
    "snapshot_json",
    "summarize_for_prompt",
    "triage_snapshot",
]

# Failure taxonomy (spec 10).
TAXONOMY = [
    "image_pull",
    "crash_oom",
    "crash_exit",
    "probe",
    "scheduling_resources",
    "scheduling_taint",
    "scheduling_pvc",
    "config_missing_reference",
    "network_selector",
    "network_policy",
    "network_dns",
    "ingress_backend",
    "rollout_stuck",
    "job_failure",
    "quota",
    "node_pressure",
    "admission_webhook",
    "autoscaling",
    "healthy",
]

# SPEC-v3.1.1 §5 adds these; none is in the closed vocabulary yet, and adding one is a
# design decision, not a rename. A development scenario may never expect one of them —
# only a held-out scenario may, which is how the gap stays visible instead of being
# mistaken for a scanner that works.
PENDING_TAXONOMY = (
    "cron_stale",
    "statefulset_blocked",
    "daemonset_incomplete",
    "eviction",
    "finalizer_stuck",
    "namespace_terminating",
    "app_rbac",
    "pdb_blocking",
    "init_stuck",
    "limits_rejected",
    "crd_condition",
)


def _classify(snap: Snapshot, windows: Windows = DEFAULT_WINDOWS) -> tuple[str, str, str]:
    """(kind, reason, error_class): the worst thing the shared classifier found."""
    return first(snap, windows)


def signature_for(snap: Snapshot, windows: Windows = DEFAULT_WINDOWS) -> str:
    kind, reason, error_class = _classify(snap, windows)
    return make_signature(kind, reason, error_class)


def snapshot_json(snap: Snapshot) -> str:
    return json.dumps(snap.as_dict(), default=str)[:8000]


def summarize_for_prompt(snap: Snapshot) -> str:
    return json.dumps(snap.as_dict(), default=str)[:6000]
