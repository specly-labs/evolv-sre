"""Computed confidence: a checklist per failure class, evaluated from evidence.

Spec v3.1 §6.5. A model-stated number is not calibration; the report shows High,
Medium or Low, and the checklist items behind it, so the operator can see why.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# Each item: (key, question, does the cited evidence answer it?)
Checklist = list[tuple[str, str, Callable[[str, str], bool]]]

_READING = re.compile(r"(\d+(?:\.\d+)?)\s*(mi|gi|m|g|%)?", re.I)


def _has(*patterns: str) -> Callable[[str, str], bool]:
    def check(text: str, resource: str) -> bool:
        return any(re.search(p, text, re.I) for p in patterns)

    return check


def _mentions_resource(text: str, resource: str) -> bool:
    name = (resource or "").split("/")[-1]
    return bool(name) and name.lower() in text


DIRECT_CAUSE: Checklist = [
    (
        "cause",
        "the failure state was observed, not inferred",
        _has(
            r"imagepullbackoff|errimagepull|failed to pull",
            r"oomkilled",
            r"crashloopbackoff",
            r"backoff",
            r"pending",
            r"unbound",
            r"failed",
            r"error",
            r"terminating",
        ),
    ),
    ("object", "the cited evidence names the failing object", _mentions_resource),
]

CONFIG_OBSERVED: Checklist = [
    (
        "config",
        "the limit, selector, quota or reference was read",
        _has(
            r"limits?:",
            r"requests?:",
            r"selector",
            r"quota",
            r"storageclass",
            r"configmap",
            r"probe",
            r"port",
            r"nodeSelector",
            r"taint",
        ),
    ),
    (
        "value",
        "a concrete value or state is quoted",
        _has(r"\d+\s*(mi|gi|m|%)", r"\[\]", r"none", r"0/"),
    ),
]

ALTERNATIVES: Checklist = [
    (
        "ruled_out",
        "at least one alternative was ruled out",
        _has(r"ruled", r"not the cause", r"instead", r"other"),
    ),
]

PER_CLASS: dict[str, Checklist] = {
    "crash_oom": DIRECT_CAUSE + CONFIG_OBSERVED,
    "crash_exit": DIRECT_CAUSE,
    "image_pull": DIRECT_CAUSE,
    "config_missing_reference": DIRECT_CAUSE + CONFIG_OBSERVED,
    "scheduling_resources": DIRECT_CAUSE + CONFIG_OBSERVED,
    "scheduling_taint": DIRECT_CAUSE,
    "scheduling_pvc": DIRECT_CAUSE + CONFIG_OBSERVED,
    "network_selector": DIRECT_CAUSE + CONFIG_OBSERVED,
    "network_policy": DIRECT_CAUSE + CONFIG_OBSERVED,
    "network_dns": DIRECT_CAUSE,
    "ingress_backend": DIRECT_CAUSE + CONFIG_OBSERVED,
    "rollout_stuck": DIRECT_CAUSE + CONFIG_OBSERVED,
    "job_failure": DIRECT_CAUSE,
    "quota": DIRECT_CAUSE + CONFIG_OBSERVED,
    "node_pressure": DIRECT_CAUSE,
    "admission_webhook": DIRECT_CAUSE,
    "autoscaling": DIRECT_CAUSE,
    "probe": DIRECT_CAUSE + CONFIG_OBSERVED,
}


def checklist_for(cls: str) -> Checklist:
    """An unknown class still gets the generic checklist: never a free pass."""
    return PER_CLASS.get(cls, DIRECT_CAUSE + ALTERNATIVES)


def assess(rca: dict, evidence: list[dict]) -> dict:
    """High when every item holds, Medium when most do, Low otherwise."""
    rc = rca.get("root_cause") or {}
    cls = rc.get("cls") or ""
    if cls == "healthy":
        return {
            "level": "high" if rca.get("evidence_ids") is not None else "medium",
            "items": [],
            "cls": cls,
        }
    cited = set(rca.get("evidence_ids") or [])
    text = " ".join(e.get("excerpt", "") for e in evidence if e["id"] in cited)
    items = [
        {"key": key, "question": question, "met": bool(check(text, rc.get("resource") or ""))}
        for key, question, check in checklist_for(cls)
    ]
    met = sum(1 for i in items if i["met"])
    total = len(items) or 1
    if met == total:
        level = "high"
    elif met / total >= 0.5:
        level = "medium"
    else:
        level = "low"
    return {"level": level, "items": items, "cls": cls, "met": met, "total": total}
