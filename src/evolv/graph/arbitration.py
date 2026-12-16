"""The triage class is a prior: disagreeing with it without evidence caps the verdict.

SPEC-v3.1.1 §8.1 closed the taxonomy so the scanner and the diagnosis name the same
classes, but names matching is not the same as classifying the same object the same way.
The scanner reads the cluster deterministically before any model call; when the RCA
names a different class and cites nothing that argues with the prior, the honest verdict
is `likely` and one more attempt with a fixed template.

The symptom table is the other half: many classes are symptoms of others, and a report
that names a symptom as the cause sends the operator to the wrong object.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from evolv.graph.triage import TAXONOMY
from evolv.scanner.classify import Windows
from evolv.scanner.snapshot import Snapshot

# Cause -> the classes it can present as. A row here says "this symptom does not settle
# the cause": `rollout_stuck` and empty endpoints are what an image pull failure, an
# unmet probe and a selector mismatch all look like from the board.
SYMPTOM_OF: dict[str, frozenset[str]] = {
    "image_pull": frozenset({"rollout_stuck", "probe", "network_selector", "crash_exit"}),
    "crash_oom": frozenset({"rollout_stuck", "crash_exit"}),
    "crash_exit": frozenset({"rollout_stuck"}),
    "probe": frozenset({"network_selector", "rollout_stuck"}),
    "network_selector": frozenset({"network_selector", "ingress_backend", "probe"}),
    "config_missing_reference": frozenset({"crash_exit", "rollout_stuck", "probe"}),
    "scheduling_resources": frozenset({"rollout_stuck", "probe"}),
    "quota": frozenset({"scheduling_resources", "rollout_stuck"}),
    "ingress_backend": frozenset({"network_dns", "network_policy"}),
}

# What a class looks like in the cluster, used to decide whether the model is arguing
# with the prior or ignoring it. A cited excerpt that carries one of these has engaged
# with the prior, so the verdict is not capped for silence.
HALLMARK: dict[str, tuple[str, ...]] = {
    "image_pull": ("imagepullbackoff", "errimagepull", "invalidimagename", "failed to pull"),
    "crash_oom": ("oomkilled", "exit 137"),
    "crash_exit": ("crashloopbackoff", "backoff"),
    "probe": ("not ready", "readiness", "liveness", "probe"),
    "network_selector": ("no endpoints", "no ready endpoints", "selector", "empty"),
    "config_missing_reference": ("createcontainerconfigerror", "configmap", "secret"),
    "rollout_stuck": ("progressdeadlineexceeded", "rollout", "0/"),
    "scheduling_resources": ("pending", "insufficient", "failedscheduling"),
    "quota": ("exceeded quota", "quota"),
    "ingress_backend": ("no backend", "backend", "503"),
}

# Classes that describe a capacity or context rather than a cause: when a specific class
# and one of these are both present, the specific one is the prior.
GENERIC = frozenset({"scheduling_resources", "node_pressure", "autoscaling", "rollout_stuck"})

SEVERITY_RANK = {"CRIT": 0, "WARN": 1, "INFO": 2}

RETRY_TEMPLATE = """\
Your class `{rca}` disagrees with the deterministic triage class `{prior}`, and no cited
evidence argues with it.

Triage class (a prior, not a verdict): {prior}
Its symptoms, which a different cause can also produce: {symptoms}

Either cite evidence that contradicts `{prior}`, or classify as `{prior}` and explain the
mechanism. Do not change the class to a symptom of it. Return the same JSON schema.
"""


@dataclass(frozen=True)
class Verdict:
    prior: str = ""
    rca: str = ""
    reason: str = ""
    retry_prompt: str = ""


def priority(issue: str, severity: str = "WARN") -> tuple[int, int, int]:
    """Worst severity first, then a specific class before a generic one, then taxonomy."""
    index = TAXONOMY.index(issue) if issue in TAXONOMY else len(TAXONOMY)
    return (SEVERITY_RANK.get(severity, 1), 1 if issue in GENERIC else 0, index)


def _best(pairs: list[tuple[str, str]]) -> str:
    ranked = [(priority(issue, severity), issue) for issue, severity in pairs if issue]
    return min(ranked)[1] if ranked else ""


def triage_prior(findings: Sequence[Any]) -> str:
    """The highest-priority class the scanner found, or "" when it found nothing."""
    return _best([(f.issue, f.severity) for f in findings if getattr(f, "issue", "")])


def mentions(text: str, cls: str) -> bool:
    lowered = (text or "").lower()
    return any(token in lowered for token in HALLMARK.get(cls, ())) or cls in lowered


def contradicts(evidence: Sequence[Mapping[str, Any]], cited: set[str], cls: str) -> bool:
    """Whether the model engaged with the prior: a cited excerpt carrying its hallmark."""
    return any(mentions(e.get("excerpt") or "", cls) for e in evidence if e.get("id") in cited)


def arbitrate(rca: dict, evidence: Sequence[Mapping[str, Any]], findings: Sequence[Any]) -> Verdict:
    """Compare the RCA class with the triage prior; name a retry prompt when they clash."""
    prior = triage_prior(findings)
    cls = str((rca.get("root_cause") or {}).get("cls") or "")
    if not prior or not cls or cls == prior:
        return Verdict(prior=prior, rca=cls)
    cited = set(rca.get("evidence_ids") or [])
    if contradicts(evidence or [], cited, prior):
        return Verdict(prior=prior, rca=cls)
    symptoms = ", ".join(sorted(SYMPTOM_OF.get(prior, ()))) or "none known"
    return Verdict(
        prior=prior,
        rca=cls,
        reason="class_disagrees_with_triage",
        retry_prompt=RETRY_TEMPLATE.format(rca=cls, prior=prior, symptoms=symptoms),
    )


def _pairs(
    snapshot: Snapshot | Mapping[str, Any] | None, windows: Windows | None = None
) -> list[tuple[str, str]]:
    if not isinstance(snapshot, Snapshot):
        return []
    from evolv.scanner.classify import DEFAULT_WINDOWS, matches
    from evolv.scanner.model import severity_for

    return [
        (m.issue, severity_for(m.issue, ready_replicas=m.ready_replicas))
        for m in matches(snapshot, windows or DEFAULT_WINDOWS)
    ]


def prior_for(snapshot: Snapshot | Mapping[str, Any] | None, windows: Windows | None = None) -> str:
    """The triage prior for a snapshot, using the same classifier the scanner uses."""
    return _best(_pairs(snapshot, windows))


def arbitrate_snapshot(
    rca: dict,
    evidence: Sequence[Mapping[str, Any]],
    snapshot: Snapshot | Mapping[str, Any] | None,
    windows: Windows | None = None,
) -> Verdict:
    """Arbitrate against a snapshot, the form the graph holds in state."""
    prior = prior_for(snapshot, windows)
    cls = str((rca.get("root_cause") or {}).get("cls") or "")
    if not prior or not cls or cls == prior:
        return Verdict(prior=prior, rca=cls)
    if contradicts(evidence or [], set(rca.get("evidence_ids") or []), prior):
        return Verdict(prior=prior, rca=cls)
    symptoms = ", ".join(sorted(SYMPTOM_OF.get(prior, ()))) or "none known"
    return Verdict(
        prior=prior,
        rca=cls,
        reason="class_disagrees_with_triage",
        retry_prompt=RETRY_TEMPLATE.format(rca=cls, prior=prior, symptoms=symptoms),
    )
