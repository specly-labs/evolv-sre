"""Where a fix may touch an object, per failure class, and what it may never do there.

Spec v3.1 §5.2 and the PR #15 review. Two layers:

- an allowlist of paths per class, resolved per controller kind (a Deployment's
  containers live under `spec/template/spec`, a CronJob's under `jobTemplate`);
- denylists inside those paths, for the edits that would "fix" a symptom by removing
  a control: hostPath volumes, runtime sockets, wildcard tolerations, allow-all network
  policy rules, image repository changes, replicas to zero.
"""

from __future__ import annotations

import json
import re

from evolv.security.redact import SENSITIVE_NAME as _SECRETISH  # one list, never two

MAX_PATCH_OPS = 12
# A rejected proposal gets at most this many corrections before falling back.
MAX_FIX_RETRIES = 2

# Class -> path prefixes, relative to the object. `*` matches one path segment (a
# container index). Resolved per kind by `prefixes_for`.
PATCHABLE: dict[str, tuple[str, ...]] = {
    "crash_oom": ("/spec/template/spec/containers/*/resources",),
    "crash_exit": (
        "/spec/template/spec/containers/*/env",
        "/spec/template/spec/containers/*/envFrom",
    ),
    "image_pull": (
        "/spec/template/spec/containers/*/image",
        "/spec/template/spec/initContainers/*/image",
        "/spec/template/spec/imagePullSecrets",
    ),
    "config_missing_reference": (
        "/spec/template/spec/containers/*/env",
        "/spec/template/spec/containers/*/envFrom",
        "/spec/template/spec/containers/*/volumeMounts",
        "/spec/template/spec/volumes",
    ),
    "scheduling_resources": (
        "/spec/template/spec/containers/*/resources",
        "/spec/template/spec/nodeSelector",
        "/spec/template/spec/tolerations",
        "/spec/replicas",
    ),
    "scheduling_taint": (
        "/spec/template/spec/tolerations",
        "/spec/template/spec/nodeSelector",
    ),
    "scheduling_pvc": (
        "/spec/template/spec/volumes",
        "/spec/template/spec/containers/*/volumeMounts",
    ),
    "volume_mount": (
        "/spec/template/spec/volumes",
        "/spec/template/spec/containers/*/volumeMounts",
    ),
    "network_selector": ("/spec/selector", "/spec/ports"),
    "network_policy": ("/spec/ingress", "/spec/egress", "/spec/podSelector"),
    "ingress_backend": ("/spec/rules", "/spec/tls", "/spec/defaultBackend"),
    "probe": (
        "/spec/template/spec/containers/*/readinessProbe",
        "/spec/template/spec/containers/*/livenessProbe",
        "/spec/template/spec/containers/*/startupProbe",
    ),
    "quota": ("/spec/hard",),
    "limits_rejected": ("/spec/limits",),
    # A restart is not a fix for a stuck rollout: only unpausing is a patch, and the
    # class's default proposal is `rollout undo` as an operator action.
    "rollout_stuck": ("/spec/paused",),
    "autoscaling": ("/spec/minReplicas", "/spec/maxReplicas", "/spec/metrics"),
    "init_stuck": (
        "/spec/template/spec/initContainers/*/command",
        "/spec/template/spec/initContainers/*/args",
    ),
    "pdb_blocking": ("/spec/minAvailable", "/spec/maxUnavailable"),
}

# Classes whose default proposal is an operator action rather than a patch.
OPERATOR_FIRST: dict[str, str] = {
    "rollout_stuck": "restart_controller",  # the command is `kubectl rollout undo`
}

# When a patch is refused, what an operator would do instead.
OPERATOR_FALLBACK: dict[str, str] = {
    "image_pull": "rotate_credential",
    "config_missing_reference": "fix_upstream_source",
    "scheduling_pvc": "provision_storage",
    "network_policy": "fix_upstream_source",
    "ingress_backend": "fix_upstream_source",
    "quota": "adjust_quota",
    "limits_rejected": "adjust_quota",
    "scheduling_resources": "add_node_capacity",
    "job_failure": "escalate_owner",
}

# Classes whose fix changes policy someone else owns: always high risk, approver needed.
APPROVER_REQUIRED = frozenset({"quota", "limits_rejected", "pdb_blocking", "network_policy"})

# Container-spec roots by controller kind. A Pod's own spec is mostly immutable, so a
# Pod-rooted finding is resolved to its owning controller before a patch is proposed.
SPEC_ROOTS: dict[str, str] = {
    "Deployment": "/spec/template/spec",
    "ReplicaSet": "/spec/template/spec",
    "StatefulSet": "/spec/template/spec",
    "DaemonSet": "/spec/template/spec",
    "Job": "/spec/template/spec",
    "CronJob": "/spec/jobTemplate/spec/template/spec",
}


def prefixes_for(cls: str, kind: str = "Deployment") -> tuple[str, ...]:
    """The class's allowed prefixes, with the container root resolved for the kind."""
    root = SPEC_ROOTS.get(kind)
    out = []
    for prefix in PATCHABLE.get(cls, ()):
        if root and prefix.startswith("/spec/template/spec"):
            out.append(root + prefix[len("/spec/template/spec") :])
        else:
            out.append(prefix)
    return tuple(out)


def path_allowed(cls: str, path: str, kind: str = "Deployment") -> bool:
    for prefix in prefixes_for(cls, kind):
        head, _, tail = prefix.partition("*")
        if not tail:
            if path == prefix or path.startswith(prefix + "/"):
                return True
        elif path.startswith(head) and tail in path[len(head) :]:
            return True
    return False


def denied_value(path: str, value: object, *, before: object) -> list[str]:
    """Denylists inside allowed paths: edits that remove a control, not a fault."""
    import json

    text = json.dumps(value, default=str)
    reasons: list[str] = []
    if path.endswith("/volumes") or "/volumes/" in path:
        if "hostPath" in text:
            reasons.append("hostPath volumes are never proposed: they mount the node")
        if "docker.sock" in text or "containerd.sock" in text or "/var/run/" in text:
            reasons.append("container runtime sockets are never mounted")
    if path.endswith("/tolerations") and "Exists" in text and '"key": ""' in text.replace(" ", " "):
        reasons.append("a wildcard toleration removes scheduling constraints")
    if path.startswith("/spec/ingress") or path.startswith("/spec/egress"):
        compact = "".join(text.split())
        if '"from":[{}]' in compact or '"to":[{}]' in compact or compact in ("[{}]", "{}"):
            reasons.append("an allow-all network policy rule removes the control")
        if "0.0.0.0/0" in text:
            reasons.append("a 0.0.0.0/0 rule allows every source or destination")
    if path.endswith("/image"):
        # Only the tag or digest may change: a different registry or repository pulls a
        # different image, which is not a fix for a pull failure.
        if before is not None and image_repo(str(before)) != image_repo(str(value)):
            reasons.append(
                "an image fix keeps the registry and repository; only the tag or digest may "
                "change (a repository change is high risk and needs an approver)"
            )
        elif not image_repo(str(value)):
            reasons.append("an image value must name a repository")
        elif ":latest" in text:
            reasons.append("warning: :latest is not reproducible; pin a tag or digest")
    if path.endswith("/env"):
        reasons += _env_reasons(path, value, before)
    if path.endswith("/replicas"):
        try:
            n = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            reasons.append("replicas must be an integer")
        else:
            if n <= 0:
                reasons.append("scaling to zero takes the workload down")
    return reasons


_RISK_RANK = {"low": 0, "medium": 1, "high": 2}


def risk_for(
    cls: str, path: str = "", before: object = None, after: object = None
) -> tuple[str, str]:
    """(risk, note) for a class's proposal, raised when a quantity goes up unchecked.

    An increase in memory, CPU or replicas while node allocatable is unread is not a
    low-risk edit: the node may not have room. A *decrease* of a limit is a possible
    new OOM, which is worth saying out loud even though it shrinks the request.
    """
    risk, note = "low", ""
    if cls in APPROVER_REQUIRED:
        risk, note = "high", "changes policy someone else owns: an approver must confirm"
    elif cls == "image_pull":
        risk, note = "medium", "an image change needs a pull from the registry"

    direction = quantity_direction(path, before, after)
    if direction == "increase":
        risk = _raise(risk, "medium")
        note = (note + "; " if note else "") + (
            "a resource increase whose node allocatable was not checked"
        )
    elif direction == "unknown":
        risk = _raise(risk, "medium")
        note = (note + "; " if note else "") + (
            f"the quantity at {path} could not be compared, so the change is unchecked"
        )
    elif direction == "decrease" and _is_limit(path):
        risk = _raise(risk, "medium")
        note = (note + "; " if note else "") + (
            "a lower limit can be a new OOM; check observed peak before applying"
        )
    return risk, note


def _raise(current: str, floor: str) -> str:
    return floor if _RISK_RANK[floor] > _RISK_RANK[current] else current


def quantity_direction(path: str, before: object, after: object) -> str:
    """increase, decrease, unknown or '' for a resource path.

    `unknown` is the safe answer for anything this parser does not understand: an
    unrecognised unit, a decimal, a resource it does not model (ephemeral-storage,
    hugepages) or garbage. An unknown change is never read as "no change", because
    silence there would let an unchecked increase pass as low risk.
    """
    if not _QUANTITY_PATH.search(str(path)):
        return ""
    if before is None or after is None:
        return "unknown"
    try:
        from evolv.graph.numeric import parse_quantity

        old, new = parse_quantity(before), parse_quantity(after)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "unknown"
    if new > old:
        return "increase"
    return "decrease" if new < old else ""


# A resource path: .../resources/limits/memory, .../resources/requests/cpu, replicas.
_QUANTITY_PATH = re.compile(
    r"/(resources/(requests|limits)/(memory|cpu|ephemeral-storage|hugepages[^/]*)|replicas)$"
)


def _is_limit(path: str) -> bool:
    return "/limits/" in str(path) or str(path).endswith("/limits")


def image_repo(image: str) -> str:
    """The registry and repository of an image reference, without tag or digest."""
    name = image.split("@", 1)[0]
    head, _, last = name.rpartition("/")
    if ":" in last:
        last = last.split(":", 1)[0]
    return f"{head}/{last}" if head else last


def _env_reasons(path: str, value: object, before: object) -> list[str]:
    """An env patch is the one path that can quietly point a workload at a Secret."""
    entries = value if isinstance(value, list) else [value]
    previous = before if isinstance(before, list) else ([] if before is None else [before])
    existing_refs = {
        json.dumps({k: v for k, v in (e.get("valueFrom") or {}).items()}, sort_keys=True)
        for e in previous
        if isinstance(e, dict)
    }
    reasons: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            reasons.append("an env entry must be an object")
            continue
        name = str(entry.get("name", ""))
        if _SECRETISH.search(name):
            reasons.append(f"env {name!r} looks like a credential; it is not ours to set")
        source = entry.get("valueFrom")
        if source is None:
            continue
        key = json.dumps(source, sort_keys=True)
        if key not in existing_refs:
            reasons.append(
                f"env {name!r} introduces a new valueFrom reference; only one that "
                "already existed may be patched"
            )
    return reasons
