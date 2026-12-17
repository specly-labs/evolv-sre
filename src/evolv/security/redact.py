"""Redaction pipeline applied at ingestion, before state, LLM, logs or TUI.

Structural rules understand Kubernetes objects; pattern rules scrub free text
(logs, events, annotations). Placeholders are stable so correlation survives.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

# One list, shared with the patch env guard: two lists would drift apart.
SENSITIVE_NAME = re.compile(
    r"password|passwd|token|secret|key|credential|dsn|private|cert|auth|api[_-]?key", re.I
)
DROP_ANNOTATIONS = {"kubectl.kubernetes.io/last-applied-configuration"}
DROP_FIELDS = {"managedFields"}
CONTAINER_LISTS = {"containers", "initContainers", "ephemeralContainers"}

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b")),
    (
        "pem",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    ),
    ("aws", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("gcp", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}")),
    ("urlcreds", re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@")),
    (
        "secretkv",
        re.compile(
            r"(?i)\b(password|passwd|token|secret|api[_-]?key)\b\s*[:=]\s*(\"[^\"]{4,}\"|'[^']{4,}'|\S{6,})"
        ),
    ),
]
HIGH_ENTROPY = re.compile(r"[A-Za-z0-9+/=_-]{20,}")


def placeholder(kind: str, value: str) -> str:
    return f"[REDACTED:{kind}:{hashlib.sha256(value.encode()).hexdigest()[:6]}]"


def entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s).values()
    return -sum((n / len(s)) * math.log2(n / len(s)) for n in counts)


def _looks_secret(s: str) -> bool:
    if len(s) < 24 or s.isdigit() or (s.isalpha() and s.lower() == s):
        return False
    if s.startswith(("http://", "https://", "sha256:", "evolv")):
        return False
    return entropy(s) >= 3.6


def redact_text(text: str) -> str:
    """Scrub free text: logs, events, annotation values, error strings."""
    if not text:
        return text
    if len(text) < 19 and ":" not in text and "=" not in text:
        return text
    if "eyJ" in text and "." in text:
        text = PATTERNS[0][1].sub(lambda m: placeholder("jwt", m.group(0)), text)
    if "-----BEGIN " in text:
        text = PATTERNS[1][1].sub(lambda m: placeholder("pem", m.group(0)), text)
    if "AKIA" in text or "ASIA" in text:
        text = PATTERNS[2][1].sub(lambda m: placeholder("aws", m.group(0)), text)
    if "AIza" in text:
        text = PATTERNS[3][1].sub(lambda m: placeholder("gcp", m.group(0)), text)
    if any(char.isspace() for char in text):
        text = PATTERNS[4][1].sub(lambda m: placeholder("bearer", m.group(0)), text)
    if "://" in text:
        pat = PATTERNS[5][1]
        text = pat.sub(lambda m: f"{m.group(1)}{placeholder('urlcreds', m.group(0))}@", text)
    if ":" in text or "=" in text:
        pat = PATTERNS[6][1]
        text = pat.sub(lambda m: f"{m.group(1)}={placeholder('value', m.group(2))}", text)
    if len(text) >= 20:
        text = HIGH_ENTROPY.sub(
            lambda m: (
                placeholder("entropy", m.group(0)) if _looks_secret(m.group(0)) else m.group(0)
            ),
            text,
        )
    return text


def _redact_env(env: list[dict]) -> list[dict]:
    out = []
    for item in env:
        item = dict(item)
        name = item.get("name", "")
        if "value" in item and SENSITIVE_NAME.search(name):
            item["value"] = placeholder("env", str(item["value"]))
        vf = item.get("valueFrom")
        if isinstance(vf, dict) and "secretKeyRef" in vf:
            ref = dict(vf["secretKeyRef"])
            ref.pop("optional", None)
            item["valueFrom"] = {"secretKeyRef": ref}  # reference kept, value never read
        out.append(item)
    return out


def _redact_container(c: dict) -> dict:
    c = dict(c)
    for key in ("env", "envFrom"):
        if key == "env" and isinstance(c.get(key), list):
            c[key] = _redact_env(c[key])
        elif key == "envFrom" and isinstance(c.get(key), list):
            c[key] = [
                {"secretRef": {"name": e["secretRef"].get("name")}} if "secretRef" in e else e
                for e in c[key]
            ]
    return c


def redact_object(obj: Any) -> Any:
    """Structural redaction for Kubernetes objects. Secrets are refused outright."""
    if isinstance(obj, list):
        return [redact_object(item) for item in obj]
    if not isinstance(obj, dict):
        return obj
    kind = obj.get("kind")
    if kind == "Secret" or (isinstance(obj.get("items"), list) and obj.get("kind") == "SecretList"):
        return {"kind": "Secret", "redacted": True}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k in DROP_FIELDS:
            continue
        if k == "metadata" and isinstance(v, dict):
            md = {kk: vv for kk, vv in v.items() if kk != "annotations" and kk not in DROP_FIELDS}
            ann = {
                ak: av
                for ak, av in (v.get("annotations") or {}).items()
                if ak not in DROP_ANNOTATIONS
            }
            if ann:
                md["annotations"] = {ak: redact_text(str(av)) for ak, av in ann.items()}
            out[k] = md
        elif k == "data" and kind == "ConfigMap":
            out[k] = {dk: placeholder("configmap", str(dv)) for dk, dv in (v or {}).items()}
        elif k == "stringData":
            out[k] = {dk: placeholder("configmap", str(dv)) for dk, dv in (v or {}).items()}
        elif k == "spec" and isinstance(v, dict) and "template" in v:
            spec = dict(v)
            tmpl = dict(spec.get("template") or {})
            pspec = dict(tmpl.get("spec") or {})
            if isinstance(pspec.get("containers"), list):
                pspec["containers"] = [_redact_container(c) for c in pspec["containers"]]
            if isinstance(pspec.get("initContainers"), list):
                pspec["initContainers"] = [_redact_container(c) for c in pspec["initContainers"]]
            tmpl["spec"] = pspec
            spec["template"] = tmpl
            out[k] = spec
        elif k in CONTAINER_LISTS and isinstance(v, list):
            out[k] = [_redact_container(c) for c in v]
        elif isinstance(v, (dict, list)):
            out[k] = redact_object(v)
        elif isinstance(v, str):
            out[k] = redact_text(v)
        else:
            out[k] = v
    return out


def redact_bytes(data: bytes, limit: int = 200_000) -> str:
    return redact_text(data[:limit].decode("utf-8", "replace"))
