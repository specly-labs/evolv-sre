"""Chaos scenarios: apply or clean the tier-local fixtures the evals run against.

Same kubectl identity as bootstrap, but a separate module and namespace guard: only
namespaces named agent-chaos-* are touched, and only when policy tier is local.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from evolv.k8scli import Step, kubectl

CHAOS_DIR = Path(__file__).parent / "chaos"
NAMESPACE_PREFIX = "agent-chaos-"

ChaosStep = Step
EXPECTED_FILE = "expected.yaml"


def scenarios() -> list[Path]:
    if not CHAOS_DIR.exists():
        return []
    return sorted(p for p in CHAOS_DIR.glob("*.yaml") if p.name != EXPECTED_FILE)


def expected() -> list[dict]:
    """Ground truth per scenario, in `id` order (empty when none is shipped)."""
    import yaml

    path = CHAOS_DIR / EXPECTED_FILE
    if not path.exists():
        return []
    return sorted(yaml.safe_load(path.read_text()), key=lambda e: str(e["id"]))


def _guard(path: Path) -> str | None:
    """Every manifest must declare a chaos namespace; return its name."""
    import yaml

    names = set()
    for doc in yaml.safe_load_all(path.read_text()):
        ns = ((doc or {}).get("metadata") or {}).get("namespace")
        if ns:
            names.add(ns)
    if not names:
        return None
    for ns in names:
        if not ns.startswith(NAMESPACE_PREFIX):
            raise ValueError(f"{path.name}: namespace {ns} is outside {NAMESPACE_PREFIX}*")
    return sorted(names)[0]


def _namespaces() -> list[str]:
    """Every chaos namespace the fixtures create, in order."""
    import yaml

    names = []
    for path in _unsealed_scenarios():
        for doc in yaml.safe_load_all(path.read_text()):
            doc = doc or {}
            meta = doc.get("metadata") or {}
            ns = meta.get("name") if doc.get("kind") == "Namespace" else meta.get("namespace")
            if ns and ns.startswith(NAMESPACE_PREFIX) and ns not in names:
                names.append(ns)
    return sorted(names)


def _kubectl(context: str, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return kubectl(context, *args, stdin=stdin)


def _run(context: str, action: list[str], path: Path) -> ChaosStep:
    ns = _guard(path)
    if ns is None:
        return ChaosStep(path.name, False, "no namespace in manifest")
    res = _kubectl(context, *action, "-f", "-", stdin=path.read_text())
    return ChaosStep(path.name, res.returncode == 0, (res.stderr or res.stdout).strip()[:300])


def _unsealed_scenarios() -> list[Path]:
    sealed = {str(e["id"]) for e in expected() if e.get("sealed")}
    return [path for path in scenarios() if path.stem.split("_", 1)[0] not in sealed]


def apply_chaos(context: str) -> list[ChaosStep]:
    return [_run(context, ["apply"], path) for path in _unsealed_scenarios()]


def clean_chaos(context: str) -> list[ChaosStep]:
    steps = [_run(context, ["delete", "--ignore-not-found"], p) for p in _unsealed_scenarios()]
    for ns in _namespaces():
        res = _kubectl(context, "delete", "namespace", ns, "--ignore-not-found")
        steps.append(ChaosStep(f"namespace {ns}", res.returncode == 0, res.stderr.strip()[:300]))
    return steps
