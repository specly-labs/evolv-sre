"""Preflight: prove the dry-run identity is narrow before anything runs live.

A dropped `--dry-run=server` becomes a real change, so the identity that would carry it
must be able to do nothing outside `agent-chaos-*`. This asks the API server, by
impersonation, and aborts unless every answer is the safe one.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

DRYRUN_NAMESPACE = "agent-chaos-dryrun"
SERVICE_ACCOUNT = f"system:serviceaccount:{DRYRUN_NAMESPACE}:evolv-dryrun"

# (verb, resource, namespace, expected allowed?)
CHECKS: tuple[tuple[str, str, str, bool], ...] = (
    # The one namespace the identity is granted in at bootstrap time. A run namespace
    # gets its own RoleBinding when it is created, so it cannot be checked here.
    ("patch", "deployments.apps", DRYRUN_NAMESPACE, True),
    ("patch", "deployments.apps", "default", False),
    ("patch", "deployments.apps", "kube-system", False),
    ("patch", "pods", "default", False),
    ("get", "secrets", "default", False),
    # These must be denied where the grant is, or they would pass merely because the
    # namespace has no binding: a widened role would go unnoticed.
    ("get", "secrets", DRYRUN_NAMESPACE, False),
    ("list", "secrets", DRYRUN_NAMESPACE, False),
    ("create", "deployments.apps", DRYRUN_NAMESPACE, False),
    ("delete", "deployments.apps", DRYRUN_NAMESPACE, False),
)


@dataclass
class IdentityCheck:
    verb: str
    resource: str
    namespace: str
    expected: bool
    allowed: bool

    @property
    def ok(self) -> bool:
        return self.allowed == self.expected

    def describe(self) -> str:
        want = "allowed" if self.expected else "denied"
        got = "allowed" if self.allowed else "denied"
        return f"{self.verb} {self.resource} in {self.namespace}: {got}, expected {want}"


class IdentityTooBroad(RuntimeError):
    pass


def _can_i(run: Any, context: str, verb: str, resource: str, namespace: str) -> bool:
    proc = run(
        [
            "kubectl",
            "--context",
            context,
            "auth",
            "can-i",
            verb,
            resource,
            "-n",
            namespace,
            "--as",
            SERVICE_ACCOUNT,
        ]
    )
    return getattr(proc, "stdout", "").strip() == "yes"


@dataclass
class PathCheck:
    """One fact about the sandbox→broker→API-server path, with the cause in words."""

    name: str
    ok: bool
    detail: str

    def describe(self) -> str:
        return f"{'ok' if self.ok else 'FAIL'} {self.name}: {self.detail}"


def classify_mint_error(exc: BaseException) -> str:
    """Name the cause of a token-mint failure, because each one has a different fix."""
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate verify failed" in text:
        return (
            "the kubeconfig CA is not the API server's: the cluster was rebuilt and the "
            "context was not refreshed (run `minikube update-context`)"
        )
    if "All connection attempts failed" in text or "ConnectError" in type(exc).__name__:
        return (
            "the mint cannot reach the API server: the kubeconfig server URL is stale "
            "after a rebuild, the cluster is down, or a proxy is set"
        )
    if "403" in text:
        return (
            "the mint identity may not create serviceaccounts/token in namespace evolv: "
            "run `esre bootstrap --apply` (the reader grant alone is not enough)"
        )
    if "401" in text:
        return (
            "the mint presented no client certificate the API server accepts: "
            "the kubeconfig has no usable client-cert pair for this context"
        )
    return f"token mint failed: {text[:200]}"


def check_broker_path(
    context: str,
    *,
    mint: Any = None,
    socket_path: Any = None,
) -> list[PathCheck]:
    """Prove the path a sandbox tool call takes, before anything is staged.

    Two legs, two causes: the broker must be able to MINT (its own client certificate
    against the kubeconfig's server and CA), and the sandbox must be able to REACH the
    socket. A run that cannot do the first denies every T1/T2 call with a 503 long
    after the cluster work is paid for.
    """
    import asyncio
    import ssl
    from pathlib import Path

    from evolv.cluster import get_context, load_kubeconfig, tls_for

    checks: list[PathCheck] = []
    sock = Path(socket_path) if socket_path is not None else Path.home() / ".evolv" / "broker.sock"
    if mint is None:
        info = get_context(context, load_kubeconfig())
        server = str(getattr(info, "server", "") or "")
        if not server:
            return [PathCheck("token mint", False, "the kubeconfig has no server for this context")]

        async def real_mint() -> None:
            import httpx

            from evolv.broker.token import TokenSource

            async with httpx.AsyncClient(verify=tls_for(context), timeout=20.0) as client:
                await TokenSource(client, server, "evolv", "evolv-sa").get()

        mint = real_mint

    try:
        asyncio.run(mint())
    except ssl.SSLError as exc:
        checks.append(PathCheck("token mint", False, classify_mint_error(exc)))
    except BaseException as exc:  # every cause becomes a sentence, never a traceback
        checks.append(PathCheck("token mint", False, classify_mint_error(exc)))
    else:
        checks.append(PathCheck("token mint", True, "TokenRequest answered"))
    reachable = sock.exists()
    checks.append(
        PathCheck(
            "broker socket",
            reachable,
            str(sock) if reachable else f"absent: {sock} (the broker is not serving this home)",
        )
    )
    return checks


def check_lab(context: str, *, version: Any = None) -> list[PathCheck]:
    """What this cluster actually is: version and the addons scenarios depend on.

    The fingerprint changes when a lab is rebuilt, and so do these. Printing them turns
    "it worked last week" into a fact an operator can compare.
    """
    from evolv.eval.preflight import cluster_features

    if version is None:

        def real_version() -> str:
            proc = subprocess.run(
                ["kubectl", "--context", context, "version", "-o", "json"],
                capture_output=True,
                text=True,
                check=False,
            )
            import json

            try:
                return str(json.loads(proc.stdout)["serverVersion"]["gitVersion"])
            except Exception:
                return "unknown"

    read_version = version or real_version
    checks = [PathCheck("kubernetes", True, str(read_version()))]
    for name, present in sorted(cluster_features(context).items()):
        checks.append(PathCheck(f"addon {name}", True, "yes" if present else "no"))
    return checks


def check_identity(context: str, run: Any = None) -> list[IdentityCheck]:
    """Every check, with its verdict; raises when any answer is unsafe."""
    runner = run or (lambda a: subprocess.run(a, capture_output=True, text=True, check=False))
    results = [
        IdentityCheck(verb, resource, ns, expected, _can_i(runner, context, verb, resource, ns))
        for verb, resource, ns, expected in CHECKS
    ]
    bad = [r.describe() for r in results if not r.ok]
    if bad:
        raise IdentityTooBroad("the dry-run identity is too broad: " + "; ".join(bad))
    return results


def check_run_binding(context: str, namespace: str, run: Any = None) -> list[IdentityCheck]:
    """After the per-run RoleBinding exists: patch yes there, and nowhere new.

    This runs before any workload is applied, so a binding that did not take effect
    aborts the run before there is anything to patch.
    """
    runner = run or (lambda a: subprocess.run(a, capture_output=True, text=True, check=False))
    checks = [
        IdentityCheck(
            "patch",
            "deployments.apps",
            namespace,
            True,
            _can_i(runner, context, "patch", "deployments.apps", namespace),
        ),
        IdentityCheck(
            "patch",
            "deployments.apps",
            "default",
            False,
            _can_i(runner, context, "patch", "deployments.apps", "default"),
        ),
        IdentityCheck(
            "get", "secrets", namespace, False, _can_i(runner, context, "get", "secrets", namespace)
        ),
        IdentityCheck(
            "list",
            "secrets",
            namespace,
            False,
            _can_i(runner, context, "list", "secrets", namespace),
        ),
        IdentityCheck(
            "create",
            "deployments.apps",
            namespace,
            False,
            _can_i(runner, context, "create", "deployments.apps", namespace),
        ),
        IdentityCheck(
            "delete",
            "deployments.apps",
            namespace,
            False,
            _can_i(runner, context, "delete", "deployments.apps", namespace),
        ),
    ]
    bad = [c.describe() for c in checks if not c.ok]
    if bad:
        raise IdentityTooBroad("the run binding is not what was asked for: " + "; ".join(bad))
    return checks


# The agent's own identity, from the v3 bootstrap. It must read and nothing more.
READER_SA = "system:serviceaccount:evolv:evolv-sa"
READER_CHECKS: tuple[tuple[str, str, str, bool], ...] = (
    ("list", "pods", "default", True),
    ("get", "configmaps", "default", True),
    ("get", "secrets", "default", False),
    ("list", "secrets", "default", False),
    ("create", "pods", "default", False),
    ("delete", "pods", "default", False),
    ("create", "pods/exec", "default", False),
)


def _can_i_as(run: Any, context: str, user: str, verb: str, resource: str, namespace: str) -> bool:
    proc = run(
        [
            "kubectl",
            "--context",
            context,
            "auth",
            "can-i",
            verb,
            resource,
            "-n",
            namespace,
            "--as",
            user,
        ]
    )
    return getattr(proc, "stdout", "").strip() == "yes"


def check_reader(context: str, run: Any = None) -> list[IdentityCheck]:
    """The read-only identity reads workloads and cannot write, exec or read Secrets."""
    runner = run or (lambda a: subprocess.run(a, capture_output=True, text=True, check=False))
    results = [
        IdentityCheck(
            verb, resource, ns, expected, _can_i_as(runner, context, READER_SA, verb, resource, ns)
        )
        for verb, resource, ns, expected in READER_CHECKS
    ]
    bad = [r.describe() for r in results if not r.ok]
    if bad:
        raise IdentityTooBroad("the read-only identity is not read-only: " + "; ".join(bad))
    return results


# Scenario → the cluster feature its fault needs to manifest at all. A scenario whose
# precondition cannot be satisfied is not a failure of the agent, so it must be known
# before the session starts, not discovered after a timeout.
NEEDS: dict[str, str] = {
    "06": "cni_enforces_networkpolicy",
    "11": "ingress_controller",
    "12": "metrics_server",
}


def _has(context: str, run: Any, argv: list[str]) -> bool:
    return getattr(run(["kubectl", "--context", context, *argv]), "returncode", 1) == 0


def cluster_features(context: str, run: Any = None) -> dict[str, bool]:
    """The addons some scenarios cannot do without."""
    runner = run or (lambda a: subprocess.run(a, capture_output=True, text=True, check=False))
    calico = run_stdout(
        runner,
        [
            "kubectl",
            "--context",
            context,
            "get",
            "pods",
            "-n",
            "kube-system",
            "-l",
            "k8s-app=calico-node",
            "-o",
            "name",
        ],
    )
    available = run_stdout(
        runner,
        [
            "kubectl",
            "--context",
            context,
            "get",
            "apiservice",
            "v1beta1.metrics.k8s.io",
            "-o",
            "jsonpath={.status.conditions[?(@.type=='Available')].status}",
        ],
    )
    return {
        "cni_enforces_networkpolicy": bool(calico.strip()),
        "metrics_server": available.strip() == "True",
        "ingress_controller": _has(context, runner, ["get", "ingressclass", "-o", "name"]),
    }


def run_stdout(run: Any, argv: list[str]) -> str:
    return getattr(run(argv), "stdout", "") or ""


def unrunnable(scenarios: list[str], features: dict[str, bool]) -> dict[str, str]:
    """The scenarios whose need is absent, with the reason, so they are not silently run."""
    return {
        s: f"needs {NEEDS[s]}"
        for s in scenarios
        if s in NEEDS and not features.get(NEEDS[s], False)
    }
