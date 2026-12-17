"""propose_fix: code-applied patches, guardrails, ownership, staleness, status."""

import pytest

from evolv.graph.fix import FixProposal, ObjRef, resolve_status, validate_proposal
from evolv.graph.nodes.propose import apply_patch, guardrails, live_path, render_diff
from evolv.graph.patchable import PATCHABLE, path_allowed

DEPLOY = {
    "apiVersion": "apps/v1",
    "kind": "Deployment",
    "metadata": {"name": "hog", "namespace": "default", "resourceVersion": "48213"},
    "spec": {
        "template": {
            "spec": {"containers": [{"name": "hog", "resources": {"limits": {"memory": "32Mi"}}}]}
        }
    },
}
PATCH = [
    {
        "op": "replace",
        "path": "/spec/template/spec/containers/0/resources/limits/memory",
        "value": "128Mi",
    }
]


@pytest.mark.parametrize("cls", ["crash_oom", "image_pull", "network_selector", "probe"])
def test_the_live_path_names_the_object(cls):
    ref = ObjRef(
        kind={
            "crash_oom": "Deployment",
            "image_pull": "Deployment",
            "network_selector": "Service",
            "probe": "Deployment",
        }[cls],
        name="hog",
        namespace="default",
    )
    path = live_path(ref)
    assert path.startswith("/") and "hog" in path and "namespaces/default" in path


def test_a_patch_applies_to_the_live_copy_and_the_diff_is_code_generated():
    after, why = apply_patch(DEPLOY, PATCH)
    assert after is not None, why
    assert (
        after["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["memory"]
        == "128Mi"
    )
    diff = render_diff(DEPLOY, after)
    assert "-            memory: 32Mi" in diff and "+            memory: 128Mi" in diff
    assert (
        DEPLOY["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["memory"]
        == "32Mi"
    ), "the live copy is never mutated"


def test_a_patch_that_does_not_apply_is_refused():
    after, why = apply_patch(DEPLOY, [{"op": "replace", "path": "/spec/nope", "value": 1}])
    assert after is None and "does not apply" in why


def test_a_path_outside_the_class_allowlist_is_refused():
    errors = guardrails(
        "crash_oom",
        [
            {
                "op": "replace",
                "path": "/spec/template/spec/containers/0/image",
                "value": "x",
            }
        ],
        kind="Deployment",
        live=None,
    )
    assert errors and "may not touch" in errors[0]


def test_a_redacted_placeholder_is_refused():
    errors = guardrails(
        "crash_oom",
        [
            {
                "op": "replace",
                "path": "/spec/template/spec/containers/0/resources",
                "value": "REDACTED",
            }
        ],
        kind="Deployment",
        live=None,
    )
    assert errors and "redacted" in errors[0]


def test_a_patch_over_the_cap_is_refused():
    ops = [
        {
            "op": "replace",
            "path": f"/spec/template/spec/containers/{i}/resources",
            "value": {},
        }
        for i in range(13)
    ]
    assert any("cap" in e for e in guardrails("crash_oom", ops, kind="Deployment", live=None))


def test_metadata_outside_the_class_allowlist_is_refused():
    assert not path_allowed("crash_oom", "/metadata/annotations/owner")
    # A label cannot hold a timestamp and a restart is not a fix: only `paused` is patchable.
    assert not path_allowed("rollout_stuck", "/spec/template/metadata/labels/restartedAt")
    assert path_allowed("rollout_stuck", "/spec/paused")


def test_every_patchable_class_names_paths():
    assert PATCHABLE and all(PATCHABLE.values())


# ---- status integration ----------------------------------------------------

EVIDENCE = [
    {
        "id": "E1",
        "source": "A0:live_object",
        "tool_call_id": "t",
        "excerpt": "x",
        "subjects": [{"kind": "Deployment", "name": "hog"}],
    }
]


def _rca() -> dict:
    return {
        "status": "conclusive",
        "root_cause": {"cls": "crash_oom", "resource": "deploy/hog"},
        "evidence_ids": ["E1"],
    }


def _patch_fix() -> FixProposal:
    return FixProposal(
        kind="patch",
        cls="crash_oom",
        target=ObjRef(kind="Deployment", name="hog", namespace="default", resource_version="48213"),
        patch_type="json_patch",
        patch=PATCH,
        derivation="peak 31Mi at kill, 4x headroom [E1]",
        evidence_ids=["E1"],
        verify=["kubectl patch ... --dry-run=server"],
    )


def test_a_validated_patch_lifts_the_no_fix_cap():
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, _patch_fix())
    assert status == "conclusive" and reasons == []


def test_without_a_fix_the_run_stays_likely():
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, None)
    assert status == "likely" and "no_validated_fix" in reasons


def test_a_patch_without_a_live_version_stays_likely():
    bad = _patch_fix().model_copy(update={"target": ObjRef(kind="Deployment", name="hog")})
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, bad)
    assert status == "likely" and "proposal_invalid" in reasons


# ---- ownership, numerics, staleness ----------------------------------------


def test_helm_ownership_is_named_with_its_release():
    from evolv.graph.ownership import detect

    obj = {
        "metadata": {
            "labels": {"app.kubernetes.io/managed-by": "Helm"},
            "annotations": {"meta.helm.sh/release-name": "api"},
        }
    }
    out = detect(obj)
    assert out["managed_by"] == "helm" and "api" in out["banner"]
    assert "reverted" in out["banner"]


def test_argocd_ownership_is_named():
    from evolv.graph.ownership import detect

    obj = {
        "metadata": {
            "annotations": {"argocd.argoproj.io/tracking-id": "web:apps/Deployment:default/web"}
        }
    }
    assert detect(obj)["managed_by"] == "argocd"


def test_an_unmanaged_object_has_no_banner():
    from evolv.graph.ownership import detect

    assert detect({"metadata": {}}) == {"managed_by": None, "banner": None}


def test_a_value_over_the_limitrange_maximum_is_caught():
    from evolv.graph.numeric import limit_range_errors

    limits = [{"spec": {"limits": [{"type": "Container", "max": {"memory": "64Mi"}}]}}]
    errors = limit_range_errors("memory", "128Mi", limits)
    assert errors and "exceeds the LimitRange" in errors[0]
    assert limit_range_errors("memory", "32Mi", limits) == []


def test_a_value_over_the_quota_hard_limit_is_caught():
    from evolv.graph.numeric import quota_errors

    quotas = [{"spec": {"hard": {"requests.memory": "1Gi"}}}]
    assert quota_errors("requests.memory", "2Gi", quotas)
    assert quota_errors("requests.memory", "512Mi", quotas) == []


def test_a_stale_proposal_is_marked():
    from evolv.graph.nodes.propose import staleness

    fix = {"target": {"resource_version": "48213"}}
    live = {"metadata": {"resourceVersion": "48300"}}
    assert "changed since" in staleness(fix, live)
    assert fix["stale"] is True
    assert staleness({"target": {"resource_version": "48300"}}, live) == ""


def test_the_broker_has_no_non_get_path(tmp_path):
    """The agent never executes a fix: the broker refuses every verb but GET."""
    import asyncio

    from evolv.broker.server import Broker, BrokerConfig
    from evolv.security.audit import AuditLog

    audit = AuditLog(tmp_path / "a.jsonl")
    broker = Broker(BrokerConfig(server="https://example.invalid"), None, audit, run_id="r")
    for verb in ("POST", "PUT", "PATCH", "DELETE"):
        status, _h, _b = asyncio.run(
            broker.handle(
                verb,
                "/api/v1/namespaces/default/deployments/hog",
                {"x-capability": broker.cfg.capability},
                b"{}",
                None,
            )
        )
        assert status == 405, verb


# ---- path review -----------------------------------------------------------


def test_containers_resolve_per_controller_kind():
    from evolv.graph.patchable import path_allowed

    assert path_allowed("crash_oom", "/spec/template/spec/containers/0/resources", "Deployment")
    assert path_allowed(
        "crash_oom",
        "/spec/jobTemplate/spec/template/spec/containers/0/resources",
        "CronJob",
    )
    assert not path_allowed("crash_oom", "/spec/template/spec/containers/0/resources", "CronJob")


def test_a_pod_rooted_finding_targets_its_controller():
    """A Pod's spec is mostly immutable; the fix belongs on the owner."""
    from evolv.graph.subjects import supports

    pod = {"kind": "Pod", "name": "hog-6f9c-abcde", "namespace": "default"}
    target = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    assert supports([pod], target)


@pytest.mark.parametrize(
    "path, value, reason",
    [
        ("/spec/template/spec/volumes", {"hostPath": {"path": "/"}}, "hostPath"),
        (
            "/spec/template/spec/volumes",
            {"hostPath": {"path": "/var/run/docker.sock"}},
            "runtime sockets",
        ),
        (
            "/spec/template/spec/tolerations",
            [{"operator": "Exists", "key": ""}],
            "wildcard toleration",
        ),
        ("/spec/ingress", [{"from": [{}]}], "allow-all"),
        (
            "/spec/ingress",
            [{"from": [{"ipBlock": {"cidr": "0.0.0.0/0"}}]}],
            "0.0.0.0/0",
        ),
        ("/spec/replicas", 0, "zero"),
    ],
)
def test_denylists_inside_allowed_paths(path, value, reason):
    from evolv.graph.patchable import denied_value

    assert any(reason in r for r in denied_value(path, value, before=None)), denied_value(
        path, value, before=None
    )


def test_a_tag_change_on_the_same_repository_is_allowed():
    from evolv.graph.patchable import denied_value

    assert (
        denied_value(
            "/spec/template/spec/containers/0/image", "registry.local/app/api:1.2", before=None
        )
        == []
    )


def test_quota_and_policy_classes_are_high_risk_with_an_approver_note():
    from evolv.graph.patchable import risk_for

    for cls in ("quota", "limits_rejected", "pdb_blocking", "network_policy"):
        risk, note = risk_for(cls, "")
        assert risk == "high" and "approver" in note, cls


def test_a_patch_carries_test_ops_for_its_pre_state():
    from evolv.graph.nodes.propose import with_tests

    patch = [
        {
            "op": "replace",
            "path": "/spec/template/spec/containers/0/resources/limits/memory",
            "value": "128Mi",
        }
    ]
    ops = with_tests(patch, DEPLOY, "48213")
    assert ops[0] == {
        "op": "test",
        "path": "/metadata/resourceVersion",
        "value": "48213",
    }
    assert ops[1]["op"] == "test" and ops[1]["value"] == "32Mi"
    assert ops[-1]["op"] == "replace"


def test_a_value_copied_from_cluster_text_is_flagged():
    from evolv.graph.nodes.propose import from_cluster_text

    state = {"evidence": [{"excerpt": "log says upgrade-to-nginx-1.27-now"}]}
    patch = [
        {
            "op": "replace",
            "path": "/spec/template/spec/containers/0/image",
            "value": "upgrade-to-nginx-1.27-now",
        }
    ]
    assert from_cluster_text("image_pull", patch, state)


def test_commands_quote_every_argument():
    import shlex

    from evolv.graph.nodes.propose import kubectl_patch, kubectl_rollout

    ref = ObjRef(kind="Deployment", name="hog; rm -rf /", namespace="default $(whoami)")
    patch = [{"op": "replace", "path": "/spec/x", "value": "a b; c"}]
    cmd = kubectl_patch(ref, patch)
    parts = shlex.split(cmd)
    assert "deployment/hog; rm -rf /" in parts, "the resource is one quoted argument"
    assert "default $(whoami)" in parts
    assert any("a b; c" in p for p in parts)
    assert "undo" in kubectl_rollout("undo", ref)


def test_a_rollout_stuck_patch_is_turned_into_an_operator_action():
    from evolv.graph.patchable import OPERATOR_FIRST, path_allowed

    assert OPERATOR_FIRST["rollout_stuck"] == "restart_controller"
    assert path_allowed("rollout_stuck", "/spec/paused")
    assert not path_allowed("rollout_stuck", "/spec/template/spec/containers/0/image")


def test_a_registry_or_repository_change_is_denied():
    from evolv.graph.patchable import denied_value

    path = "/spec/template/spec/containers/0/image"
    assert denied_value(path, "other.io/app/api:1.2", before="registry.local/app/api:1.1")
    assert denied_value(path, "registry.local/other/api:1.1", before="registry.local/app/api:1.1")
    assert (
        denied_value(path, "registry.local/app/api:1.2", before="registry.local/app/api:1.1") == []
    )
    assert (
        denied_value(path, "registry.local/app/api@sha256:abc", before="registry.local/app/api:1.1")
        == []
    )


def test_latest_is_a_warning():
    from evolv.graph.patchable import denied_value

    path = "/spec/template/spec/containers/0/image"
    assert any(":latest" in r for r in denied_value(path, "app/api:latest", before="app/api:1.0"))


def test_test_ops_do_not_count_toward_the_cap():
    from evolv.graph.nodes.propose import guardrails

    changes = [
        {"op": "replace", "path": "/spec/template/spec/containers/0/resources", "value": {}}
        for _ in range(12)
    ]
    tests = [{"op": "test", "path": f"/spec/x{i}", "value": 1} for i in range(12)]
    assert guardrails("crash_oom", tests + changes, kind="Deployment", live=None) == []
    assert guardrails("crash_oom", [*changes, changes[0]], kind="Deployment", live=None), (
        "thirteen changes still hits the cap"
    )


# ---- quantity parsing fails toward risk ------------------------------------

MEM = "/spec/template/spec/containers/0/resources/limits/memory"
CPU = "/spec/template/spec/containers/0/resources/requests/cpu"


@pytest.mark.parametrize(
    "before, after, want",
    [
        ("32Mi", "128Mi", "increase"),
        ("128Mi", "32Mi", "decrease"),
        ("1Gi", "1024Mi", ""),
        ("1M", "2Mi", "increase"),  # decimal and binary units are different quantities
        ("1.5Gi", "2Gi", "increase"),
        ("garbage", "2Gi", "unknown"),
        (None, "2Gi", "unknown"),
    ],
)
def test_memory_direction(before, after, want):
    from evolv.graph.patchable import quantity_direction

    assert quantity_direction(MEM, before, after) == want


@pytest.mark.parametrize(
    "before, after, want",
    [("500m", "0.5", ""), ("500m", "1", "increase"), ("1", "500m", "decrease")],
)
def test_cpu_direction(before, after, want):
    from evolv.graph.patchable import quantity_direction

    assert quantity_direction(CPU, before, after) == want


@pytest.mark.parametrize(
    "path",
    [
        "/spec/template/spec/containers/0/resources/requests/ephemeral-storage",
        "/spec/template/spec/containers/0/resources/limits/hugepages-2Mi",
    ],
)
def test_unmodelled_resources_are_compared_not_ignored(path):
    from evolv.graph.patchable import quantity_direction

    assert quantity_direction(path, "1Gi", "2Gi") == "increase"
    assert quantity_direction(path, "1Gi", "nonsense") == "unknown"


def test_an_unknown_change_is_at_least_medium_risk():
    from evolv.graph.patchable import risk_for

    risk, note = risk_for("crash_oom", MEM, "garbage", "2Gi")
    assert risk == "medium" and "could not be compared" in note


def test_a_limit_decrease_is_flagged_as_a_possible_oom_but_a_request_decrease_is_not():
    from evolv.graph.patchable import risk_for

    assert "new OOM" in risk_for("crash_oom", MEM, "128Mi", "32Mi")[1]
    requests = "/spec/template/spec/containers/0/resources/requests/memory"
    assert "new OOM" not in risk_for("crash_oom", requests, "128Mi", "32Mi")[1]


def test_a_non_quantity_path_is_not_a_quantity_change():
    from evolv.graph.patchable import quantity_direction

    assert quantity_direction("/spec/template/spec/containers/0/image", "a", "b") == ""


# ---- node allocatable ------------------------------------------------------

NODES = [{"metadata": {"name": "n1"}, "status": {"allocatable": {"memory": "4Gi", "cpu": "2"}}}]
PODS = [
    {"spec": {"nodeName": "n1", "containers": [{"resources": {"requests": {"memory": "3Gi"}}}]}}
]


def test_headroom_is_allocatable_minus_placed_requests():
    from evolv.graph.numeric import node_headroom

    assert node_headroom(NODES, PODS)["n1"]["memory"] == pytest.approx(1024**3)


def test_a_value_over_headroom_is_caught():
    from evolv.graph.numeric import headroom_errors, node_headroom

    headroom = node_headroom(NODES, PODS)
    assert headroom_errors("memory", "2Gi", headroom), "2Gi does not fit in 1Gi of free memory"
    assert headroom_errors("memory", "512Mi", headroom) == []


def test_a_value_exactly_equal_to_headroom_fits():
    from evolv.graph.numeric import headroom_errors, node_headroom

    headroom = node_headroom(NODES, PODS)
    assert headroom_errors("memory", "1024Mi", headroom) == []


def test_pods_without_a_node_consume_nothing():
    from evolv.graph.numeric import node_headroom

    pending = [{"spec": {"containers": [{"resources": {"requests": {"memory": "4Gi"}}}]}}]
    assert node_headroom(NODES, pending)["n1"]["memory"] == pytest.approx(4 * 1024**3)


async def test_a_failed_allocatable_read_keeps_unchecked(tmp_path):
    """If the read fails the proposal says so, and does not pretend to have checked."""
    from evolv.graph.nodes.propose import _headroom

    class _Broken:
        async def fetch(self, path):
            raise RuntimeError("nodes unavailable")

    headroom, ok = await _headroom(_Broken())
    assert headroom == {} and ok is False


def test_a_refused_patch_falls_back_to_an_operator_action():
    """A guardrail refusal must still leave the operator something to do."""
    from evolv.graph.patchable import OPERATOR_FALLBACK

    assert OPERATOR_FALLBACK["image_pull"] == "rotate_credential"
    assert OPERATOR_FALLBACK["quota"] == "adjust_quota"
    assert OPERATOR_FALLBACK["job_failure"] == "escalate_owner"


def test_failed_job_has_a_valid_human_escalation():
    proposal = FixProposal(
        kind="operator_action",
        operator_action="escalate_owner",
        target=ObjRef(kind="Job", name="batch", namespace="default"),
        evidence_ids=["E1", "E2"],
        operator_steps=["Contact the Job owner"],
        derivation="The Job reports Failed",
        cls="job_failure",
    )
    evidence = [
        {
            "id": "E1",
            "excerpt": '{"kind":"Job","metadata":{"name":"batch","namespace":"default"},"status":{"conditions":[{"type":"Failed","status":"True","reason":"BackoffLimitExceeded"}]}}',
            "subjects": [{"kind": "Job", "name": "batch", "namespace": "default"}],
        },
        {
            "id": "E2",
            "excerpt": '{"kind":"Pod","metadata":{"name":"batch-pod","namespace":"default","ownerReferences":[{"kind":"Job","name":"batch"}]},"status":{"phase":"Failed","containerStatuses":[{"lastState":{"terminated":{"reason":"Error","exitCode":1}}}]}}',
            "subjects": [
                {"kind": "Pod", "name": "batch-pod", "namespace": "default"},
                {"kind": "Job", "name": "batch", "namespace": "default"},
            ],
        },
    ]
    assert validate_proposal(proposal, {"E1", "E2"}, evidence) == []


def test_the_env_guard_and_redaction_share_one_pattern_list():
    from evolv.graph import patchable
    from evolv.security import redact

    assert patchable._SECRETISH is redact.SENSITIVE_NAME
    for name in ("DSN_URL", "PRIVATE_KEY", "CLIENT_CERT", "AUTH_TOKEN"):
        assert patchable.denied_value(
            "/spec/template/spec/containers/0/env", {"name": name, "value": "x"}, before=[]
        )


# ---- retry on rejection ----------------------------------------------------

BAD_PATCH = {
    "kind": "patch",
    "patch_type": "json_patch",
    "patch": [
        {
            "op": "replace",
            "path": "/spec/template/spec/containers/0/image",
            "value": "other.io/app/api:1",
        }
    ],
    "derivation": "d",
    "evidence_ids": ["E1"],
}
GOOD_PATCH = {
    "kind": "patch",
    "patch_type": "json_patch",
    "patch": [
        {
            "op": "replace",
            "path": "/spec/template/spec/containers/0/resources/limits/memory",
            "value": "128Mi",
        }
    ],
    "derivation": "peak 31Mi [E1]",
    "evidence_ids": ["E1"],
}


def test_rejection_codes_name_the_rule_and_the_fix():
    from evolv.graph.rejections import as_rejections, feedback

    rs = as_rejections(["an image fix keeps the registry and repository; only the tag"])
    assert rs[0].code == "repo_change_denied"
    assert "keep the registry and repository" in feedback(rs)


async def test_a_rejected_patch_is_corrected_once(tmp_path):
    from evolv.graph.builder import build_graph
    from tests.conftest import FakeLLM
    from tests.integration.test_ux2_scenarios import DEPLOY, _Cluster, _plan, _rca

    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [
                _rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")
            ],
            "Root cause:": [BAD_PATCH, GOOD_PATCH],
            "": [_rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")] * 6,
        }
    )
    deps = _Cluster(tmp_path, llm, DEPLOY)
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    out = await graph.ainvoke(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        {"configurable": {"thread_id": "t:retry"}},
        durability="sync",
    )
    fix = out.get("fix") or {}
    assert fix.get("diff"), "the corrected patch must render a diff"
    assert any("limits/memory" in op.get("path", "") for op in fix.get("patch") or [])


async def test_exhausted_retries_end_with_a_named_code(tmp_path):
    from evolv.graph.builder import build_graph
    from tests.conftest import FakeLLM
    from tests.integration.test_ux2_scenarios import DEPLOY, _Cluster, _plan, _rca

    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [
                _rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")
            ],
            "Root cause:": [BAD_PATCH] * 3,
            "": [_rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")] * 6,
        }
    )
    deps = _Cluster(tmp_path, llm, DEPLOY)
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    out = await graph.ainvoke(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        {"configurable": {"thread_id": "t:exhausted"}},
        durability="sync",
    )
    fix = out.get("fix") or {}
    assert fix.get("kind") == "operator_action", fix
    assert fix.get("refused_patch", {}).get("errors")
    assert (out.get("rca") or {}).get("status") in ("likely", "conclusive")
    assert any("path_not_allowed" in r for r in out.get("fix_rejections") or [])


# ---- allocatable details ---------------------------------------------------


def test_a_finished_pod_releases_its_requests():
    from evolv.graph.numeric import node_headroom

    done = [
        {
            "spec": {
                "nodeName": "n1",
                "containers": [{"resources": {"requests": {"memory": "4Gi"}}}],
            },
            "status": {"phase": "Succeeded"},
        },
        {
            "spec": {
                "nodeName": "n1",
                "containers": [{"resources": {"requests": {"memory": "4Gi"}}}],
            },
            "status": {"phase": "Failed"},
        },
    ]
    assert node_headroom(NODES, done)["n1"]["memory"] == pytest.approx(4 * 1024**3)


def test_init_containers_count_and_missing_requests_do_not():
    from evolv.graph.numeric import node_headroom

    pods = [
        {
            "spec": {
                "nodeName": "n1",
                "initContainers": [{"resources": {"requests": {"memory": "2Gi"}}}],
                "containers": [{"name": "app"}],
            }
        }
    ]
    assert node_headroom(NODES, pods)["n1"]["memory"] == pytest.approx(2 * 1024**3)


async def test_a_denied_namespace_is_not_counted_and_no_pod_detail_survives():
    """Only headroom and node names leave the read: no pod from any namespace."""
    from evolv.graph.nodes.propose import _headroom

    class _Deps:
        async def fetch(self, path):
            if path == "/api/v1/nodes":
                return {"items": NODES}
            return {
                "items": [
                    {
                        "metadata": {"namespace": "kube-system", "name": "secret-pod"},
                        "spec": {
                            "nodeName": "n1",
                            "containers": [{"resources": {"requests": {"memory": "3Gi"}}}],
                        },
                    },
                    {
                        "metadata": {"namespace": "default", "name": "app-pod"},
                        "spec": {
                            "nodeName": "n1",
                            "containers": [{"resources": {"requests": {"memory": "1Gi"}}}],
                        },
                    },
                ]
            }

    headroom, ok = await _headroom(_Deps(), ("kube-system",))
    assert ok
    assert list(headroom) == ["n1"], "only node names survive"
    assert headroom["n1"]["memory"] == pytest.approx(3 * 1024**3), "denied pod not counted"
    assert "secret-pod" not in str(headroom) and "app-pod" not in str(headroom)


async def test_a_resumed_node_does_not_repeat_spent_retries(tmp_path, monkeypatch):
    """State carries the retry count, so a crash mid-loop costs no repeated model calls."""
    from evolv.graph.nodes.propose import make_propose
    from tests.conftest import FakeLLM
    from tests.integration.test_ux2_scenarios import DEPLOY, _Cluster

    llm = FakeLLM({"Root cause:": [BAD_PATCH] * 5})
    deps = _Cluster(tmp_path, llm, DEPLOY)
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    state = {
        "rca": {
            "status": "conclusive",
            "root_cause": {
                "cls": "image_pull",
                "resource": "pods/hog-6f9c-abcde",
                "detail": "bad tag",
            },
        },
        "evidence": [
            {
                "id": "E1",
                "source": "t",
                "tool_call_id": "t",
                "excerpt": "x",
                "subjects": [{"kind": "Deployment", "name": "hog"}],
            }
        ],
        "namespace": "default",
        "steps": 3,
        "budget": {"steps_limit": 12},
        "fix_retries": 2,
        "fix_rejections": ["repo_change_denied: earlier"],
    }
    before = len(llm.calls)
    out = await make_propose(deps)(state)
    assert len(llm.calls) == before + 1, "only the first proposal: the budget is spent"
    assert out["fix_retries"] == 2
    assert out["fix"]["kind"] == "operator_action"
    assert "earlier" in " ".join(out["fix_rejections"])
