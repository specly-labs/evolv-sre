"""Graph-level UX-2 scenarios: the fix is proposed after validation and decides the status.

These run the whole graph with state-keyed fakes, so they prove the ordering, not just
that resolve_status works in isolation.
"""

from pathlib import Path

import pytest

from evolv.graph.builder import build_graph
from tests.conftest import FakeLLM, FakeRuntime

DEPLOY = {
    "kind": "Deployment",
    "apiVersion": "apps/v1",
    "metadata": {"name": "hog", "namespace": "default", "resourceVersion": "48213"},
    "spec": {
        "template": {
            "spec": {
                "containers": [
                    {
                        "name": "hog",
                        "image": "busybox:1.36.1-broken-tag",
                        "resources": {"limits": {"memory": "32Mi"}},
                    }
                ]
            }
        }
    },
}


def _plan() -> dict:
    return {
        "hypotheses": [{"statement": "the pod is unhealthy", "falsifying_check": "read it"}],
        "next_calls": [{"tier": "T0", "tool": "pods_list", "args": {"namespace": "default"}}],
        "capability_gap": "",
    }


def _rca(cls: str, resource: str, detail: str) -> dict:
    return {
        "summary": f"{cls} on {resource}",
        "root_cause": {"cls": cls, "resource": resource, "detail": detail},
        "evidence_ids": ["E2"],
        "suggested_fix": {"description": "see the proposal"},
        "status": "conclusive",
    }


class _Cluster(FakeRuntime):
    """FakeRuntime that answers a single-object read with a Deployment."""

    def __init__(self, tmp_path, llm, obj):
        super().__init__(tmp_path, llm)
        self.obj = obj
        self.owner = None

    async def call_tool(self, tier, name, args):
        """A pod list names its controller, as the API server's does."""
        if self.owner and tier == "T0":
            self.t0_calls.append((name, args))
            self.meter.tool(name)
            return {
                "items": [
                    {
                        "kind": "Pod",
                        "metadata": {
                            "name": f"{self.owner['name']}-6f9c-abcde",
                            "namespace": "default",
                            "ownerReferences": [self.owner],
                        },
                    }
                ]
            }
        return await super().call_tool(tier, name, args)

    async def fetch(self, path):
        segments = [s for s in path.split("/") if s]
        if path == "/api/v1/nodes":
            return {
                "items": [
                    {
                        "metadata": {"name": "n1"},
                        "status": {"allocatable": {"memory": "4Gi", "cpu": "2"}},
                    }
                ]
            }
        if path == "/api/v1/pods":
            return {"items": []}
        if self.owner and segments and segments[-1] == self.owner["name"]:
            return self.obj
        if self.owner and (segments[-1:] == ["pods"] or segments[-1:] == ["pods_list"]):
            # A pod list names the controller that owns its pods, as the API server does.
            return {
                "items": [
                    {
                        "kind": "Pod",
                        "metadata": {
                            "name": f"{self.owner['name']}-6f9c-abcde",
                            "namespace": "default",
                            "ownerReferences": [self.owner],
                        },
                    }
                ]
            }
        if len(segments) >= 2 and segments[-2] in (
            "pods",
            "networkpolicies",
            "services",
            "deployments",
            "statefulsets",
            "daemonsets",
            "configmaps",
        ):
            return self.obj
        return await super().fetch(path)


@pytest.mark.parametrize(
    "cls, resource, proposal, want",
    [
        # crash_oom: a patch that applies lifts the cap to conclusive
        (
            "crash_oom",
            "pods/hog-6f9c-abcde",
            {
                "kind": "patch",
                "patch_type": "json_patch",
                "patch": [
                    {
                        "op": "replace",
                        "path": "/spec/template/spec/containers/0/resources/limits/memory",
                        "value": "128Mi",
                    }
                ],
                "derivation": "peak 31Mi at kill, 4x headroom [E2]",
                "evidence_ids": ["E2"],
                "verify": ["kubectl patch deployment/hog -n default --dry-run=server"],
                "rollback": ["kubectl rollout undo deployment/hog -n default"],
            },
            "conclusive",
        ),
        # image_pull: an enumerated operator action is the one non-patch path
        (
            "image_pull",
            "pods/hog-6f9c-abcde",
            {
                "kind": "operator_action",
                "operator_action": "rotate_credential",
                "operator_steps": ["refresh the image pull secret"],
                "derivation": "the tag does not exist and the pull secret is stale [E2]",
                "evidence_ids": ["E2"],
            },
            "conclusive",
        ),
        # scheduling_taint: a free-text suggestion is not a fix
        (
            "scheduling_taint",
            "pods/hog-6f9c-abcde",
            {
                "kind": "patch",
                "patch_type": "json_patch",
                "patch": [
                    {
                        "op": "replace",
                        "path": "/spec/template/spec/nodeSelector",
                        "value": {"disk": "ssd"},
                    }
                ],
                "derivation": "the node carries a taint [E2]",
                "evidence_ids": ["E2"],
            },
            "likely",
        ),
    ],
)
async def test_a_scenario_reaches_its_expected_status(
    tmp_path, monkeypatch, cls, resource, proposal, want
):
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [_rca(cls, resource, "web-abc is crash_oom")],
            "Root cause:": [proposal],
            "": [_rca(cls, resource, "web-abc is crash_oom")] * 6,
        }
    )
    deps = _Cluster(Path(tmp_path), llm, DEPLOY)
    # A real pod list names the controller that owns its pods.
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    out = await graph.ainvoke(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        {"configurable": {"thread_id": f"t:{cls}"}},
        durability="sync",
    )
    rca = out.get("rca") or {}
    assert rca.get("status") == want, rca.get("status_reasons")
    if want == "conclusive":
        fix = out.get("fix") or {}
        assert fix.get("validated") is True
        # `errors` records the attempts a guardrail refused; a proposal that was then
        # repaired and validated still carries them, so the check that matters is that
        # every id it finally cites is in the ledger (next line), not that no attempt failed.
        assert set(fix.get("evidence_ids") or []) <= {e["id"] for e in out.get("evidence") or []}
    else:
        assert rca.get("status_reasons"), "a capped status names why"


CRONJOB = {
    "kind": "CronJob",
    "apiVersion": "batch/v1",
    "metadata": {"name": "nightly", "namespace": "default", "resourceVersion": "77"},
    "spec": {
        "jobTemplate": {
            "spec": {
                "template": {
                    "spec": {
                        "containers": [{"name": "job", "resources": {"limits": {"memory": "32Mi"}}}]
                    }
                }
            }
        }
    },
}


async def test_a_cronjob_patch_applies_at_jobtemplate_depth(tmp_path, monkeypatch):
    """The container root moves for a CronJob; the diff and the citation must follow it."""
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    proposal = {
        "kind": "patch",
        "patch_type": "json_patch",
        "patch": [
            {
                "op": "replace",
                "path": (
                    "/spec/jobTemplate/spec/template/spec/containers/0/resources/limits/memory"
                ),
                "value": "128Mi",
            }
        ],
        "derivation": "peak 30Mi at kill [E2]",
        "evidence_ids": ["E2"],
    }
    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [
                _rca("crash_oom", "pods/nightly-6f9c-abcde", "web-abc is crash_oom")
            ],
            "Root cause:": [proposal],
            "": [_rca("crash_oom", "pods/nightly-6f9c-abcde", "web-abc is crash_oom")] * 6,
        }
    )
    deps = _Cluster(Path(tmp_path), llm, CRONJOB)
    deps.owner = {"kind": "CronJob", "name": "nightly", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    out = await graph.ainvoke(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        {"configurable": {"thread_id": "t:cronjob"}},
        durability="sync",
    )
    fix = out.get("fix") or {}
    assert fix.get("diff"), "a CronJob patch must render a diff"
    assert "memory: 128Mi" in fix["diff"]
    assert any("jobTemplate" in op.get("path", "") for op in fix.get("patch") or [])
    assert (out.get("rca") or {}).get("status") == "conclusive", out.get("rca", {}).get(
        "status_reasons"
    )


async def test_steps_equals_node_executions(tmp_path, monkeypatch):
    """A node reports one step; the reducer adds. Count the nodes and compare."""
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [
                _rca("crash_oom", "pods/nightly-6f9c-abcde", "web-abc is crash_oom")
            ],
            "Root cause:": [
                {
                    "kind": "operator_action",
                    "operator_action": "rotate_credential",
                    "operator_steps": ["refresh the pull secret"],
                    "derivation": "d [E2]",
                    "evidence_ids": ["E2"],
                }
            ],
            "": [_rca("crash_oom", "pods/nightly-6f9c-abcde", "web-abc is crash_oom")] * 6,
        }
    )
    deps = _Cluster(Path(tmp_path), llm, DEPLOY)
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    cfg = {"configurable": {"thread_id": "t:steps"}}
    executions = 0
    async for event in graph.astream(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        cfg,
        stream_mode="updates",
    ):
        executions += len(event)
    final = (await graph.aget_state(cfg)).values
    # intake is the run's setup, not a step; every other node execution is one.
    assert final["steps"] == executions - 1, (final["steps"], executions)
    # There is one step counter, state["steps"]; the budget no longer keeps a copy,
    # because a copy written back into an adding reducer doubled the count.
    assert final["budget"].get("steps", 0) == 0, "no second, drifting counter"
    ids = [e["id"] for e in final.get("evidence") or []]
    assert len(ids) == len(set(ids)), f"evidence ids must be unique: {ids}"


async def test_a_fix_cannot_be_steered_to_another_object(tmp_path, monkeypatch):
    """The target comes from the owner chain in evidence, never from the model."""
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path / "home"))
    # The model proposes a patch against a different Deployment entirely.
    proposal = {
        "kind": "patch",
        "patch_type": "json_patch",
        "patch": [
            {
                "op": "replace",
                "path": "/spec/template/spec/containers/0/resources/limits/memory",
                "value": "128Mi",
            }
        ],
        "derivation": "peak 31Mi [E2]",
        "evidence_ids": ["E2"],
        "target": {"kind": "Deployment", "name": "payments"},
    }
    llm = FakeLLM(
        {
            "Symptom: pods failing": [_plan()] * 4,
            "Return JSON only, matching this schema": [
                _rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")
            ],
            "Root cause:": [proposal],
            "": [_rca("crash_oom", "pods/hog-6f9c-abcde", "hog is crash_oom")] * 6,
        }
    )
    deps = _Cluster(Path(tmp_path), llm, DEPLOY)
    deps.owner = {"kind": "Deployment", "name": "hog", "namespace": "default"}
    graph = build_graph(deps, checkpointer=deps.checkpointer)
    out = await graph.ainvoke(
        {"context": "minikube", "namespace": "default", "symptom": "pods failing"},
        {"configurable": {"thread_id": "t:steer"}},
        durability="sync",
    )
    fix = out.get("fix") or {}
    assert (fix.get("target") or {}).get("name") != "payments", "the model's target was used"
    assert (fix.get("target") or {}).get("name") == "hog", fix.get("target")
