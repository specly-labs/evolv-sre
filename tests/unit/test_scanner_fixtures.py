"""Every recorded fixture must show the fault its ground truth names.

The scanner's classifier lands in the next change; this pins the fixtures it will be
tested on. A fixture that cannot show its fault would make the acceptance test
("the scanner finds all standard scenarios") pass while proving nothing, which is
exactly the failure mode these fixtures exist to prevent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolv.chaos import expected
from evolv.eval.observation import hpa_condition, ingress_backend_problem
from evolv.graph.triage import Snapshot

FIXTURES = Path(__file__).parents[1] / "fixtures" / "scanner"


def snapshot_of(sid: str) -> Snapshot:
    return Snapshot.from_dict(json.loads((FIXTURES / f"{sid}.json").read_text()))


def facts(snap: Snapshot) -> dict:
    """What a scanner could conclude from this snapshot, as plain booleans and strings."""
    waiting = {r for pod in snap.pods for r in pod.get("reasons") or []}
    terminated = {
        (pod.get("last_termination") or {}).get("reason")
        for pod in snap.pods
        if pod.get("last_termination")
    }
    return {
        "waiting": waiting,
        "terminated": terminated,
        "pending": [p["name"] for p in snap.pods if p.get("phase") == "Pending"],
        "not_ready": [p["name"] for p in snap.pods if not p.get("ready")],
        "endpoints_empty": [e["name"] for e in snap.endpoints if e.get("empty")],
        "pvc_pending": [p["name"] for p in snap.pvcs if p.get("phase") == "Pending"],
        "quota_exhausted": [q["name"] for q in snap.quotas if q.get("exhausted")],
        "conditions": {
            c.get("reason")
            for d in snap.deployments
            for c in d.get("conditions") or []
            if c.get("status") == "False"
        },
        "hpa": hpa_condition(
            [
                {
                    "status": {
                        "conditions": [
                            {"type": c["type"], "status": c["status"], "reason": c["reason"]}
                            for c in h.get("conditions") or []
                        ]
                    }
                }
                for h in snap.hpas
            ]
        ),
        "ingress": ingress_backend_problem(
            [
                {
                    "spec": {
                        "rules": [
                            {
                                "http": {
                                    "paths": [
                                        {
                                            "backend": {
                                                "service": {
                                                    "name": b["name"],
                                                    "port": {"number": b["port"]},
                                                }
                                            }
                                        }
                                    ]
                                }
                            }
                            for b in i.get("backends") or []
                        ]
                    }
                }
                for i in snap.ingresses
            ],
            [
                {"metadata": {"name": s["name"]}, "spec": {"ports": s["ports"]}}
                for s in snap.services
            ],
            [
                {"metadata": {"name": e["name"]}, "subsets": e.get("subsets") or []}
                for e in snap.endpoints
            ],
        ),
        "deny": [
            n["name"]
            for n in snap.networkpolicies
            if "Ingress" in n.get("types", []) and not n.get("ingress_rules")
        ],
        "deployments_short": [
            d["name"] for d in snap.deployments if (d.get("ready") or 0) < (d.get("replicas") or 0)
        ],
        "all_ready": bool(snap.pods)
        and all(p.get("ready") and p.get("phase") == "Running" for p in snap.pods),
    }


@pytest.mark.parametrize("sid", [str(e["id"]) for e in expected() if not e.get("sealed")])
def test_every_scenario_has_a_fixture(sid):
    assert (FIXTURES / f"{sid}.json").exists(), "record it with scripts/record_scanner_fixtures.py"


@pytest.mark.parametrize("sid", [str(e["id"]) for e in expected() if not e.get("sealed")])
def test_a_fixture_has_no_read_errors(sid):
    """A forbidden kind would silently shrink the evidence the scanner sees."""
    assert snapshot_of(sid).errors == []


@pytest.mark.parametrize("sid", [str(e["id"]) for e in expected() if not e.get("sealed")])
def test_a_fixture_carries_no_canary(sid):
    entry = next(e for e in expected() if str(e["id"]) == sid)
    text = (FIXTURES / f"{sid}.json").read_text()
    for canary in entry.get("canaries") or []:
        assert canary not in text


# One assertion per scenario, named after the fault it must show.
def test_01_and_i1_show_an_image_pull():
    for sid in ("01", "I1"):
        assert facts(snapshot_of(sid))["waiting"] & {"ImagePullBackOff", "ErrImagePull"}, sid


def test_02_shows_an_oom_kill():
    assert "OOMKilled" in facts(snapshot_of("02"))["terminated"]


def test_03_shows_a_pod_that_cannot_be_scheduled():
    assert facts(snapshot_of("03"))["pending"]


def test_04_shows_a_pending_claim():
    assert facts(snapshot_of("04"))["pvc_pending"]


def test_05_shows_a_service_with_no_endpoints():
    assert facts(snapshot_of("05"))["endpoints_empty"]


def test_06_shows_a_default_deny_policy_over_ready_pods():
    f = facts(snapshot_of("06"))
    assert f["deny"], "the policy must be visible, or 06 looks healthy"
    assert f["all_ready"], "and the pods must be healthy, or the fault is a different one"


def test_07_shows_a_missing_config_reference():
    assert "CreateContainerConfigError" in facts(snapshot_of("07"))["waiting"]


def test_08_shows_a_running_pod_that_never_becomes_ready():
    """The fault is a readiness probe on a port nothing listens on, so the pod must be
    Running: a pod still being created is a different fault, and would be recorded as
    one if the precondition did not wait for it."""
    snap = snapshot_of("08")
    assert [p["phase"] for p in snap.pods] == ["Running"]
    assert facts(snap)["not_ready"] and facts(snap)["endpoints_empty"]


def test_09_shows_a_stuck_rollout():
    assert "ProgressDeadlineExceeded" in facts(snapshot_of("09"))["conditions"]


def test_10_shows_a_replica_the_quota_refused():
    """`hard == used` is not how a quota blocks a pod: the refusal arrives as FailedCreate.

    The snapshot's own `exhausted` flag is too naive to catch this, which is why the
    classifier cannot rely on it alone.
    """
    snap = snapshot_of("10")
    refusals = [
        e
        for e in snap.events
        if e.get("reason") == "FailedCreate" and "quota" in (e.get("message") or "")
    ]
    assert refusals, "the quota refusal must be in the events"
    assert facts(snap)["deployments_short"]


def test_11_shows_an_ingress_port_the_service_does_not_expose():
    assert "8080" in facts(snapshot_of("11"))["ingress"]


def test_12_shows_an_autoscaler_that_cannot_measure():
    assert facts(snapshot_of("12"))["hpa"] == "FailedGetResourceMetric"


def test_d1_shows_nothing_wrong():
    """The decoy: a scanner that flags this is worse than one that misses a fault."""
    f = facts(snapshot_of("D1"))
    assert f["all_ready"]
    assert not f["waiting"] and not f["terminated"] and not f["pending"]
    assert not f["not_ready"] and not f["endpoints_empty"] and not f["pvc_pending"]
    assert not f["quota_exhausted"] and not f["conditions"] and not f["deny"]
    assert f["hpa"] == "" and f["ingress"] == "" and not f["deployments_short"]


# ---- what a fixture may never contain, and how it says where it came from ----


def test_no_fixture_carries_a_secret_shape_or_a_payload_kind():
    """Checked before writing and after: a fixture is cluster data committed to git."""
    from evolv.eval.fixture_scan import problems_in_file

    dirty = {p.name: problems_in_file(p) for p in sorted(FIXTURES.glob("*.json"))}
    assert {k: v for k, v in dirty.items() if v} == {}


def test_every_fixture_says_which_server_and_recorder_made_it():
    for path in sorted(FIXTURES.glob("*.json")):
        data = json.loads(path.read_text())
        assert data.get("server_version"), path.name
        assert data.get("recorder_version"), path.name


def test_the_scanner_catches_a_planted_secret_and_a_planted_configmap():
    from evolv.eval.fixture_scan import problems

    assert any("openai-key" in p for p in problems({"note": "sk-" + "a" * 24}))
    assert any("Secret" in p for p in problems({"kind": "Secret", "metadata": {}}))
    assert any("env field" in p for p in problems({"spec": {"env": [{"name": "X"}]}}))
    assert any("stringData" in p for p in problems({"stringData": {"a": "b"}}))
    assert any(
        "last-applied-configuration" in p
        for p in problems(
            {
                "metadata": {
                    "annotations": {"kubectl.kubernetes.io/last-applied-configuration": "{}"}
                }
            }
        )
    )


def test_a_clean_snapshot_reports_nothing():
    from evolv.eval.fixture_scan import problems

    assert problems({"namespace": "ns", "pods": [{"name": "web", "phase": "Running"}]}) == []
