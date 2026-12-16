"""A record must say enough for a run to be reviewed after the terminal is gone."""

from __future__ import annotations

import pytest

from evolv.eval.harness import Caps, Meter, run_scenario
from evolv.scanner.snapshot import Snapshot


def meter() -> Meter:
    return Meter(caps=Caps(run_usd=10.0, session_usd=10.0), model="gpt-6-luna")


def test_a_record_carries_the_prior_reasons_and_provenance():
    m = meter()
    snap = Snapshot(namespace="agent-lab")
    snap.pods = [
        {
            "name": "api-1",
            "phase": "Running",
            "ready": False,
            "started": None,
            "restarts": 0,
            "reasons": ["ImagePullBackOff"],
        }
    ]

    def run() -> dict:
        m.add(1_000, 200)
        m.record_call("triage_and_plan", 1_000, 200)
        m.add(800, 100)
        m.record_call("triage_and_plan", 800, 100)
        return {
            "steps": 4,
            "triage": snap,
            "rca": {
                "status": "likely",
                "status_reasons": ["class_disagrees_with_triage", "no_validated_fix"],
                "root_cause": {"cls": "rollout_stuck"},
            },
            "fix_rejections": [
                "path_not_allowed: /spec/replicas is outside the allowlist",
                "repo_change_denied: another registry",
            ],
            "evidence": [
                {"id": "E1", "tier": "A0", "origin": "triage"},
                {"id": "E2", "tier": "T0", "origin": "tool"},
                {"id": "E3", "tier": "A0", "origin": "triage"},
            ],
        }

    record = run_scenario("01", 1, meter=m, run=run, cleanup=lambda: None)

    assert record.triage_classes == ["image_pull"]
    assert record.category == "rollout_stuck"
    assert record.status_reasons == ["class_disagrees_with_triage", "no_validated_fix"]
    assert record.rejection_codes == ["path_not_allowed", "repo_change_denied"]
    assert record.loops == 1, "a second triage_and_plan call is one loop"
    assert record.evidence_tiers == {"A0": 2, "T0": 1}
    assert record.evidence_origins == {"triage": 2, "tool": 1}


def test_an_empty_run_has_empty_diagnostics_rather_than_missing_keys():
    m = meter()
    record = run_scenario(
        "08",
        1,
        meter=m,
        run=lambda: {"steps": 0, "rca": {"status": "inconclusive"}},
        cleanup=lambda: None,
    )
    assert record.triage_classes == []
    assert record.status_reasons == []
    assert record.rejection_codes == []
    assert record.loops == 0
    assert record.evidence_tiers == {}


@pytest.mark.parametrize("key", ["triage_classes", "status_reasons", "rejection_codes", "loops"])
def test_the_fields_survive_the_dict_round_trip(key):
    m = meter()
    record = run_scenario(
        "02",
        1,
        meter=m,
        run=lambda: {"steps": 0, "rca": {"status": "inconclusive"}},
        cleanup=lambda: None,
    )
    assert key in record.as_dict()
