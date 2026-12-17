"""UX-3's definition of done: the scanner finds every standard scenario, none on the decoy.

Each fixture is one recorded snapshot (`scripts/record_scanner_fixtures.py`). The scan
runs offline, in milliseconds, with no cluster and no model — which is the point: a
detector that needs a live cluster to be tested is a detector nobody tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolv.chaos import expected
from evolv.scanner.scan import sanitize, scan
from evolv.scanner.snapshot import Snapshot

FIXTURES = Path(__file__).parents[1] / "fixtures" / "scanner"
CLUSTER_FP = "fixture"


def snapshot_of(sid: str) -> Snapshot:
    return Snapshot.from_dict(json.loads((FIXTURES / f"{sid}.json").read_text()))


def issues(sid: str) -> set[str]:
    return {finding.issue for finding in scan(snapshot_of(sid), CLUSTER_FP)}


@pytest.mark.parametrize(
    "sid,cls",
    [(str(e["id"]), e["cls"]) for e in expected() if e["cls"] != "healthy" and not e.get("sealed")],
    ids=lambda v: str(v),
)
def test_the_scanner_finds_the_scenario_its_ground_truth_names(sid, cls):
    found = issues(sid)
    assert cls in found, f"{sid}: expected {cls}, found {sorted(found)}"


def test_the_scanner_finds_nothing_on_the_decoy():
    findings = scan(snapshot_of("D1"), CLUSTER_FP)
    assert findings == [], [(f.issue, f.workload.name, f.detail) for f in findings]


def test_a_finding_names_the_controller_not_the_pod():
    findings = scan(snapshot_of("02"), CLUSTER_FP)
    oom = next(f for f in findings if f.issue == "crash_oom")
    assert oom.workload.kind == "Deployment", oom.workload
    assert oom.workload.name == "hog"


def test_grouped_replicas_are_one_finding_with_a_count():
    findings = [f for f in scan(snapshot_of("02"), CLUSTER_FP) if f.issue == "crash_oom"]
    assert len(findings) == 1, "ten replicas are one row"
    assert findings[0].count >= 1


def test_ids_are_stable_across_refreshes():
    first = {f.id for f in scan(snapshot_of("05"), CLUSTER_FP)}
    again = {f.id for f in scan(snapshot_of("05"), CLUSTER_FP)}
    assert first == again


def test_an_id_changes_with_the_cluster_fingerprint():
    here = {f.id for f in scan(snapshot_of("05"), "cluster-a")}
    there = {f.id for f in scan(snapshot_of("05"), "cluster-b")}
    assert here.isdisjoint(there)


def test_severity_is_ordered_worst_first():
    findings = scan(snapshot_of("10"), CLUSTER_FP)
    rank = {"CRIT": 0, "WARN": 1, "INFO": 2}
    assert [rank[f.severity] for f in findings] == sorted(rank[f.severity] for f in findings)


def test_a_detail_is_one_short_printable_line():
    findings = scan(snapshot_of("07"), CLUSTER_FP)
    assert findings
    for finding in findings:
        assert len(finding.detail) <= 80
        assert "\n" not in finding.detail


def test_control_characters_are_stripped_not_escaped():
    assert sanitize("boom\x1b[31mred\x00") == "boomred"
    assert sanitize("x" * 200) == "x" * 80


def test_06_is_reported_as_a_hint_the_agent_must_investigate():
    """No pod, event or endpoint proves a policy blackhole, so it is never ranked as a fault."""
    findings = [f for f in scan(snapshot_of("06"), CLUSTER_FP) if f.issue == "network_policy"]
    assert findings, "the hint is the only signal this scenario has"
    assert all(f.unverified and f.severity != "CRIT" for f in findings)


def test_a_hint_sorts_after_every_real_finding():
    for sid in [str(e["id"]) for e in expected() if not e.get("sealed")]:
        states = [f.unverified for f in scan(snapshot_of(sid), CLUSTER_FP)]
        assert states == sorted(states), f"{sid}: a hint must come last"


# ---- the scenarios written after the classifier, never tuned on ----


def test_31_a_failed_job_uses_its_own_taxonomy_class():
    assert issues("31") == {"job_failure"}


def test_13_a_crash_loop_is_found_as_crash_exit():
    found = issues("13")
    assert "crash_exit" in found, sorted(found)


def test_28_a_selector_matching_nothing_is_found_as_network_selector():
    found = issues("28")
    assert "network_selector" in found, sorted(found)


def test_the_held_out_scenarios_produce_no_extra_rows():
    """An extra row is as much a failure as a missing one: it sends a reader elsewhere."""
    for sid, cls in (("13", "crash_exit"), ("28", "network_selector")):
        assert issues(sid) == {cls}, sorted(issues(sid))


@pytest.mark.xfail(
    strict=True,
    reason="fixed: a crash loop with nothing ready is CRIT. If this passes, the fix regressed",
)
def test_a_crash_loop_with_nothing_ready_is_only_a_warning():
    """The defect 13 exposed, kept as a test that must now fail.

    `severity_for` escalated only the classes listed in CRIT, so a crash loop with no
    ready capacity came out WARN while SPEC-v3.1 §2.1 says CRIT. Severity is now decided
    by the ready count, and this assertion is the shape of the old behaviour: strict
    xfail means the suite breaks if it ever becomes true again.
    """
    finding = next(f for f in scan(snapshot_of("13"), CLUSTER_FP) if f.issue == "crash_exit")
    assert finding.severity == "WARN"


def test_a_crash_loop_with_nothing_ready_is_crit():
    finding = next(f for f in scan(snapshot_of("13"), CLUSTER_FP) if f.issue == "crash_exit")
    assert finding.severity == "CRIT"
