"""The status rule, structural question coverage, enumerated actions, legacy confidence."""

import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from evolv.graph.fix import (
    PER_CLASS_ACTIONS,
    FixProposal,
    ObjRef,
    resolve_status,
    validate_proposal,
)
from evolv.graph.questions import answered, to_calls

EVIDENCE = [
    {
        "id": "E1",
        "source": "A0:triage",
        "tier": "A0",
        "tool_call_id": "triage",
        "excerpt": "deploy/hog crash_oom OOMKilled",
        "sha": "a",
        "subjects": [{"kind": "Deployment", "name": "hog", "namespace": "default"}],
    },
]
ACTION = FixProposal(
    kind="operator_action",
    operator_action="fix_upstream_source",
    cls="network_policy",
    target=ObjRef(kind="Deployment", name="hog", namespace="default"),
    operator_steps=["add an allow rule"],
    derivation="default-deny selects every pod in the namespace",
    evidence_ids=["E1"],
)
TARGET = {"kind": "Deployment", "name": "hog", "namespace": "default"}


JOB_EVIDENCE = [
    {
        "id": "J1",
        "excerpt": '{"kind":"Job","metadata":{"name":"batch","namespace":"default"},"status":{"conditions":[{"type":"Failed","status":"True","reason":"BackoffLimitExceeded"}]}}',
        "subjects": [{"kind": "Job", "name": "batch", "namespace": "default"}],
    },
    {
        "id": "P1",
        "excerpt": '{"kind":"Pod","metadata":{"name":"batch-pod","namespace":"default","ownerReferences":[{"kind":"Job","name":"batch"}]},"status":{"containerStatuses":[{"state":{"terminated":{"reason":"Error","exitCode":1}}}]}}',
        "subjects": [{"kind": "Job", "name": "batch", "namespace": "default"}],
    },
]
JOB_ACTION = FixProposal(
    kind="operator_action",
    operator_action="escalate_owner",
    cls="job_failure",
    target=ObjRef(kind="Job", name="batch", namespace="default"),
    operator_steps=["Contact the Job owner"],
    derivation="The Job condition and owned Pod show failure",
    evidence_ids=["J1", "P1"],
)


def _rca(**kw) -> dict:
    return {
        "status": "conclusive",
        "root_cause": {"cls": "network_policy", "resource": "deploy/hog"},
        "evidence_ids": ["E1"],
        **kw,
    }


@pytest.mark.parametrize(
    "rca, budget, fix, want_status, want_reasons",
    [
        (_rca(), {}, ACTION, "conclusive", []),
        (_rca(), {}, None, "likely", ["no_validated_fix"]),
        (_rca(), {"exhausted": True}, ACTION, "inconclusive", ["budget_exhausted"]),
        (
            _rca(answerable_questions=1),
            {"can_loop": True},
            ACTION,
            "likely",
            ["open_questions_answerable"],
        ),
        (
            _rca(answerable_questions=1),
            {"can_loop": False},
            ACTION,
            "inconclusive",
            ["open_questions_unanswered"],
        ),
        # every applicable cap is recorded, not just the first
        (
            _rca(answerable_questions=1),
            {"can_loop": False},
            None,
            "inconclusive",
            ["open_questions_unanswered", "no_validated_fix"],
        ),
        (
            _rca(answerable_questions=1, status="inconclusive"),
            {"exhausted": True},
            None,
            "inconclusive",
            ["budget_exhausted", "open_questions_unanswered", "no_validated_fix"],
        ),
        (_rca(status="nonsense"), {}, ACTION, "inconclusive", ["status_unknown"]),
    ],
)
def test_resolve_status_is_ordered_and_records_every_cap(
    rca, budget, fix, want_status, want_reasons
):
    status, reasons = resolve_status(rca, EVIDENCE, budget, fix)
    assert status == want_status
    assert reasons == want_reasons


def test_a_patch_without_a_live_target_cannot_conclude():
    bad = FixProposal(
        kind="patch",
        patch_type="json_patch",
        patch=[{"op": "replace"}],
        derivation="d",
        evidence_ids=["E1"],
        verify=["kubectl get"],
    )
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, bad)
    assert status == "likely" and "proposal_invalid" in reasons


def test_an_unenumerated_operator_action_is_rejected():
    vague = FixProposal(
        kind="operator_action",
        operator_action="investigate further",
        cls="network_policy",
        target=ObjRef(kind="Deployment", name="hog"),
        operator_steps=["investigate further"],
        derivation="?",
        evidence_ids=["E1"],
    )
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, vague)
    assert status == "likely" and "proposal_invalid" in reasons


def test_an_action_must_fit_the_failure_class():
    wrong = ACTION.model_copy(update={"operator_action": "remove_finalizer"})
    status, _ = resolve_status(_rca(), EVIDENCE, {}, wrong)
    assert status == "likely", "remove_finalizer cannot fix a network_policy"


def test_an_action_needs_evidence_and_a_target():
    bare = ACTION.model_copy(update={"evidence_ids": [], "target": None})
    status, reasons = resolve_status(_rca(), EVIDENCE, {}, bare)
    assert status == "likely" and "proposal_invalid" in reasons


def test_escalate_owner_is_only_mapped_to_job_failure():
    assert PER_CLASS_ACTIONS["job_failure"] == ("escalate_owner",)
    assert all(
        "escalate_owner" not in actions
        for cls, actions in PER_CLASS_ACTIONS.items()
        if cls != "job_failure"
    )


@pytest.mark.parametrize("cls", ["", "crash_oom", "app_rbac"])
def test_escalate_owner_is_rejected_without_job_failure_class(cls):
    proposal = JOB_ACTION.model_copy(update={"cls": cls})
    errors = validate_proposal(proposal, {"J1", "P1"}, JOB_EVIDENCE)
    assert errors, (cls, errors)


@pytest.mark.parametrize(
    "evidence",
    [
        JOB_EVIDENCE[:1],
        [
            {**item, "excerpt": item["excerpt"].replace('"Failed"', '"Complete"')}
            for item in JOB_EVIDENCE
        ],
        [{**item, "subjects": []} for item in JOB_EVIDENCE],
        [
            {**item, "excerpt": item["excerpt"].replace('"status":"True"', '"status":"False"')}
            for item in JOB_EVIDENCE
        ],
        [
            {
                **item,
                "excerpt": item["excerpt"].replace('"namespace":"default"', '"namespace":"other"'),
            }
            for item in JOB_EVIDENCE
        ],
    ],
)
def test_escalate_owner_requires_both_job_status_and_owned_pod_evidence(evidence):
    assert validate_proposal(JOB_ACTION, {"J1", "P1"}, evidence)


def test_validated_job_escalation_alone_never_concludes():
    rca = _rca(root_cause={"cls": "job_failure", "resource": "job/batch"})
    rca["evidence_ids"] = ["J1", "P1"]
    status, reasons = resolve_status(rca, JOB_EVIDENCE, {}, JOB_ACTION)
    assert status == "likely"
    assert "escalation_not_remediation" in reasons


def test_job_failure_without_a_validated_fix_stays_likely():
    rca = _rca(root_cause={"cls": "job_failure", "resource": "job/batch"})
    rca["evidence_ids"] = ["J1", "P1"]
    status, reasons = resolve_status(rca, JOB_EVIDENCE, {}, None)
    assert status == "likely" and "no_validated_fix" in reasons


# ---- structural question coverage -----------------------------------------


def test_triage_answers_a_status_question_about_the_same_target():
    q = {"kind": "read_object", "target": "deploy/hog"}
    assert answered(q, EVIDENCE), "A0 triage covers read_object and names deploy/hog"


def test_triage_does_not_answer_a_metrics_question():
    q = {"kind": "metrics", "target": "deploy/hog"}
    assert not answered(q, EVIDENCE), "triage never reports usage"


def test_a_question_about_another_object_is_not_answered():
    q = {"kind": "read_object", "target": "deploy/checkout"}
    assert not answered(q, EVIDENCE)


def test_an_unknown_source_covers_nothing():
    unknown = [{**EVIDENCE[0], "source": "T9:mystery"}]
    assert not answered({"kind": "read_object", "target": "deploy/hog"}, unknown)


def test_a_question_is_dropped_when_its_kind_has_no_tool():
    calls, dropped = to_calls([{"kind": "gossip", "target": "deploy/hog"}], [])
    assert calls == [] and len(dropped) == 1


def test_answered_questions_are_not_sent_back_to_a_tool():
    calls, _ = to_calls([{"kind": "read_object", "target": "deploy/hog"}], EVIDENCE)
    assert calls == []


# ---- legacy confidence -----------------------------------------------------


@pytest.mark.parametrize("value, level", [(0.2, "low"), (0.6, "medium"), (0.9, "medium")])
def test_a_legacy_float_confidence_caps_at_medium(value, level):
    from evolv.graph.state import RCA

    with pytest.warns(DeprecationWarning):
        rca = RCA(
            summary="s",
            root_cause={"cls": "network_policy", "resource": "deploy/hog", "detail": "d"},
            confidence=value,
            evidence_ids=["E1"],
            suggested_fix={"description": "x"},
        )
    assert rca.confidence == level
    assert rca.legacy_confidence is True


def test_a_level_is_accepted_unchanged():
    from evolv.graph.state import RCA

    rca = RCA(
        summary="s",
        root_cause={"cls": "network_policy", "resource": "deploy/hog", "detail": "d"},
        confidence="high",
        evidence_ids=["E1"],
        suggested_fix={"description": "x"},
    )
    assert rca.confidence == "high"


def test_a_nonsense_confidence_is_rejected():
    from pydantic import ValidationError

    from evolv.graph.state import RCA

    with pytest.raises(ValidationError):
        RCA(
            summary="s",
            root_cause={"cls": "network_policy", "resource": "deploy/hog", "detail": "d"},
            confidence="very sure",
            evidence_ids=[],
            suggested_fix={"description": "x"},
        )


# ---- monotonicity, per-action evidence, loop routes ------------------------

STATUSES = ["conclusive", "likely", "inconclusive"]
RANK = {"conclusive": 0, "likely": 1, "inconclusive": 2}


@hyp_settings(max_examples=200, deadline=None)
@given(
    status=st.sampled_from([*STATUSES, "nonsense"]),
    exhausted=st.booleans(),
    can_loop=st.booleans(),
    answerable=st.integers(min_value=0, max_value=3),
    has_fix=st.booleans(),
    fix_valid=st.booleans(),
    unscoped=st.booleans(),
)
def test_resolve_status_is_monotonic(
    status, exhausted, can_loop, answerable, has_fix, fix_valid, unscoped
):
    """No input combination may lift a status above what any single cap allows."""
    evidence = [
        {
            "id": "E1",
            "source": "triage_snapshot",
            "tool_call_id": "t",
            "excerpt": "x",
            "subjects": [] if unscoped else [{"kind": "Deployment", "name": "hog"}],
        }
    ]
    fix = None
    if has_fix:
        fix = ACTION if fix_valid else ACTION.model_copy(update={"evidence_ids": []})
    rca = {
        "status": status,
        "root_cause": {"cls": "network_policy", "resource": "deploy/hog"},
        "evidence_ids": ["E1"],
        "answerable_questions": answerable,
    }
    out, reasons = resolve_status(
        rca, evidence, {"exhausted": exhausted, "can_loop": can_loop}, fix
    )
    assert out in RANK
    ceilings = ["conclusive"]
    if status == "nonsense":
        ceilings.append("inconclusive")
    if exhausted:
        ceilings.append("inconclusive")
    if answerable:
        ceilings.append("likely" if can_loop else "inconclusive")
    if unscoped:
        ceilings.append("likely")
    if not has_fix or not fix_valid:
        ceilings.append("likely")
    ceiling = max(ceilings, key=lambda s: RANK[s])
    assert RANK[out] >= RANK[ceiling], f"{out} exceeds ceiling {ceiling}; reasons {reasons}"


def test_every_action_names_evidence_it_could_plausibly_rest_on():
    from evolv.graph.fix import OPERATOR_ACTIONS, REQUIRED_SUBJECTS

    assert set(OPERATOR_ACTIONS) == set(REQUIRED_SUBJECTS), "every action declares its subjects"


def test_an_action_without_its_subject_is_rejected():
    pod_evidence = [
        {
            "id": "E1",
            "source": "T0:pods_list",
            "tool_call_id": "t",
            "excerpt": "x",
            "subjects": [{"kind": "Pod", "name": "hog-1"}],
        }
    ]
    quota = ACTION.model_copy(update={"operator_action": "adjust_quota", "cls": "quota"})
    status, reasons = resolve_status(
        {
            "status": "conclusive",
            "root_cause": {"cls": "quota", "resource": "deploy/hog"},
            "evidence_ids": ["E1"],
        },
        pod_evidence,
        {},
        quota,
    )
    assert status == "likely" and "proposal_invalid" in reasons


def test_every_failure_class_has_a_valid_action_or_stays_likely():
    """No class is unreachable, and none gets a free pass."""
    from evolv.graph.fix import OPERATOR_ACTIONS
    from evolv.graph.triage import TAXONOMY

    covered = {cls for classes in OPERATOR_ACTIONS.values() for cls in classes}
    for cls in TAXONOMY:
        if cls == "healthy":
            continue
        if cls not in covered:
            # Explicitly not actionable by an operator step: the run stays likely.
            rca = {
                "status": "conclusive",
                "root_cause": {"cls": cls, "resource": "deploy/hog"},
                "evidence_ids": ["E1"],
            }
            status, _ = resolve_status(rca, EVIDENCE, {}, None)
            assert status == "likely", cls


def test_the_loop_cap_stops_after_two_rounds():
    from evolv.graph.questions import MAX_LOOPS, may_loop

    budget = {"steps_limit": 20}
    for loops in range(MAX_LOOPS):
        assert may_loop({"budget": budget, "steps": 2, "question_loops": loops})
    assert not may_loop({"budget": budget, "steps": 2, "question_loops": MAX_LOOPS})


def test_no_budget_for_the_loop_means_no_return_to_plan():
    from evolv.graph.builder import route_after_validate

    out = {
        "validation_errors": ["x"],
        "next_calls": [{"tool": "pods_list"}],
        "repair_attempts": 0,
        "inconclusive_reason": "steps",
    }
    assert route_after_validate(out) == "report"
    capped = {"validation_errors": ["x"], "next_calls": [], "repair_attempts": 0}
    assert route_after_validate(capped) == "triage_and_plan"
