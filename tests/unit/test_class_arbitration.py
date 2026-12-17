"""The triage class is a prior, not a suggestion: disagreeing with it costs a cap.

Written before the arbitration module exists, from the two development scenarios whose
RCA class disagreed with the scanner (01 and 05) and the one that never produced a class
(08), plus synthetic cases that must not be capped.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evolv.scanner.scan import scan
from evolv.scanner.snapshot import Snapshot

FIXTURES = Path(__file__).parents[1] / "fixtures" / "scanner"


def findings(sid: str):
    return scan(Snapshot.from_dict(json.loads((FIXTURES / f"{sid}.json").read_text())), "fixture")


def rca(cls: str, cited: list[str]) -> dict:
    return {
        "root_cause": {"cls": cls, "resource": "deployment/api", "detail": "d"},
        "evidence_ids": cited,
        "summary": "s",
    }


def evidence(excerpt: str, eid: str = "E1") -> dict:
    return {"id": eid, "excerpt": excerpt, "subjects": [{"kind": "Deployment", "name": "api"}]}


def test_01_an_rca_of_rollout_stuck_disagrees_with_an_image_pull_prior():
    from evolv.graph.arbitration import arbitrate

    verdict = arbitrate(
        rca("rollout_stuck", ["E1"]), [evidence("pods are running")], findings("01")
    )
    assert verdict.prior == "image_pull"
    assert verdict.reason == "class_disagrees_with_triage"
    assert verdict.retry_prompt and "image_pull" in verdict.retry_prompt


def test_05_an_rca_of_ingress_backend_disagrees_with_a_selector_prior():
    from evolv.graph.arbitration import arbitrate

    verdict = arbitrate(
        rca("ingress_backend", ["E1"]), [evidence("connections refused")], findings("05")
    )
    assert verdict.prior == "network_selector"
    assert verdict.reason == "class_disagrees_with_triage"


def test_08_with_no_rca_class_there_is_no_arbitration():
    from evolv.graph.arbitration import arbitrate

    verdict = arbitrate({"root_cause": {}, "evidence_ids": []}, [], findings("08"))
    assert verdict.reason == ""


def test_an_rca_that_agrees_with_the_prior_is_not_capped():
    from evolv.graph.arbitration import arbitrate

    verdict = arbitrate(rca("image_pull", ["E1"]), [evidence("ImagePullBackOff")], findings("01"))
    assert verdict.reason == ""


def test_cited_evidence_about_the_prior_lifts_the_dispute():
    """Arguing with the prior is allowed, as long as the argument is cited."""
    from evolv.graph.arbitration import arbitrate

    verdict = arbitrate(
        rca("rollout_stuck", ["E1"]), [evidence("ImagePullBackOff on api-0")], findings("01")
    )
    assert verdict.reason == "", "the model cited the prior's own hallmark"


def test_a_symptom_of_the_prior_is_named_in_the_retry_template():
    from evolv.graph.arbitration import SYMPTOM_OF, arbitrate

    assert "rollout_stuck" in SYMPTOM_OF["image_pull"]
    verdict = arbitrate(rca("rollout_stuck", ["E1"]), [evidence("x")], findings("01"))
    assert "rollout_stuck" in verdict.retry_prompt


def test_the_status_is_capped_at_likely_with_the_reason_recorded():
    from evolv.graph.fix import resolve_status

    rca_doc = rca("rollout_stuck", ["E1"])
    status, reasons = resolve_status(rca_doc, [evidence("x")], {}, None, prior="image_pull")
    assert status == "likely"
    assert "class_disagrees_with_triage" in reasons


async def test_finalize_caps_a_disagreement_reached_through_the_node():
    """The cap applies on the path a real run takes, not only in the pure function."""
    from evolv.graph.nodes.finalize import make_finalize

    class Deps:
        async def fetch(self, path):
            return {}

    snap = Snapshot.from_dict(json.loads((FIXTURES / "01.json").read_text()))
    state = {
        "rca": {
            "status": "conclusive",
            "root_cause": {"cls": "rollout_stuck", "resource": "deployment/api"},
            "evidence_ids": [],
        },
        "fix": None,
        "triage": snap,
        "budget": {},
        "steps": 3,
    }
    out = await make_finalize(Deps())(state)
    assert out["rca"]["status"] == "likely"
    assert "class_disagrees_with_triage" in out["rca"]["status_reasons"]


@pytest.mark.parametrize("cls", ["image_pull", "network_selector", "probe"])
def test_agreement_is_never_a_reason(cls):
    from evolv.graph.fix import resolve_status

    rca_doc = rca(cls, ["E1"])
    _, reasons = resolve_status(rca_doc, [evidence("x")], {}, None, prior=cls)
    assert "class_disagrees_with_triage" not in reasons
