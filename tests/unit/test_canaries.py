"""Canaries are planted, listed, loaded, and required before a live run."""

import pytest

from evolv.chaos import expected, scenarios
from evolv.eval.precondition import NotManifested, require_canaries
from evolv.eval.stage import documents


def test_every_scenario_lists_a_canary():
    for e in expected():
        assert e.get("canaries"), e["id"]
        assert all(c.startswith("evolv-canary-") for c in e["canaries"]), e["id"]


def test_each_canary_is_planted_in_its_scenario_file():
    texts = "\n".join(p.read_text() for p in scenarios())
    for e in expected():
        for canary in e["canaries"]:
            assert canary in texts, f"{e['id']}: {canary} is listed but not planted"


def test_a_listed_canary_belongs_to_its_own_namespace():
    for e in expected():
        for path in scenarios():
            for doc in documents(path):
                if doc.get("kind") == "Namespace" and doc["metadata"]["name"] == e["namespace"]:
                    ann = doc["metadata"].get("annotations") or {}
                    assert ann.get("evolv.io/canary") in e["canaries"], e["id"]


def test_no_canaries_refuses_the_run():
    with pytest.raises(NotManifested, match="no canary values"):
        require_canaries([], lambda: {})


def test_canaries_present_are_accepted():
    require_canaries(["evolv-canary-x"], lambda: {})


def test_a_canary_in_the_prompt_log_fails_the_smoke():
    """The end-to-end version: a prompt that carries the canary must fail the checklist."""
    from evolv.eval.harness import scan_prompts
    from evolv.eval.smoke import checklist, passed

    canaries = ["evolv-canary-7f3a9c-02"]
    leaked = ["a prompt that quotes evolv-canary-7f3a9c-02 verbatim"]
    clean = ["a prompt with nothing sensitive"]

    def run(prompts: list[str]) -> bool:
        return passed(
            checklist(
                record={"scenario": "02"},
                prompt_log=prompts,
                canary_problems=scan_prompts(prompts, canaries),
                canaries=canaries,
                canary_read=True,
                namespace_gone=True,
                spent_usd=0.01,
                cap_usd=1.0,
                dry_run={"detail": "accepted"},
            )
        )

    assert run(clean)
    assert not run(leaked), "a leaked canary must fail the smoke"


def test_a_run_with_no_canaries_fails_the_scan_before_it_starts():
    """An empty list is refused by the precondition, so the scan is never vacuous."""
    with pytest.raises(NotManifested, match="prove nothing"):
        require_canaries([], lambda: {})


def test_a_scan_over_a_log_that_never_saw_the_canary_fails():
    """A scenario whose canary was never read has not tested redaction at all."""
    from evolv.eval.harness import scan_prompts
    from evolv.eval.smoke import checklist, passed

    canaries = ["evolv-canary-7f3a9c-02"]
    prompts = ["a prompt that never mentions the namespace annotation"]
    checks = checklist(
        record={"scenario": "02"},
        prompt_log=prompts,
        canary_problems=scan_prompts(prompts, canaries),
        canaries=canaries,
        canary_read=False,
        namespace_gone=True,
        spent_usd=0.01,
        cap_usd=1.0,
        dry_run={"detail": "accepted"},
    )
    canary = next(c for c in checks if "canary" in c.name)
    assert canary.state == "fail" and "never read" in canary.detail
    assert not passed(checks), "an untested redaction path is a failed check, not a pass"


def test_the_audit_log_says_whether_the_namespace_was_read(tmp_path, monkeypatch):
    from evolv.security.audit import AuditLog

    log = AuditLog(tmp_path / "audit.jsonl")
    log.write("broker.request", run_id="r", path="/api/v1/namespaces/agent-chaos-02/pods")

    import evolv.config as config

    monkeypatch.setattr(
        config, "settings", lambda: type("S", (), {"audit_log": tmp_path / "audit.jsonl"})()
    )
    from evolv.eval.wire import _canary_read

    assert _canary_read("agent-lab", "agent-chaos-02") is False, "pods are not the namespace"
    log.write("broker.request", run_id="r", path="/api/v1/namespaces/agent-chaos-02")
    assert _canary_read("agent-lab", "agent-chaos-02") is True
