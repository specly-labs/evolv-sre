"""Preflight names the cause of a broken sandbox path, and a canary that was not read fails."""

from __future__ import annotations

import ssl

import httpx
import pytest

from evolv.eval.preflight import check_broker_path, check_lab, classify_mint_error
from evolv.eval.smoke import checklist, passed


def _checks(**kw):
    args = dict(
        record={"scenario": "01"},
        prompt_log=["x"],
        canary_problems=[],
        canaries=["evolv-canary"],
        canary_read=False,
        namespace_gone=True,
        spent_usd=0.0,
        cap_usd=1.0,
        dry_run=None,
    )
    args.update(kw)
    return checklist(**args)


def test_a_canary_object_that_was_never_read_fails_the_checklist():
    checks = _checks()
    canary = next(c for c in checks if "canary" in c.name)
    assert canary.state == "fail"
    assert "never read" in canary.detail
    assert not passed(checks), "a scenario that cannot test redaction is not a pass"


def test_a_read_canary_with_no_leak_still_passes():
    canary = next(c for c in _checks(canary_read=True) if "canary" in c.name)
    assert canary.state == "ok"


def test_no_canaries_at_all_stays_not_applicable():
    canary = next(c for c in _checks(canaries=None) if "canary" in c.name)
    assert canary.state == "n/a"


@pytest.mark.parametrize(
    "exc, want",
    [
        (ssl.SSLError("certificate verify failed"), "kubeconfig CA is not the API server"),
        (httpx.ConnectError("All connection attempts failed"), "cannot reach the API server"),
        (
            httpx.HTTPStatusError(
                "403 Forbidden", request=httpx.Request("POST", "https://x"), response=None
            ),
            "serviceaccounts/token",
        ),
        (RuntimeError("TokenRequest returned no token"), "no token"),
    ],
    ids=["ca", "unreachable", "forbidden", "empty"],
)
def test_each_mint_failure_is_named_with_its_fix(exc, want):
    assert want in classify_mint_error(exc)


def test_the_broker_path_reports_both_legs(tmp_path):
    async def good_mint():
        return None

    checks = check_broker_path("agent-lab", mint=good_mint, socket_path=tmp_path / "absent.sock")
    by_name = {c.name: c for c in checks}
    assert by_name["token mint"].ok
    assert not by_name["broker socket"].ok, "an absent socket is not a working path"
    assert "broker is not serving" in by_name["broker socket"].detail


def test_a_failing_mint_is_reported_not_raised(tmp_path):
    async def bad_mint():
        raise httpx.ConnectError("All connection attempts failed")

    checks = check_broker_path("agent-lab", mint=bad_mint, socket_path=tmp_path)
    assert not checks[0].ok and "cannot reach" in checks[0].detail


def test_the_lab_line_prints_the_version_and_every_addon():
    checks = check_lab("agent-lab", version=lambda: "v1.37.0")
    assert checks[0].name == "kubernetes" and checks[0].detail == "v1.37.0"
