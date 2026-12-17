"""The live runner refuses to start without a cap, and never against another cluster."""

from typing import ClassVar

import pytest

from evolv.eval.harness import Caps
from evolv.eval.runner_live import (
    Refused,
    confirm,
    make_plan,
    parse_caps,
    price_estimate,
    worst_case,
)

CAPS = Caps(run_tokens=40_000, run_usd=0.05, session_tokens=200_000, session_usd=1.0)


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch):
    """A live run refuses a dirty tree; these tests are about everything else."""
    import evolv.eval.runner_live as runner_live

    monkeypatch.setattr(runner_live, "tree_state", lambda repo=None: ("deadbeef", False))


def _plan(**kw):
    args = dict(
        context="agent-lab",
        fingerprint="abc123",
        scenarios=["02"],
        caps=CAPS,
        runs=1,
        seed=7,
        model="gpt-6-luna",
        allow_dirty=True,  # the test tree is dirty; the refusal has its own test
    )
    args.update(kw)
    return make_plan(**args)


def test_a_plan_lists_what_it_would_do():
    text = "\n".join(_plan().lines())
    for needle in (
        "context      agent-lab",
        "fingerprint  abc123",
        "scenarios    02",
        "namespaces   agent-chaos-02-",
        "worst case",
    ):
        assert needle in text, needle


def test_a_sealed_scenario_is_refused_in_live_plans():
    with pytest.raises(Refused, match="sealed scenarios cannot be run: 33"):
        _plan(scenarios=["33"])


def test_no_session_cap_is_refused():
    with pytest.raises(Refused, match="session cap is required"):
        _plan(caps=None)


def test_a_zero_or_negative_cap_is_refused():
    with pytest.raises(Refused, match="session token cap must be positive"):
        _plan(caps=Caps(run_tokens=1, run_usd=0.01, session_tokens=0, session_usd=1.0))
    with pytest.raises(Refused, match="per-run token cap must be positive"):
        _plan(caps=Caps(run_tokens=0, run_usd=0.01, session_tokens=1, session_usd=1.0))
    with pytest.raises(Refused, match="paid model needs a positive money cap"):
        _plan(caps=Caps(run_tokens=1, run_usd=0.0, session_tokens=1, session_usd=1.0))


def test_another_cluster_is_refused():
    with pytest.raises(Refused, match="only against"):
        _plan(context="prod")


def test_caps_parse_from_the_command_line():
    caps = parse_caps("run_tokens=40000,run_usd=0.05,session_usd=1")
    assert caps.run_tokens == 40_000 and caps.run_usd == pytest.approx(0.05)
    assert caps.session_usd == pytest.approx(1.0)


def test_an_unknown_or_malformed_cap_is_refused():
    with pytest.raises(Refused, match="unknown cap"):
        parse_caps("run_tokenz=1")
    with pytest.raises(Refused, match="not a number"):
        parse_caps("run_usd=lots")


def test_the_worst_case_is_bounded_by_the_session_cap():
    assert worst_case(CAPS, 1) == pytest.approx(0.05)
    assert worst_case(CAPS, 100) == pytest.approx(1.0)


def test_the_confirmation_must_be_the_context_name():
    plan = _plan()
    confirm(plan, "agent-lab", yes=False)
    confirm(plan, None, yes=True)
    with pytest.raises(Refused, match="type the context name"):
        confirm(plan, "agent", yes=False)


def test_the_price_estimate_uses_the_models_rates():
    assert price_estimate("gpt-6-luna", CAPS) > 0


def test_plan_mode_executes_nothing(monkeypatch):
    """`esre live --plan` prints the plan and stops before any cluster call."""
    from typer.testing import CliRunner

    import evolv.cli as cli
    import evolv.runtime as runtime_mod

    calls: list[str] = []

    class _RT:
        model = "gpt-6-luna"

        def __init__(self, context: str) -> None:
            calls.append(f"runtime:{context}")

        async def fingerprint(self, context: str) -> str:
            return "abc123"

    monkeypatch.setattr(runtime_mod, "Runtime", _RT)
    monkeypatch.setattr(cli, "app", cli.app)
    result = CliRunner().invoke(
        cli.app, ["live", "--plan", "--scenario", "02", "--caps", "run_usd=0.05,session_usd=1"]
    )
    assert result.exit_code == 0, result.output
    assert "plan only: nothing executed" in result.output
    assert "fingerprint  abc123" in result.output
    assert calls == ["runtime:agent-lab"], "only the fingerprint was read"


def test_the_default_seed_is_random_and_printed():
    a = _plan(seed=None)
    b = _plan(seed=None)
    assert a.seed != b.seed, "a fixed default would reuse names every session"
    assert f"seed         {a.seed}" in "\n".join(a.lines())
    assert a.namespaces != b.namespaces


def test_a_given_seed_reproduces_the_names():
    assert _plan(seed=42).namespaces == _plan(seed=42).namespaces


def test_an_existing_namespace_refuses_the_session():
    with pytest.raises(Refused, match="already exist"):
        _plan(seed=42, exists=lambda ns: True)
    assert _plan(seed=42, exists=lambda ns: False).namespaces


def test_the_plan_says_where_the_price_came_from_and_when():
    known = _plan(model="gpt-6-luna").pricing
    assert known.startswith("known (") and "as of " in known
    assert "$0.1/M in" in known and "$0.5/M out" in known
    unknown = _plan(model="some-alias")
    assert unknown.pricing.startswith("unknown"), unknown.pricing
    assert "no money cap can be enforced" in unknown.pricing


def test_a_run_prints_the_checklist_and_the_report(monkeypatch, tmp_path):
    """The command drives the session through its seams and prints what it saw."""
    from typer.testing import CliRunner

    import evolv.cli as cli
    import evolv.eval.llm_probe as probe_mod
    import evolv.eval.session as session_mod
    import evolv.eval.wire as wire_mod
    import evolv.runtime as runtime_mod
    from evolv.eval.harness import RunRecord
    from evolv.eval.smoke import Check

    # The endpoint is checked before anything is staged; this test is about the session.
    monkeypatch.setattr(
        probe_mod,
        "probe",
        lambda url, **kw: probe_mod.Probe(
            probe_mod.Endpoint("api.example.test", 443, "https", "unset"), True, "ok", 401
        ),
    )
    monkeypatch.setattr(cli, "probe_llm", probe_mod.probe, raising=False)

    class _RT:
        model = "gpt-6-luna"

        def __init__(self, context: str) -> None:
            pass

        async def fingerprint(self, context: str) -> str:
            return "abc123"

    class _Result:
        ok = True
        aborted = None
        checks: ClassVar[list] = [
            Check("a RunRecord was written", "ok"),
            Check("cleanup verified", "ok"),
        ]
        records: ClassVar[list] = [RunRecord("02", 1, "m", 1, 0.0, 3, "conclusive", "crash_oom")]

    def fake_session(**kw):
        assert kw["attempts"] == 1
        kw["on_plan"]("02 attempt 1: conclusive (crash_oom)")
        return _Result()

    monkeypatch.setattr(runtime_mod, "Runtime", _RT)
    monkeypatch.setattr(session_mod, "run_session", fake_session)
    from evolv.eval.harness import Caps, Meter

    # The client charges each request, so the fake deps carries a meter.
    fake = type("D", (), {"meter": Meter(caps=Caps(), model="gpt-6-luna")})()
    monkeypatch.setattr(wire_mod, "deps_for", lambda **kw: fake)
    monkeypatch.setattr(cli, "verify_cluster", lambda c: c, raising=False)
    import evolv.eval.live as live_mod

    monkeypatch.setattr(live_mod, "verify_cluster", lambda c: c)
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path))
    result = CliRunner().invoke(
        cli.app,
        [
            "live",
            "--scenario",
            "02",
            "--yes",
            "--seed",
            "5",
            "--caps",
            "run_usd=0.05,session_usd=1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "02 attempt 1: conclusive" in result.output
    assert "[ok  ] cleanup verified" in result.output
    assert "failure categories" in result.output


def test_the_cli_asks_for_the_context_name_and_refuses_a_wrong_one(monkeypatch, tmp_path):
    """Without --yes the command must ask, and a wrong answer must stop it.

    The `--confirm` option once shadowed the `confirm` function, so this path crashed
    with AttributeError instead of asking. A test with --yes could never have caught it.
    """
    from typer.testing import CliRunner

    import evolv.cli as cli
    import evolv.eval.session as session_mod
    import evolv.eval.wire as wire_mod
    import evolv.runtime as runtime_mod

    class _RT:
        model = "gpt-6-luna"

        def __init__(self, context: str) -> None:
            pass

        async def fingerprint(self, context: str) -> str:
            return "abc123"

    ran: list[str] = []
    monkeypatch.setattr(runtime_mod, "Runtime", _RT)
    from evolv.eval.harness import Caps, Meter

    # The client charges each request, so the fake deps carries a meter.
    fake = type("D", (), {"meter": Meter(caps=Caps(), model="gpt-6-luna")})()
    monkeypatch.setattr(wire_mod, "deps_for", lambda **kw: fake)
    monkeypatch.setattr(session_mod, "run_session", lambda **kw: ran.append("ran") or None)
    import evolv.eval.live as live_mod

    monkeypatch.setattr(live_mod, "verify_cluster", lambda c: c)
    monkeypatch.setenv("EVOLV_HOME", str(tmp_path))
    runner = CliRunner()

    wrong = runner.invoke(
        cli.app,
        ["live", "--scenario", "02", "--confirm", "nope", "--caps", "run_usd=0.05,session_usd=1"],
    )
    assert wrong.exit_code == 3, wrong.output
    assert "type the context name" in wrong.output
    assert not ran

    missing = runner.invoke(
        cli.app, ["live", "--scenario", "02", "--caps", "run_usd=0.05,session_usd=1"]
    )
    assert missing.exit_code == 3
    assert "type the context name" in missing.output


def test_the_cli_never_shows_traceback_locals():
    """Locals could hold the credential or cluster text; rich must not print them."""
    import evolv.cli as cli

    assert cli.app.pretty_exceptions_show_locals is False


def test_a_plan_reports_the_addons_and_refuses_a_scenario_that_needs_an_absent_one():
    features = {
        "cni_enforces_networkpolicy": True,
        "metrics_server": False,
        "ingress_controller": True,
    }
    plan = _plan(scenarios=["11"], features=features)
    assert "ingress_controller=yes" in "\n".join(plan.lines())
    with pytest.raises(Refused, match="cannot manifest"):
        _plan(scenarios=["12"], features=features)


def test_a_local_endpoint_needs_no_money_cap_only_a_token_bound():
    """A model served on this machine costs nothing, so demanding a money cap is wrong."""
    plan = make_plan(
        context="agent-lab",
        fingerprint="abc",
        scenarios=["02"],
        caps=None,
        runs=1,
        seed=1,
        model="llama3.1:8b",
        local=True,
    )
    assert plan.caps_defaulted is True
    assert plan.caps.session_tokens > 0 and plan.caps.session_usd == 0.0
    assert plan.worst_case_usd == 0.0
    text = "\n".join(plan.lines())
    assert "local (free)" in text and "token caps only" in text


def test_a_paid_endpoint_still_needs_a_cap():
    with pytest.raises(Refused, match="session cap is required"):
        make_plan(
            context="agent-lab",
            fingerprint="abc",
            scenarios=["02"],
            caps=None,
            runs=1,
            seed=1,
            model="gpt-6-luna",
            local=False,
        )


def test_a_local_run_still_refuses_an_unbounded_token_cap():
    with pytest.raises(Refused, match="token cap must be positive"):
        make_plan(
            context="agent-lab",
            fingerprint="abc",
            scenarios=["02"],
            caps=Caps(run_tokens=0, run_usd=0.0, session_tokens=0, session_usd=0.0),
            runs=1,
            seed=1,
            model="llama3.1:8b",
            local=True,
        )


def test_a_dirty_tree_refuses_a_live_run(monkeypatch):
    """A result that cannot be reproduced from the commit it reports is not evidence."""
    import evolv.eval.runner_live as runner_live

    monkeypatch.setattr(runner_live, "tree_state", lambda repo=None: ("deadbeef", True))
    with pytest.raises(Refused, match="working tree"):
        make_plan(
            context="agent-lab",
            fingerprint="f",
            scenarios=["02"],
            caps=CAPS,
            runs=1,
            seed=1,
            model="gpt-6-luna",
        )


def test_the_plan_says_whether_the_tree_is_dirty():
    assert "dirty        no" in "\n".join(_plan().lines())
