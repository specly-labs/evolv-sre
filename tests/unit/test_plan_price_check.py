"""A plan shows both prices, and a cap set that cannot pay for one run is refused."""

from __future__ import annotations

import pytest

from evolv.eval.harness import Caps
from evolv.eval.pricing import LEGACY, legacy_cost_usd
from evolv.eval.runner_live import Refused, make_plan


@pytest.fixture(autouse=True)
def clean_tree(monkeypatch):
    monkeypatch.setattr("evolv.eval.runner_live.tree_state", lambda repo=None: ("abc1234", False))


def plan(**kw):
    args = dict(
        context="agent-lab",
        fingerprint="fp",
        scenarios=["02"],
        caps=Caps(run_tokens=40_000, run_usd=0.05, session_tokens=200_000, session_usd=1.0),
        runs=1,
        model="gpt-6-luna",
    )
    args.update(kw)
    return make_plan(**args)


def test_the_plan_names_the_current_rate_and_the_old_one():
    line = next(item for item in plan().lines() if item.startswith("price check"))
    assert "0.1/M in" in line and "0.5/M out" in line
    assert "at the old table" in line
    assert "operator invoice" in line


def test_the_old_table_is_the_one_afc2602_replaced():
    assert LEGACY["gpt-6-luna"][:2] == (2.50, 10.00)
    assert legacy_cost_usd("gpt-6-luna", 1_000_000, 0) == pytest.approx(2.50)
    assert legacy_cost_usd("unknown-model", 1_000_000, 0) is None


def test_an_unpriced_model_says_so_instead_of_printing_a_number():
    line = next(item for item in plan(model="no-such-model").lines() if "price check" in item)
    assert "unpriced" in line


def test_a_run_cap_larger_than_the_session_cap_is_refused():
    with pytest.raises(Refused, match="exceeds session_usd"):
        plan(caps=Caps(run_usd=0.50, session_usd=0.25))


def test_the_tighter_ab_caps_are_accepted():
    """The A/B uses run_usd 0.05/0.10 under session_usd 0.25/0.40."""
    for run_usd, session_usd in ((0.05, 0.25), (0.10, 0.40)):
        assert (
            plan(caps=Caps(run_usd=run_usd, session_usd=session_usd)).caps.session_usd
            == session_usd
        )
