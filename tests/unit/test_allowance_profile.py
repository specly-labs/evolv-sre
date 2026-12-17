"""The allowance profile is an experiment switch; the shipped table is unchanged."""

from __future__ import annotations

import pytest

from evolv.eval.harness import Caps
from evolv.eval.pricing import cost_usd
from evolv.eval.runner_live import Refused, parse_caps
from evolv.graph.limits import BY_KIND, PROFILES, for_kind


def test_the_default_profile_is_per_kind_and_names_the_shipped_table():
    caps = Caps()
    assert caps.allowance_profile == "per-kind"
    assert for_kind("script", caps.allowance_profile) is BY_KIND["script"]
    assert for_kind("intake", caps.allowance_profile) is BY_KIND["intake"]


def test_the_uniform_profile_gives_every_kind_the_same_medium_allowance():
    limit = PROFILES["uniform-12000-medium"]
    assert (limit.reasoning_effort, limit.max_completion_tokens) == ("medium", 12_000)
    for key in ("intake", "plan", "rca", "fix", "script", "correction", "anything"):
        assert for_kind(key, "uniform-12000-medium") == limit


def test_an_unknown_profile_falls_back_to_the_shipped_table_rather_than_guessing():
    assert for_kind("script", "nonsense") is BY_KIND["script"]


def test_caps_parse_the_profile_and_reject_an_unknown_one():
    assert parse_caps("allowance_profile=uniform-12000-medium").allowance_profile == (
        "uniform-12000-medium"
    )
    with pytest.raises(Refused, match="allowance profile"):
        parse_caps("allowance_profile=uniform-99999-high")


def test_the_profile_is_the_only_string_cap_and_numbers_still_parse():
    caps = parse_caps("run_usd=0.05,allowance_profile=per-kind")
    assert caps.run_usd == pytest.approx(0.05)
    with pytest.raises(Refused, match="not a number"):
        parse_caps("run_usd=cheap")


def test_worst_case_per_call_is_the_allowance_times_the_output_rate():
    """12,000 medium tokens at the current output rate, from the one pricing table."""
    worst = cost_usd("gpt-6-luna", 0, 12_000)
    assert worst == pytest.approx(0.006), "12k at $0.50/M"
