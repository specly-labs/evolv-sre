"""The live runner's decisions, kept apart from the CLI so they can be tested.

It decides *what* a session would do — which scenarios, which namespaces, which caps,
what it could cost — and refuses to start when a safety input is missing. Executing a
run is the caller's job, so the fakes can drive every branch.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass, field

from evolv.eval.harness import Caps, pricing_note
from evolv.eval.live import LAB, Naming, tree_state
from evolv.eval.preflight import unrunnable


class Refused(RuntimeError):
    """A session may not start: a safety input is missing or unsafe."""


@dataclass
class Plan:
    context: str
    fingerprint: str
    scenarios: list[str]
    namespaces: list[str]
    caps: Caps
    runs: int
    worst_case_usd: float
    model: str
    seed: int
    dirty: bool = False
    pricing: str = "fallback"
    features: dict[str, bool] = field(default_factory=dict)
    local: bool = False
    caps_defaulted: bool = False

    def price_check(self) -> str:
        """The worst case under both tables, so a wrong rate is visible before the run."""
        from evolv.eval.pricing import legacy_cost_usd, rate_for

        rate = rate_for(self.model)
        if rate is None:
            return "unpriced: every call will be refused before it is made"
        now = rate.describe()
        old = legacy_cost_usd(self.model, self.caps.session_tokens, 0)
        if old is None:
            return now
        return f"{now}; {self.caps.session_tokens:,} session tokens = ${old:.2f} at the old table"

    def env_line(self) -> str:
        """What the run may see of the environment, by name only."""
        from evolv.eval.env import describe

        return f"{'env':<12} {describe().removeprefix('env: ')}"

    def lines(self) -> list[str]:
        return [
            f"context      {self.context}",
            f"fingerprint  {self.fingerprint}",
            f"model        {self.model}",
            f"pricing      {self.pricing}",
            f"seed         {self.seed}",
            f"scenarios    {', '.join(self.scenarios)} ({self.runs} run(s) each)",
            f"namespaces   {', '.join(self.namespaces)}",
            f"caps         run_tokens={self.caps.run_tokens} run_usd={self.caps.run_usd:.2f} "
            f"session_tokens={self.caps.session_tokens} session_usd={self.caps.session_usd:.2f}"
            + (" (token caps only: the endpoint is local and free)" if self.local else ""),
            f"worst case   ${self.worst_case_usd:.2f}",
            f"price check  {self.price_check()}",
            f"dirty        {'yes' if self.dirty else 'no'}",
            self.env_line(),
            "addons       "
            + (
                ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in sorted(self.features.items()))
                if self.features
                else "not checked"
            ),
        ]


def worst_case(caps: Caps, runs: int) -> float:
    """The most a session can spend, from the same bound the pre-call check enforces.

    Each run is refused before a call its own cap could not pay for, so a run cannot
    exceed `run_usd`; the session cannot exceed the smaller of the sum and its own cap.
    """
    per_run = min(caps.run_usd * runs, caps.session_usd)
    return round(per_run, 4)


def make_plan(
    *,
    context: str,
    fingerprint: str,
    scenarios: list[str],
    caps: Caps | None,
    runs: int,
    seed: int | None = None,
    model: str,
    exists: Callable[[str], bool] | None = None,
    features: dict[str, bool] | None = None,
    local: bool = False,
    allow_dirty: bool = False,
) -> Plan:
    """Everything a session would do, with the refusals that stop a bad one.

    The seed defaults to a fresh random one and is printed in the plan: a fixed default
    would reuse names every session, so a leftover from an interrupted run would collide
    with the next, and the agent would see the same names every time.
    """
    from evolv.chaos import expected

    sealed = {str(e["id"]) for e in expected() if e.get("sealed")}
    blocked = sorted(set(map(str, scenarios)) & sealed)
    if blocked:
        raise Refused(f"sealed scenarios cannot be run: {', '.join(blocked)}")
    _, dirty = tree_state()
    if dirty and not allow_dirty:
        raise Refused(
            "the working tree has uncommitted changes: a live result must be reproducible "
            "from the commit it reports"
        )
    if context != LAB:
        raise Refused(f"live validation runs only against {LAB!r}, got {context!r}")
    if caps is None:
        if not local:
            raise Refused("a session cap is required: pass --caps with run and session limits")
        # A local endpoint is free, so money is not the risk; time is. Bound the tokens
        # and say so, rather than refusing a run that cannot cost anything.
        caps = Caps(run_usd=0.0, session_usd=0.0)
        defaults = True
    else:
        defaults = False
    if caps.session_tokens <= 0:
        raise Refused("the session token cap must be positive")
    if caps.run_tokens <= 0:
        raise Refused("the per-run token cap must be positive")
    if not local and (caps.session_usd <= 0 or caps.run_usd <= 0):
        raise Refused("a paid model needs a positive money cap")
    if not local and caps.run_usd > caps.session_usd:
        raise Refused(
            f"run_usd {caps.run_usd:.2f} exceeds session_usd {caps.session_usd:.2f}: "
            "one run could not be paid for by the session it belongs to"
        )
    if runs < 1:
        raise Refused("at least one run is required")
    if features is not None:
        missing = unrunnable(scenarios, features)
        if missing:
            detail = ", ".join(f"{s} ({why})" for s, why in sorted(missing.items()))
            raise Refused(f"these scenarios cannot manifest on this cluster: {detail}")
    if seed is None:
        seed = secrets.randbelow(2**31)
    naming = Naming(seed=seed, attempt=1)
    namespaces = [naming.namespace(s) for s in scenarios]
    if exists is not None:
        taken = [ns for ns in namespaces if exists(ns)]
        if taken:
            raise Refused(
                f"namespace(s) already exist: {', '.join(taken)}; run `esre live cleanup` or "
                "pick another --seed"
            )
    return Plan(
        context=context,
        fingerprint=fingerprint,
        scenarios=scenarios,
        namespaces=namespaces,
        caps=caps,
        runs=runs,
        worst_case_usd=worst_case(caps, runs * len(scenarios)),
        model=model,
        seed=seed,
        pricing=pricing_note(model, local),
        features=features or {},
        local=local,
        dirty=dirty,
        caps_defaulted=defaults,
    )


def confirm(plan: Plan, typed: str | None, yes: bool) -> None:
    """The context name, typed, unless --yes was given."""
    if yes:
        return
    if (typed or "").strip() != plan.context:
        raise Refused(f"type the context name {plan.context!r} to proceed, or pass --yes")


def parse_caps(text: str) -> Caps:
    """`run_tokens=40000,run_usd=0.05,session_usd=1.00` into Caps."""
    caps = Caps()
    for part in (text or "").split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        name = name.strip()
        if not hasattr(caps, name):
            raise Refused(f"unknown cap {name!r}; known: {sorted(vars(caps))}")
        current = getattr(caps, name)
        if isinstance(current, str):
            from evolv.graph.limits import PROFILES

            if value not in PROFILES and value != "per-kind":
                raise Refused(f"allowance profile {value!r}; known: per-kind, {sorted(PROFILES)}")
            setattr(caps, name, value)
            continue
        try:
            setattr(caps, name, type(current)(value))
        except ValueError as exc:
            raise Refused(f"cap {name} is not a number: {value!r}") from exc
    return caps


def price_estimate(model: str, caps: Caps) -> float:
    """A rough upper bound: the session's token cap at the model's rates."""
    from evolv.eval.pricing import cost_usd

    return round(cost_usd(model, caps.session_tokens, 0) or 0.0, 4)
