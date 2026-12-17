"""Live validation harness: run the chaos scenarios and record what happened.

Everything here is testable without a cluster or a model: the pieces take callables
and argv lists, so the fakes can drive them. The rules it enforces are the ones a live
run must never skip:

- hard token and cost caps per run and per session, aborting with a named reason;
- no chaos canary and no key-shaped string in any recorded prompt;
- `kubectl patch --dry-run=server` from an argv list, never a shell, only inside
  `agent-chaos-*` and only against the `agent-lab` fingerprint;
- at least five runs per scenario, with held-out scenarios that are never tuned on;
- per-run model name, tokens, cost, steps, status and failure category;
- chaos namespaces cleaned up afterwards.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evolv.graph.meter import Meter as RuntimeMeter

# USD per million tokens, per model. A model not listed is priced at the highest known
# rate, so an unknown model can only stop a run earlier, never spend more.
# Prices live in evolv.eval.pricing: genai-prices owns the table, and an override with a
# date covers a model whose invoice disagrees with it.


def pricing_note(model: str, local: bool = False) -> str:
    """Where the price came from, in one phrase a plan line can carry."""
    from evolv.eval.pricing import rate_for

    if local:
        return "local (free)"
    rate = rate_for(model)
    if rate is None:
        return "unknown: no rate for this model, so no money cap can be enforced"
    return f"known ({rate.describe()})"


# Which scenarios may be tuned on comes from the ground truth, not from a second list
# that can drift from it: `role` is `development`, `tuning` or `held_out`.
def held_out(role: str = "scanner_heldout") -> tuple[str, ...]:
    """Scenarios held out from something, by role.

    Two kinds, because they hold out different things: `scanner_heldout` is kept from the
    scanner's rules so a detection result means something, and `agent_heldout` is kept
    from the agent's diagnosis so a live pass means something. `tuning` is what may be
    adjusted in response to a result.
    """
    from evolv.chaos import expected

    return tuple(
        str(e["id"])
        for e in expected()
        if e.get("role") == role
        and (role != "scanner_heldout" or e.get("heldout_status") == "clean")
    )


MIN_RUNS = 5

KEY_SHAPES = re.compile(r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")


class LLMUnreachable(RuntimeError):
    """The model endpoint did not answer, or answered with a server error.

    A run that cannot reach the model is an outcome to record, not a traceback to read:
    smoke A ended in two nested httpx tracebacks after the cluster work was already done.
    """

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class OutputTruncated(RuntimeError):
    """The model hit its completion limit, so its answer is incomplete.

    This is not retried automatically: a retry spends the same money to be cut off at the
    same place, and a half-written patch or plan is worse than a recorded failure.
    """

    def __init__(self, key: str, allowance: int) -> None:
        self.key = key
        self.allowance = allowance
        super().__init__(f"{key}: finish_reason was length at max_completion_tokens={allowance}")


class BudgetExceeded(RuntimeError):
    """A hard cap was hit, with the numbers that say by how much.

    A bare code is not enough to review a run: `budget_exceeded:run_usd spent=0.088
    cap=0.05` says what happened, `budget_exceeded:run_usd` does not.
    """

    def __init__(
        self, reason: str, spent: float | int | None = None, cap: float | int | None = None
    ) -> None:
        self.reason = reason
        self.spent = spent
        self.cap = cap
        detail = reason
        if spent is not None and cap is not None:
            shown = f"{spent:.3f}" if isinstance(spent, float) else str(spent)
            limit = f"{cap:.3f}" if isinstance(cap, float) else str(cap)
            detail = f"{reason} spent={shown} cap={limit}"
        super().__init__(detail)


@dataclass
class Caps:
    run_tokens: int = 200_000
    run_usd: float = 1.00
    session_tokens: int = 2_000_000
    session_usd: float = 10.00
    # Every request states how much the model may write back. Without it the completion
    # is unbounded and the money caps cannot be enforced before the call.
    max_output_tokens: int = 4096
    # Which allowance table an A/B run uses. `per-kind` is the shipped default and is
    # unchanged by the flag: choosing the uniform profile is an explicit experiment.
    allowance_profile: str = "per-kind"


def cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int, *, local: bool = False
) -> float | None:
    """What a call cost, or None when the model has no rate at all.

    A model served on this machine costs nothing to call. An unknown hosted model is not
    zero: a zero would let it run unbilled, so the caller refuses the call instead.
    """
    if local:
        return 0.0
    from evolv.eval.pricing import cost_usd as priced

    # None, not zero: an unknown model has no rate, and a zero would let it run unbilled.
    return priced(model, prompt_tokens, completion_tokens)


@dataclass
class Meter(RuntimeMeter):
    """The runtime's meter, with the session's hard caps enforced on every call.

    There is one meter: `graph/meter.py` owns what was spent, and this subclass adds the
    caps a live session must not exceed. Sharing the class is what lets `Runtime.llm_json`
    feed the session's accounting instead of a private copy.
    """

    caps: Caps = field(default_factory=Caps)
    run_tokens: int = 0
    run_usd: float = 0.0
    local: bool = False
    # One entry per call, and the same numbers summed per node.
    calls: list[dict] = field(default_factory=list)
    by_node: dict[str, dict] = field(default_factory=dict)
    # Every HTTP request, including retries: a retry costs input tokens and must not be
    # invisible to the caps or to the record.
    requests: int = 0

    @property
    def retries(self) -> int:
        return max(0, self.requests - self.llm_calls)

    def note_request(self) -> None:
        self.requests += 1

    def start_run(self) -> None:
        self.run_tokens = 0
        self.run_usd = 0.0
        # Per-run, like the money: a record is about one scenario, and the session total
        # lives in `session_llm_calls`.
        self.llm_calls = 0
        self.calls = []
        self.by_node = {}
        self.requests = 0

    def record_call(
        self, node: str, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0
    ) -> None:
        """Keep what one call cost, where it came from, and how much of it was thinking."""
        from evolv.eval.pricing import rate_for

        rate = rate_for(self.model)
        usage = dict(getattr(self, "last_usage", None) or {})
        reasoning_tokens = reasoning_tokens or int(usage.get("reasoning_tokens") or 0)
        usd = cost_usd(self.model, prompt_tokens, completion_tokens, local=self.local) or 0.0
        self.calls.append(
            {
                "node": node,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                # The call's own price, at the rate named beside it: a record's usd is
                # the sum of these, so a reader can recompute it instead of trusting it.
                "usd": round(usd, 9),
                "priced_with": rate.describe() if rate else "unpriced",
                # What the provider reported, not what this code read out of it.
                "usage": usage,
            }
        )
        entry = self.by_node.setdefault(
            node or "-",
            {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
        )
        entry["calls"] += 1
        entry["prompt_tokens"] += prompt_tokens
        entry["completion_tokens"] += completion_tokens
        entry["reasoning_tokens"] += reasoning_tokens

    def check_before_call(
        self, prompt_tokens: int = 0, max_output_tokens: int | None = None
    ) -> None:
        """Refuse a call the caps could not pay for, before it is made.

        The bound is the worst case of this call: the prompt as counted, plus an explicit
        completion allowance. Pricing only the prompt let smoke A spend $0.0878 against a
        $0.05 cap, because nothing bounded what the model could write back.
        """
        out = self.caps.max_output_tokens if max_output_tokens is None else max_output_tokens
        worst_usd = cost_usd(self.model, prompt_tokens, out, local=self.local)
        if worst_usd is None:
            raise BudgetExceeded("unknown_price", self.run_usd, self.caps.run_usd)
        worst_tokens = prompt_tokens + out
        for reason, spent, cap, worst in (
            ("run_usd", self.run_usd, self.caps.run_usd, worst_usd),
            ("session_usd", self.session_usd, self.caps.session_usd, worst_usd),
        ):
            if spent + worst > cap:
                raise BudgetExceeded(reason, spent + worst, cap)
        for reason, spent, cap, worst in (
            ("run_tokens", self.run_tokens, self.caps.run_tokens, worst_tokens),
            ("session_tokens", self.session_tokens, self.caps.session_tokens, worst_tokens),
        ):
            if spent + worst > cap:
                raise BudgetExceeded(reason, spent + worst, cap)

    def overshoot(self) -> str:
        """Which cap the actual spend has passed, if any. Empty means none.

        A post-call check, because a provider can charge for more than the request asked
        for and because a bug in the pre-call bound must not pass silently.
        """
        if self.run_usd > self.caps.run_usd:
            return f"run_usd spent={self.run_usd:.3f} cap={self.caps.run_usd:.3f}"
        if self.session_usd > self.caps.session_usd:
            return f"session_usd spent={self.session_usd:.3f} cap={self.caps.session_usd:.3f}"
        if self.run_tokens > self.caps.run_tokens:
            return f"run_tokens spent={self.run_tokens} cap={self.caps.run_tokens}"
        if self.tokens > self.caps.session_tokens:
            return f"session_tokens spent={self.tokens} cap={self.caps.session_tokens}"
        return ""

    def add(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Charge one call against the run and the session, then check the caps."""
        usd = cost_usd(self.model, prompt_tokens, completion_tokens, local=self.local) or 0.0
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.run_tokens += prompt_tokens + completion_tokens
        self.run_usd += usd
        self._usd += usd
        if self.run_tokens > self.caps.run_tokens:
            raise BudgetExceeded("run_tokens", self.run_tokens, self.caps.run_tokens)
        if self.run_usd > self.caps.run_usd:
            raise BudgetExceeded("run_usd", self.run_usd, self.caps.run_usd)
        if self.tokens > self.caps.session_tokens:
            raise BudgetExceeded("session_tokens", self.tokens, self.caps.session_tokens)
        if self.session_usd > self.caps.session_usd:
            raise BudgetExceeded("session_usd", self.session_usd, self.caps.session_usd)

    @property
    def session_tokens(self) -> int:
        return self.tokens

    @property
    def session_usd(self) -> float:
        return self._usd

    def llm(self, messages: Any, response: Any) -> None:
        """The runtime's accounting, plus the cap check.

        Input and output are passed separately: charging the delta as `add(0, delta)`
        priced every prompt token at the output rate, which is why the archived 8x1
        spend could not be reproduced from its own token counts.
        """
        before_prompt, before_completion = self.prompt_tokens, self.completion_tokens
        super().llm(messages, response)
        prompt = self.prompt_tokens - before_prompt
        completion = self.completion_tokens - before_completion
        if prompt or completion:
            self.add(prompt, completion)


def _diagnostics(out: dict, meter: Any) -> dict:
    """What the run knew, why it was capped, and where its evidence came from.

    Triage classes are recomputed with the shared classifier rather than read from a
    model's summary: the prior a diagnosis is judged against must be the cluster's, and
    `loops` counts re-entries into `triage_and_plan`, which is what the loop does.
    """
    rca = (out or {}).get("rca") or {}
    classes: list[str] = []
    snap = (out or {}).get("triage")
    if snap is not None and hasattr(snap, "pods"):
        from evolv.scanner.classify import matches

        classes = sorted({m.issue for m in matches(snap)})
    nodes = [str(c.get("node") or "") for c in meter.calls]
    rejected = [str(r) for r in ((out or {}).get("fix_rejections") or []) if str(r).strip()]
    codes = sorted({r.split(":", 1)[0] for r in rejected})
    tiers: dict[str, int] = {}
    origins: dict[str, int] = {}
    for item in (out or {}).get("evidence") or []:
        tier = str(item.get("tier") or "unknown")
        origin = str(item.get("origin") or item.get("source") or "unknown")
        tiers[tier] = tiers.get(tier, 0) + 1
        origins[origin] = origins.get(origin, 0) + 1
    return {
        "triage_classes": classes,
        "status_reasons": list(rca.get("status_reasons") or []),
        "rejection_codes": codes,
        "loops": max(0, nodes.count("triage_and_plan") - 1),
        "evidence_tiers": tiers,
        "evidence_origins": origins,
    }


def _totals(meter: Any) -> dict:
    """Per-run token totals and the rate, summed from the calls the run recorded."""
    from evolv.eval.pricing import rate_for

    rate = rate_for(meter.model)
    return {
        # Per run, because a record is about one scenario: `llm_calls` was session
        # cumulative, which made a 5-call scenario look like a 72-call one.
        "llm_calls": int(getattr(meter, "llm_calls", 0) or 0),
        "session_llm_calls": int(getattr(meter, "session_llm_calls", 0) or 0),
        "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in meter.calls),
        "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in meter.calls),
        "reasoning_tokens": sum(int(c.get("reasoning_tokens") or 0) for c in meter.calls),
        "priced_with": rate.describe() if rate else "unpriced",
    }


# Bumped when a record gains or changes a field. A reader that finds an older number
# knows which fields may be missing instead of guessing from the absence of a key.
SCHEMA_VERSION = 2


@dataclass
class RunRecord:
    scenario: str
    attempt: int
    model: str
    tokens: int
    usd: float
    steps: int
    status: str
    category: str
    held_out: bool = False
    schema_version: int = SCHEMA_VERSION
    # What the run spent and what it was allowed, kept as numbers so a report does not
    # have to parse the category string to find out how far over it went.
    spent_usd: float = 0.0
    cap_usd: float | None = None
    # An aborted run still says how far it got: a record of nothing is not a record.
    last_node: str = ""
    llm_calls: int = 0
    session_llm_calls: int = 0
    evidence: int = 0
    # Every model call, with the node that made it: a per-node breakdown is how prompt
    # bloat becomes visible instead of being averaged away.
    calls: list[dict] = field(default_factory=list)
    by_node: dict[str, dict] = field(default_factory=dict)
    error: str = ""
    requests: int = 0
    retries: int = 0
    output_truncated: bool = False
    # Totals a dashboard can be compared with, summed from `calls` so the two cannot
    # disagree, and the rate every `usd` in this record was computed at.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    priced_with: str = ""
    # What the run new: the triage classes it started from, why the status was capped,
    # which guardrails refused a proposal, and how many loops and retries it took.
    triage_classes: list[str] = field(default_factory=list)
    status_reasons: list[str] = field(default_factory=list)
    rejection_codes: list[str] = field(default_factory=list)
    loops: int = 0
    # Evidence provenance: a report can only claim what it can say the origin of.
    evidence_tiers: dict[str, int] = field(default_factory=dict)
    evidence_origins: dict[str, int] = field(default_factory=dict)
    # What the run proposed, and what a server said about it. Without these a pass cannot
    # be reviewed after the terminal has scrolled: `1/1` says the predicates held, not how.
    fix: dict = field(default_factory=dict)
    dry_run: dict = field(default_factory=dict)
    predicates: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def scan_prompts(prompts: list[str], canaries: list[str]) -> list[str]:
    """Problems with a prompt log: a canary or a key-shaped string in any prompt."""
    problems: list[str] = []
    for i, prompt in enumerate(prompts):
        for canary in canaries:
            if canary and canary in prompt:
                problems.append(f"prompt {i}: canary {canary[:8]}...")
        for match in KEY_SHAPES.findall(prompt):
            problems.append(f"prompt {i}: key-shaped {match[:8]}...")
    return problems


def dry_run_argv(
    context: str, namespace: str, kind: str, name: str, patch: list[dict]
) -> list[str]:
    """The argv for a server-side dry run, built from the structured proposal.

    A list, never a string: nothing here is parsed from a display form or handed to a
    shell. The caller's own identity runs it, and the namespace and fingerprint are
    checked before it is built.
    """
    if not namespace.startswith("agent-chaos-"):
        raise ValueError(f"dry runs are only allowed in agent-chaos-* (got {namespace!r})")
    if context != "agent-lab":
        raise ValueError(f"dry runs are only allowed against agent-lab (got {context!r})")
    return [
        "kubectl",
        "--context",
        context,
        "patch",
        f"{kind.lower()}/{name}",
        "-n",
        namespace,
        "--type",
        "json",
        "-p",
        json.dumps(patch),
        "--dry-run=server",
    ]


def run_scenario(
    scenario: str,
    attempt: int,
    *,
    meter: Meter,
    run: Callable[[], dict],
    cleanup: Callable[[], None],
    progress: dict | None = None,
    expected: dict | None = None,
    dry_run: dict | None = None,
) -> RunRecord:
    """One scenario attempt: metered, cleaned up, and never allowed to overrun a cap."""
    meter.start_run()
    before_tokens, before_usd = meter.session_tokens, meter.session_usd
    out: dict = {}
    aborted: str | None = None
    try:
        out = run()
    except BudgetExceeded as exc:
        # An abort is a result too: the spend still counts against the session, the
        # record says why, and cleanup runs.
        aborted = exc.reason
    finally:
        cleanup()
    tokens = meter.session_tokens - before_tokens
    usd = meter.session_usd - before_usd
    if aborted:
        # An aborted run reports the same facts a completed one does: what it spent, what
        # it was allowed, where it got to and what each call cost. A record of zeros is
        # not a record — it made smoke A look like a run that did nothing.
        progress = progress or {}
        return RunRecord(
            **_totals(meter),
            scenario=scenario,
            attempt=attempt,
            model=meter.model,
            tokens=tokens,
            usd=round(usd, 6),
            steps=int(progress.get("steps") or out.get("steps", 0) or 0),
            status="aborted",
            category=budget_category(aborted, meter.run_usd, meter.caps.run_usd),
            spent_usd=round(meter.run_usd, 6),
            cap_usd=caps_usd_for(meter),
            last_node=str(progress.get("node") or ""),
            calls=list(meter.calls),
            by_node=dict(meter.by_node),
            requests=int(meter.requests),
            retries=int(meter.retries),
            evidence=int(progress.get("evidence") or 0),
            output_truncated=bool(getattr(meter, "output_truncated", False)),
            held_out=scenario in held_out(),
        )
    return RunRecord(
        **_totals(meter),
        **_diagnostics(out, meter),
        scenario=scenario,
        attempt=attempt,
        model=meter.model,
        tokens=tokens,
        usd=round(usd, 6),
        # `out["steps"]` is the last node's delta (always 1); the run's own count is the
        # cumulative one the stream kept.
        steps=int((progress or {}).get("steps") or out.get("steps") or 0),
        status=str((out.get("rca") or {}).get("status", "unknown")),
        category=str((out.get("rca") or {}).get("root_cause", {}).get("cls", "unknown")),
        spent_usd=round(usd, 6),
        cap_usd=caps_usd_for(meter),
        calls=list(meter.calls),
        by_node=dict(meter.by_node),
        requests=int(meter.requests),
        retries=int(meter.retries),
        output_truncated=bool(getattr(meter, "output_truncated", False)),
        # The same fields an aborted run reports: a successful record that says nothing
        # about where it went is as useless as one that says nothing about what it spent.
        last_node=str((progress or {}).get("node") or ""),
        evidence=int((progress or {}).get("evidence") or 0),
        fix=_fix_summary(out.get("fix")),
        dry_run=dict(dry_run or {}),
        predicates=list((expected or {}).get("fix_predicates") or []),
        held_out=scenario in held_out(),
    )


def _fix_summary(fix: dict | None) -> dict:
    """The proposal as a record: what it changes, where, and on what grounds."""
    if not fix:
        return {}
    return {
        "kind": fix.get("kind", ""),
        "target": fix.get("target") or {},
        "patch": fix.get("patch") or [],
        "derivation": fix.get("derivation", ""),
        "risk": fix.get("risk", ""),
        "unchecked": list(fix.get("unchecked") or []),
        "validated": bool(fix.get("validated")),
        "diff": fix.get("diff", ""),
    }


def summarise(records: list[RunRecord], expected: dict[str, str]) -> dict:
    """Per-scenario pass rate, steps, tokens and cost, with held-out runs labelled."""
    out: dict[str, dict] = {}
    for r in records:
        row = out.setdefault(
            r.scenario,
            {
                "attempts": 0,
                "passes": 0,
                "held_out": r.held_out,
                "steps": [],
                "tokens": 0,
                "usd": 0.0,
                "categories": [],
            },
        )
        row["attempts"] += 1
        row["passes"] += int(r.category == expected.get(r.scenario))
        row["steps"].append(r.steps)
        row["tokens"] += r.tokens
        row["usd"] = round(row["usd"] + r.usd, 6)
        row["categories"].append(r.category)
    for row in out.values():
        row["pass_rate"] = round(row["passes"] / row["attempts"], 3) if row["attempts"] else 0.0
        row["median_steps"] = sorted(row["steps"])[len(row["steps"]) // 2] if row["steps"] else 0
    return out


def save_records(path: Path, records: list[RunRecord]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.as_dict() for r in records], indent=2) + "\n")
    return path


def caps_usd_for(meter: Meter) -> float | None:
    """The money cap that applied to the run that just finished, if one did."""
    if meter.local:
        return None
    return meter.caps.run_usd


def budget_category(reason: str, spent: float | int, cap: float | int) -> str:
    """`budget_exceeded:run_usd spent=0.088 cap=0.050`, which a reader can act on."""
    shown = f"{spent:.3f}" if isinstance(spent, float) else str(spent)
    limit = f"{cap:.3f}" if isinstance(cap, float) else str(cap)
    return f"budget_exceeded:{reason} spent={shown} cap={limit}"


def llm_failure(exc: BaseException) -> str | None:
    """One line for a model call that could not complete, or None if it is not that.

    Connection failures, timeouts and 5xx answers are all "the model is not answering":
    one category, one sentence, because the difference is in the message, not the action.
    """
    import httpx

    if isinstance(exc, LLMUnreachable):
        return exc.detail
    if isinstance(exc, httpx.HTTPError | TimeoutError | ConnectionError):
        return f"{exc.__class__.__name__}: {exc}"[:300]
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return f"the endpoint answered HTTP {status}"[:300]
    # openai raises its own classes; they carry the httpx error underneath.
    name = exc.__class__.__name__
    if name in ("APIConnectionError", "APITimeoutError", "InternalServerError"):
        return f"{name}: {exc}"[:300]
    cause = exc.__cause__
    if cause is not None and name not in ("HTTPStatusError",):
        return llm_failure(cause)
    return None
