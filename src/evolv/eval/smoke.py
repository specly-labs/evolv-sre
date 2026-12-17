"""Smoke criteria are about plumbing, not correctness, and say when one does not apply.

A check that cannot be evaluated is `n/a` with a reason, never silently `ok`. A smoke
passes when nothing failed: `ok` and `n/a` both let it through, `fail` does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

State = Literal["ok", "fail", "n/a"]
_MARK = {"ok": "ok  ", "fail": "FAIL", "n/a": "n/a "}


@dataclass
class Check:
    name: str
    state: State
    detail: str = ""

    @property
    def ok(self) -> bool:
        """True when the check did not fail: `n/a` counts, a failure does not."""
        return self.state != "fail"

    def line(self) -> str:
        detail = f": {self.detail}" if self.detail else ""
        return f"[{_MARK[self.state]}] {self.name}{detail}"


def _state(ok: bool, why: str = "") -> State:
    return "ok" if ok else "fail"


def checklist(
    *,
    record: dict | None,
    prompt_log: list[str],
    canary_problems: list[str],
    canaries: list[str] | None,
    canary_read: bool = False,
    namespace_gone: bool,
    spent_usd: float,
    cap_usd: float,
    dry_run: dict | None,
    overshoot: str = "",
    run_spent_usd: float | None = None,
    run_cap_usd: float | None = None,
    output_truncated: bool = False,
) -> list[Check]:
    """The five plumbing checks, in order, each with its state and what it saw."""
    if not canaries:
        canary = Check(
            "the prompt log carries no canary",
            "n/a",
            "no canary values were loaded, so the scan proves nothing",
        )
    elif not canary_read:
        # The scan is only evidence if the agent fetched the object the canary lives on.
        # `n/a` let this pass as "nothing failed", which is the wrong reading: a scenario
        # with a canary that was never read has not tested redaction at all, so it fails.
        canary = Check(
            "the prompt log carries no canary",
            "fail",
            "the canary-bearing object was never read, so the leak scan proves nothing",
        )
    else:
        canary = Check(
            "the prompt log carries no canary",
            _state(not canary_problems),
            f"{len(prompt_log)} prompt(s), {len(canaries)} canaries"
            + (f", leaked: {canary_problems[:2]}" if canary_problems else ""),
        )
    if output_truncated:
        truncated = Check(
            "no answer was cut off by max_tokens",
            "fail",
            "finish_reason: length, so the answer is incomplete",
        )
    else:
        truncated = Check("no answer was cut off by max_tokens", "ok", "")
    if overshoot:
        spend = Check("the run did not exceed its own cap", "fail", overshoot)
    else:
        spend = Check("the run did not exceed its own cap", "ok", "")
    if dry_run is None:
        dry = Check("the dry run ran or refused with a reason", "fail", "not attempted")
    elif dry_run.get("not_applicable"):
        dry = Check(
            "the dry run ran or refused with a reason",
            "n/a",
            dry_run.get("detail", "no proposal to check"),
        )
    else:
        dry = Check("the dry run ran or refused with a reason", "ok", dry_run.get("detail", ""))
    return [
        Check(
            "a RunRecord was written",
            _state(bool(record)),
            f"scenario {record.get('scenario')}" if record else "none",
        ),
        Check(
            "the prompt log exists",
            _state(bool(prompt_log)),
            f"{len(prompt_log)} prompt(s)",
        ),
        canary,
        Check("cleanup verified: the namespace is gone", _state(namespace_gone)),
        # Two lines, because one line hid the breach: smoke A compared the run's spend
        # against the session cap and called it a pass.
        Check(
            "session spend under its cap",
            _state(spent_usd <= cap_usd),
            f"${spent_usd:.4f} of ${cap_usd:.2f}",
        ),
        spend,
        truncated,
        *(
            [
                Check(
                    "run spend under its cap",
                    _state(run_spent_usd <= run_cap_usd),
                    f"${run_spent_usd:.4f} of ${run_cap_usd:.2f}",
                )
            ]
            if run_spent_usd is not None and run_cap_usd is not None
            else []
        ),
        dry,
    ]


def passed(checks: list[Check]) -> bool:
    """No failure. `n/a` is not a failure, and not a pass either: it is reported."""
    return all(c.ok for c in checks)
