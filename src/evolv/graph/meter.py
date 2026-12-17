"""One metering component. Every counter the UI or the report shows comes from here.

The graph state carries the meter's snapshot; nodes never invent a count. LLM calls,
broker requests and sandbox runs are all recorded against the run id the runtime
already uses for the audit log, so the two records can be compared in a test.

Token counts are estimated (characters over four) unless the provider reports usage;
`tokens_estimated` says which, so the UI never implies precision it does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Where a reasoning count can appear. LangChain normalises it to `output_token_details`,
# but that normalisation is per-integration: a response that only carries the provider's
# own `completion_tokens_details` or `output_tokens_details` used to read as zero
# reasoning, which is indistinguishable from a model that did not think.
REASONING_PATHS: tuple[tuple[str, ...], ...] = (
    ("output_token_details", "reasoning"),  # LangChain AIMessage.usage_metadata
    ("completion_tokens_details", "reasoning_tokens"),  # chat completions
    ("output_tokens_details", "reasoning_tokens"),  # responses API
)


def reasoning_tokens_from(*payloads: dict | None) -> int:
    """The first reasoning count any payload carries, in the order above.

    First rather than sum: the same number reaches here under two names when both
    shapes are present, and adding them would double the cost of thinking.
    """
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        for path in REASONING_PATHS:
            node: Any = payload
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
            if isinstance(node, int) and not isinstance(node, bool):
                return node
    return 0


def _estimate(messages: Any) -> int:
    """~4 characters per token, the same rough factor the prompts are budgeted with."""
    total = 0
    for m in messages or []:
        content = getattr(m, "content", m)
        total += len(str(content))
    return total // 4


@dataclass
class Meter:
    run_id: str = ""
    steps: int = 0
    llm_calls: int = 0
    # Cumulative across a session, so a per-run record can still say what the session did.
    session_llm_calls: int = 0
    tool_calls: int = 0
    sandbox_runs: int = 0
    broker_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = True
    # The last completion hit its token limit, so its answer is incomplete.
    output_truncated: bool = False
    # Thinking is not free: on a reasoning model it is most of the completion.
    reasoning_tokens: int = 0
    model: str = ""  # for pricing, set by the session that caps the cost
    _usd: float = 0.0  # cost accounting, filled by a session that prices calls
    started_at: float = 0.0
    limits: dict[str, int] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    # The provider's own numbers for the most recent call, kept verbatim so a record can
    # be audited against the payload rather than against this module's reading of it.
    last_usage: dict = field(default_factory=dict)

    # ---- recording -------------------------------------------------------
    def step(self, node: str) -> None:
        self.steps += 1
        self.events.append({"kind": "step", "node": node})

    def llm(self, messages: Any, response: Any) -> None:
        """Charge one call, and notice when the model was cut off mid-answer.

        `finish_reason: length` means the answer hit `max_tokens` and whatever it was
        writing is incomplete. Recording that is the difference between "the model was
        wrong" and "the model was not allowed to finish".
        """
        meta = getattr(response, "response_metadata", None) or {}
        raw = meta.get("token_usage") if isinstance(meta.get("token_usage"), dict) else meta
        reasoning = reasoning_tokens_from(
            getattr(response, "usage_metadata", None), raw, getattr(response, "usage", None)
        )
        if reasoning:
            self.reasoning_tokens += reasoning
        self.last_usage = {
            "usage_metadata": dict(getattr(response, "usage_metadata", None) or {}),
            "token_usage": dict(raw or {}),
            "reasoning_tokens": reasoning,
        }
        if str(meta.get("finish_reason") or "").lower() == "length":
            self.output_truncated = True
        usage = getattr(response, "usage_metadata", None) or {}
        prompt = usage.get("input_tokens")
        completion = usage.get("output_tokens")
        if isinstance(prompt, int) and isinstance(completion, int):
            self.tokens_estimated = False
        else:
            prompt, completion = _estimate(messages), _estimate([response])
        self.llm_calls += 1
        self.session_llm_calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.events.append(
            {
                "kind": "llm",
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "estimated": not (isinstance(usage.get("input_tokens"), int)),
            }
        )

    def tool(self, name: str, ok: bool = True) -> None:
        self.tool_calls += 1
        self.events.append({"kind": "tool", "name": name, "ok": ok})

    def sandbox(self, name: str, exit_code: int | None) -> None:
        self.sandbox_runs += 1
        self.tool_calls += 1
        self.events.append({"kind": "sandbox", "name": name, "exit_code": exit_code})

    def broker_request(self, method: str) -> None:
        """Record one request handled by the read-only broker, including denials."""
        self.broker_requests += 1
        self.events.append({"kind": "broker_request", "method": method})

    # ---- reading ---------------------------------------------------------
    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def snapshot(self) -> dict:
        """What the graph state carries: plain data, merged with the budget reducer."""
        return {
            "steps": self.steps,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "sandbox_runs": self.sandbox_runs,
            "broker_requests": self.broker_requests,
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_estimated": self.tokens_estimated,
            "output_truncated": self.output_truncated,
            "reasoning_tokens": self.reasoning_tokens,
            "started_at": self.started_at,
            **self.limits,
        }

    def status_line(
        self, elapsed_s: float, token_ttl_s: float | None = None, audit_writable: bool = True
    ) -> str:
        """One row, as the TUI header shows it (spec v3.1 section 3)."""
        est = "~" if self.tokens_estimated else ""
        parts = [
            f"steps {self.steps}/{self.limits.get('steps_limit', '-')}",
            f"calls {self.tool_calls}/{self.limits.get('tool_calls_limit', '-')}",
            f"tokens {est}{_human(self.tokens)}/{_human(self.limits.get('tokens_limit', 0))}",
            f"time {int(elapsed_s)}s",
        ]
        if not audit_writable:
            parts.append("AUDIT UNWRITABLE: requests are being refused")
        if token_ttl_s is not None:
            parts.append(f"token ttl {int(token_ttl_s // 60)}m")
        return " \u00b7 ".join(parts)


def _human(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)
