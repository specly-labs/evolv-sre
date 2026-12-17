"""One tiny call per reasoning effort, to see whether the setting reaches the provider.

The 8x1 archive recorded zero reasoning tokens on every call, at `low` and `medium`
alike. That is either a normalisation bug (fixed: see `REASONING_PATHS`) or a provider
that ignores the parameter. This probe answers which, for a few cents, and prints only
the usage fields — no prompt, no answer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from evolv.eval.pricing import cost_usd
from evolv.graph.meter import reasoning_tokens_from

# The whole probe is bounded here: three calls at the smallest useful allowance. A
# refusal before the first call is cheaper than discovering the ceiling afterwards.
PROBE_CAP_USD = 0.02
PROBE_ALLOWANCE = 256
EFFORTS = ("low", "medium", "high")
PROMPT = "Reply with the single word: ready"


@dataclass
class ProbeCall:
    effort: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    usd: float = 0.0
    usage: dict = field(default_factory=dict)
    error: str = ""


def worst_case_usd(model: str, efforts: tuple[str, ...] = EFFORTS) -> float | None:
    """The most the probe can cost: every call at its allowance, all output."""
    per_call = cost_usd(model, 0, PROBE_ALLOWANCE)
    return None if per_call is None else round(per_call * len(efforts), 6)


def _live_call(effort: str, prompt: str, allowance: int) -> Any:
    """One real call at one effort, with the same client factory the graph uses."""
    from langchain_core.messages import HumanMessage

    from evolv.graph.llm import chat_model

    return chat_model(allowance, effort).invoke([HumanMessage(content=prompt)])


def probe(
    model: str,
    *,
    efforts: tuple[str, ...] = EFFORTS,
    call: Callable[[str, str, int], Any] | None = None,
    cap_usd: float = PROBE_CAP_USD,
) -> tuple[list[ProbeCall], float]:
    """Call the model once per effort; return the rows and the spend.

    Raises `ValueError` before the first call when the ceiling cannot pay for it.
    """
    bound = worst_case_usd(model, efforts)
    if bound is None:
        raise ValueError(f"no price for {model!r}: the probe refuses to guess a cost")
    if bound > cap_usd:
        raise ValueError(f"worst case ${bound:.4f} exceeds the probe ceiling ${cap_usd:.2f}")
    if call is None:
        call = _live_call

    rows: list[ProbeCall] = []
    for effort in efforts:
        row = ProbeCall(effort=effort)
        try:
            response = call(effort, PROMPT, PROBE_ALLOWANCE)
        except Exception as exc:  # a probe that fails says so and keeps going
            row.error = f"{type(exc).__name__}: {exc}"[:200]
            rows.append(row)
            continue
        usage = getattr(response, "usage_metadata", None) or {}
        meta = getattr(response, "response_metadata", None) or {}
        raw = meta.get("token_usage") if isinstance(meta.get("token_usage"), dict) else meta
        row.prompt_tokens = int(usage.get("input_tokens") or 0)
        row.completion_tokens = int(usage.get("output_tokens") or 0)
        row.reasoning_tokens = reasoning_tokens_from(usage, raw)
        row.usage = {"usage_metadata": dict(usage), "token_usage": dict(raw or {})}
        row.usd = round(cost_usd(model, row.prompt_tokens, row.completion_tokens) or 0.0, 6)
        rows.append(row)
    return rows, round(sum(r.usd for r in rows), 6)


def table(rows: list[ProbeCall], spend: float, model: str) -> list[str]:
    """The report: usage fields, per-call cost, and paste-ready totals."""
    out = [f"probe effort  model {model}  ceiling ${PROBE_CAP_USD:.2f}"]
    for r in rows:
        if r.error:
            out.append(f"  {r.effort:<7} error {r.error}")
            continue
        out.append(
            f"  {r.effort:<7} in={r.prompt_tokens} out={r.completion_tokens} "
            f"reasoning={r.reasoning_tokens} usd={r.usd:.6f}"
        )
    tin = sum(r.prompt_tokens for r in rows)
    tout = sum(r.completion_tokens for r in rows)
    treason = sum(r.reasoning_tokens for r in rows)
    out.append(f"TOTAL in={tin} out={tout} reasoning={treason} usd={spend:.6f}")
    return out
