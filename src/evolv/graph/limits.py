"""How much thinking, and how much room, each kind of model call gets.

The cost of a live run is dominated by reasoning output tokens, not by prompt size: on
scenario 02 five calls produced 31.9k output tokens against 8.7k input, and four of the
five were answering with a small JSON object. Effort is therefore a per-call-kind setting,
not one number for the whole run.

The synthesis call is the exception: it writes a Python script, so it keeps room to write
and a higher effort. Everything else asks for a small structured object and gets less of
both.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    reasoning_effort: str
    max_completion_tokens: int


# Keyed by the `key` the node passes to llm_json. `*` is the fallback.
BY_KIND: dict[str, Limit] = {
    "plan": Limit("low", 2048),
    "rca": Limit("low", 4096),
    "fix": Limit("medium", 4096),
    "correction": Limit("low", 2048),
    "script": Limit("medium", 12000),
    "intake": Limit("low", 1024),
    "*": Limit("medium", 4096),
}


# A uniform profile for A/B runs: one effort and one allowance for every call kind, so a
# difference between two runs cannot be the table. `per-kind` is the default above.
PROFILES: dict[str, Limit] = {
    "uniform-12000-medium": Limit("medium", 12000),
}


def for_kind(key: str, profile: str = "per-kind") -> Limit:
    """The allowance for this call kind under the chosen profile."""
    chosen = PROFILES.get(profile)
    return chosen if chosen is not None else BY_KIND.get(key or "", BY_KIND["*"])
