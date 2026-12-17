"""What a call costs, from a maintained table rather than one I wrote by hand.

The hand table said $2.50/M in and $10.00/M out for `gpt-6-luna`. The real rate is
$0.10/$0.50: 25x and 20x too high. Every cap decision built on it was wrong in the
direction that refuses cheap runs.

So `genai-prices` (pydantic) owns the rates. It carries a dated snapshot and knows the
providers, so this module never invents a number. Where the operator's invoice disagrees
with it, the invoice wins, and the override says so and carries its date.
"""

from __future__ import annotations

from dataclasses import dataclass

# Where the published rates live, for the entries that come from the library rather than
# from an invoice. An override carries its own note and deliberately no URL: an invoice
# is not a web page, and inventing a link would make the provenance look stronger.
GENAI_PRICES_URL = "https://github.com/pydantic/genai-prices"

# The hand table this project shipped before `afc2602`, kept only so a plan can show the
# same worst case under both prices. Two numbers for one estimate is a review prompt:
# if they differ by an order of magnitude, someone is about to be wrong about the cost.
LEGACY: dict[str, tuple[float, float, str]] = {
    "gpt-6-luna": (2.50, 10.00, "hand table, as of 2026-03-01, replaced by afc2602"),
}


def legacy_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """What the same tokens cost under the pre-afc2602 table, or None when unlisted."""
    entry = LEGACY.get(model)
    if entry is None:
        return None
    inp, out, _ = entry
    return (prompt_tokens * inp + completion_tokens * out) / 1_000_000


# Where an invoice disagrees with the published table, the invoice wins: it is what was
# actually charged. Each entry carries the date it was read, so it can be re-checked.
OVERRIDES: dict[str, tuple[float, float, str]] = {
    "gpt-6-luna": (0.10, 0.50, "operator invoice"),
}


@dataclass(frozen=True)
class Rate:
    """USD per million tokens, and where the number came from."""

    input_per_m: float
    output_per_m: float
    source: str
    as_of: str = ""
    url: str = ""

    def describe(self) -> str:
        date = f", as of {self.as_of}" if self.as_of else ""
        return f"${self.input_per_m:g}/M in, ${self.output_per_m:g}/M out ({self.source}{date})"


def rate_for(model: str) -> Rate | None:
    """The rate for a model, or None when nothing knows it."""
    if model in OVERRIDES:
        inp, out, note = OVERRIDES[model]
        return Rate(inp, out, note, "2026-09-22", "")
    try:
        from genai_prices import Usage, calc_price

        # One million of each is the rate per million, which is how a table is read.
        price = calc_price(Usage(input_tokens=1_000_000, output_tokens=1_000_000), model_ref=model)
    except Exception:
        return None
    return Rate(
        float(price.input_price), float(price.output_price), "genai-prices", url=GENAI_PRICES_URL
    )


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """What one call cost, or None when the model has no known rate."""
    rate = rate_for(model)
    if rate is None:
        return None
    return (prompt_tokens * rate.input_per_m + completion_tokens * rate.output_per_m) / 1_000_000
