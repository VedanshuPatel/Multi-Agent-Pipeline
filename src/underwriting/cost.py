"""What an LLM call costs, and the budgets a case is judged against (SCOPE Part 4).

Prices and budgets live in code on purpose: a change goes through review and tests. Costs come
from the token counts the API reported (on each LLM span), never from estimates.
"""

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    input: float
    cached_input: float
    cache_write: float
    output: float


PRICES = {
    # GPT-6 Astra, US Data Zone Standard, short context. Source: Microsoft's GA announcement,
    # "GPT-6 Astra: Frontier intelligence for work, now available in Microsoft Foundry",
    # checked 2026-12-03. Long context (far beyond these prompts) is priced higher.
    "gpt-6-astra": Price(input=11.00, cached_input=1.10, cache_write=13.75, output=55.00),
    # OVHcloud AI Endpoints, anonymous tier: free.
    "Mistral-Small-3.2-24B-Instruct-2506": Price(0.0, 0.0, 0.0, 0.0),
}

# Budgets set before building (DESIGN.md section 13).
COST_BUDGET_USD = 0.25  # per case
REAL_TIME_BUDGET_MS = 5000  # end to end, per case, while a customer waits


def price_of(model: str) -> Price | None:
    """The price for a model name as the API reports it: the priced name itself, or the name
    with a date version that Azure appends (``gpt-6-astra-2026-09-22``). Any other model,
    even one whose name starts the same, has no price."""
    for name, price in PRICES.items():
        if re.fullmatch(rf"{re.escape(name)}(-\d{{4}}-\d{{2}}-\d{{2}})?", model):
            return price
    return None


def call_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cached_input_tokens: int,
    cache_write_input_tokens: int,
    output_tokens: int,
) -> float | None:
    """The cost of one call in USD, or None when the model has no price.

    Cached and cache-write tokens are part of the input tokens, each billed at its own rate.
    """
    price = price_of(model)
    if price is None:
        return None
    uncached = input_tokens - cached_input_tokens - cache_write_input_tokens
    return (
        uncached * price.input
        + cached_input_tokens * price.cached_input
        + cache_write_input_tokens * price.cache_write
        + output_tokens * price.output
    ) / 1_000_000


def against_budget(value: float, budget: float) -> Literal["within", "over"]:
    return "within" if value <= budget else "over"
