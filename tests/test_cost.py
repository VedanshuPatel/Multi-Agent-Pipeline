import pytest

from underwriting import cost
from underwriting.cost import Price

ASTRA = "gpt-6-astra"
FALLBACK_MODEL = "Mistral-Small-3.2-24B-Instruct-2506"
MILLION = 1_000_000


def _cost(model=ASTRA, input_tokens=0, cached=0, cache_write=0, output_tokens=0):
    return cost.call_cost_usd(
        model,
        input_tokens=input_tokens,
        cached_input_tokens=cached,
        cache_write_input_tokens=cache_write,
        output_tokens=output_tokens,
    )


# ---------- prices ----------
def test_astra_price_is_us_data_zone_standard_short_context():
    # Microsoft's GA announcement for GPT-6 Astra, checked 2026-12-03 (DESIGN.md section 13).
    assert cost.PRICES[ASTRA] == Price(
        input=11.00, cached_input=1.10, cache_write=13.75, output=55.00
    )


def test_anonymous_fallback_model_is_free():
    assert cost.PRICES[FALLBACK_MODEL] == Price(0.0, 0.0, 0.0, 0.0)


# ---------- price_of: model names as the API reports them ----------
@pytest.mark.parametrize(
    "model", [ASTRA, "gpt-6-astra-2026-09-22"], ids=["deployment-name", "dated-version"]
)
def test_price_of_finds_astra_by_name_or_dated_version(model):
    assert cost.price_of(model) == cost.PRICES[ASTRA]


@pytest.mark.parametrize(
    "model",
    ["gpt-6-astra-mini", "gpt-6-sol", "some-other-model"],
    ids=["variant", "sibling", "unknown"],
)
def test_price_of_model_without_a_price_returns_none(model):
    # Never price one model at another's rate: an unknown model's cost stays unknown.
    assert cost.price_of(model) is None


# ---------- call_cost_usd ----------
RATES = [
    pytest.param({"input_tokens": MILLION}, 11.00, id="input"),
    pytest.param({"input_tokens": MILLION, "cached": MILLION}, 1.10, id="cached-input"),
    pytest.param({"input_tokens": MILLION, "cache_write": MILLION}, 13.75, id="cache-write"),
    pytest.param({"output_tokens": MILLION}, 55.00, id="output"),
]


@pytest.mark.parametrize(("tokens", "expected"), RATES)
def test_call_cost_charges_each_token_kind_at_its_rate(tokens, expected):
    assert _cost(**tokens) == pytest.approx(expected)


def test_call_cost_adds_every_token_kind():
    # 1,156 uncached input + 256 cached input + 388 output tokens.
    usd = _cost(input_tokens=1412, cached=256, output_tokens=388)

    assert usd == pytest.approx((1156 * 11.00 + 256 * 1.10 + 388 * 55.00) / MILLION)


def test_call_cost_on_free_fallback_is_zero():
    assert _cost(FALLBACK_MODEL, input_tokens=1412, output_tokens=388) == 0.0


def test_call_cost_of_model_without_a_price_is_none():
    assert _cost("some-other-model", input_tokens=1412, output_tokens=388) is None


# ---------- budgets (DESIGN.md section 13) ----------
def test_cost_budget_is_25_cents_per_case():
    assert cost.COST_BUDGET_USD == 0.25


def test_real_time_budget_is_5_seconds_per_case():
    assert cost.REAL_TIME_BUDGET_MS == 5000


@pytest.mark.parametrize(
    ("value", "budget", "verdict"),
    [(0.21, 0.25, "within"), (0.25, 0.25, "within"), (0.26, 0.25, "over")],
    ids=["under", "at", "over"],
)
def test_against_budget_says_within_or_over(value, budget, verdict):
    assert cost.against_budget(value, budget) == verdict
