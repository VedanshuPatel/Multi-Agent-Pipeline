import os

import pydantic
import pytest

from underwriting.bootstrap import build_llm
from underwriting.config import OVH_AI_ENDPOINTS, Settings
from underwriting.llm import FallbackLLM
from underwriting.openai_adapter import ChatCompletionsAdapter, ResponsesAdapter

ENDPOINT = "https://example.test/openai/v1"
ENV = {
    "AZURE_OPENAI_ENDPOINT": ENDPOINT,
    "AZURE_OPENAI_API_KEY": "test-key",
    "PRIMARY_REASONING_EFFORT": "low",
    "LLM_REQUEST_TIMEOUT_S": "45",
}


class _Answer(pydantic.BaseModel):
    city: str


def _llm():
    return build_llm(Settings.from_env(ENV))


def _ask(llm):
    return llm(
        instructions="Answer with the city only.", prompt="Capital of France?", schema=_Answer
    )


# ---------- build_llm: the primary ----------
def test_build_llm_wraps_primary_in_fallback_llm():
    assert isinstance(_llm(), FallbackLLM)


def test_build_llm_primary_is_responses_adapter():
    assert isinstance(_llm().primary, ResponsesAdapter)


def test_build_llm_primary_calls_configured_deployment():
    assert _llm().primary.deployment == "gpt-6-astra"


def test_build_llm_primary_uses_azure_endpoint():
    assert str(_llm().primary.client.base_url) == f"{ENDPOINT}/"


def test_build_llm_primary_uses_azure_api_key():
    assert _llm().primary.client.api_key == "test-key"


def test_build_llm_primary_passes_reasoning_effort():
    assert _llm().primary.reasoning_effort == "low"


def test_build_llm_primary_passes_max_output_tokens():
    assert _llm().primary.max_output_tokens == 8000


# ---------- build_llm: the fallback ----------
def test_build_llm_fallback_is_chat_completions_adapter():
    assert isinstance(_llm().fallback, ChatCompletionsAdapter)


def test_build_llm_fallback_calls_configured_model():
    assert _llm().fallback.model == "Mistral-Small-3.2-24B-Instruct-2506"


def test_build_llm_fallback_uses_ovh_endpoint():
    assert str(_llm().fallback.client.base_url) == f"{OVH_AI_ENDPOINTS}/"


def test_build_llm_fallback_is_anonymous():
    assert _llm().fallback.anonymous is True


def test_build_llm_fallback_passes_temperature():
    assert _llm().fallback.temperature == 0.0


# ---------- build_llm: shared client settings ----------
@pytest.mark.parametrize("side", ["primary", "fallback"])
def test_build_llm_client_uses_configured_timeout(side):
    assert getattr(_llm(), side).client.timeout == 45.0


@pytest.mark.parametrize("side", ["primary", "fallback"])
def test_build_llm_client_disables_sdk_retries(side):
    assert getattr(_llm(), side).client.max_retries == 0


# ---------- real deployments (slow, live) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_primary_returns_nonzero_input_tokens():
    primary = build_llm(Settings.from_env(os.environ)).primary

    response = _ask(primary)

    assert response.usage.input_tokens > 0


@pytest.mark.slow
@pytest.mark.eval
def test_real_fallback_returns_nonzero_input_tokens():
    fallback = build_llm(Settings.from_env(os.environ)).fallback

    response = _ask(fallback)

    assert response.usage.input_tokens > 0
