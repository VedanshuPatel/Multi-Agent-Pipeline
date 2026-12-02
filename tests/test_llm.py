import os
from types import SimpleNamespace

import httpx2
import openai
import pydantic
import pytest

from underwriting.llm import (
    REQUEST_TIMEOUT_S,
    InvalidLLMResponse,
    LLMError,
    OpenAIResponsesLLM,
    TransientLLMError,
    llm_from_env,
)

DEPLOYMENT = "gpt-6-astra"
INSTRUCTIONS = "Answer with the capital city only."
PROMPT = "What is the capital of France?"
ENDPOINT = "https://example.test/openai/v1"
REQUEST = httpx2.Request("POST", f"{ENDPOINT}/responses")
ENV = {
    "AZURE_OPENAI_ENDPOINT": ENDPOINT,
    "AZURE_OPENAI_API_KEY": "test-key",
    "AZURE_OPENAI_DEPLOYMENT": DEPLOYMENT,
}
ENV_WITHOUT_KEY = {"AZURE_OPENAI_ENDPOINT": ENDPOINT, "AZURE_OPENAI_DEPLOYMENT": DEPLOYMENT}


class _Answer(pydantic.BaseModel):
    city: str


ANSWER = _Answer(city="Paris")
SCHEMA_ERROR = pydantic.ValidationError.from_exception_data("_Answer", [])


def _usage(input_tokens=120, cached_tokens=0, cache_write_tokens=0, output_tokens=40):
    # Shaped like openai's ResponseUsage.
    details = SimpleNamespace(cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens)
    return SimpleNamespace(
        input_tokens=input_tokens, input_tokens_details=details, output_tokens=output_tokens
    )


DEFAULT_USAGE = _usage()


def _response(output_parsed=ANSWER, usage=DEFAULT_USAGE, model=DEPLOYMENT):
    # Shaped like openai's ParsedResponse: only the fields the gateway reads.
    return SimpleNamespace(output_parsed=output_parsed, usage=usage, model=model)


class _FakeClient:
    """Stands in for openai.OpenAI: records responses.parse() calls, then returns or raises."""

    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result or _response()
        self.error = error
        self.responses = SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def _call(client):
    llm = OpenAIResponsesLLM(client, DEPLOYMENT)
    return llm(instructions=INSTRUCTIONS, prompt=PROMPT, schema=_Answer)


def _sent(client):
    _call(client)
    return client.calls[0]


# ---------- request and parsed output ----------
def test_llm_returns_parsed_output_from_response():
    assert _call(_FakeClient()).output == ANSWER


def test_llm_reports_model_named_in_response():
    client = _FakeClient(_response(model="gpt-6-astra-2026-09-22"))

    assert _call(client).model == "gpt-6-astra-2026-09-22"


def test_llm_sends_deployment_name_as_model():
    assert _sent(_FakeClient())["model"] == DEPLOYMENT


def test_llm_sends_instructions_to_api():
    assert _sent(_FakeClient())["instructions"] == INSTRUCTIONS


def test_llm_sends_prompt_as_input():
    assert _sent(_FakeClient())["input"] == PROMPT


def test_llm_requests_output_in_given_schema():
    assert _sent(_FakeClient())["text_format"] is _Answer


def test_llm_disables_server_side_storage():
    assert _sent(_FakeClient())["store"] is False


# ---------- token usage (always from the API response, never estimated) ----------
def _usage_of(usage):
    return _call(_FakeClient(_response(usage=usage))).usage


def test_llm_reads_input_tokens_from_response_usage():
    assert _usage_of(_usage(input_tokens=1412)).input_tokens == 1412


def test_llm_reads_cached_input_tokens_from_response_usage():
    assert _usage_of(_usage(cached_tokens=256)).cached_input_tokens == 256


def test_llm_reads_cache_write_tokens_from_response_usage():
    assert _usage_of(_usage(cache_write_tokens=1024)).cache_write_input_tokens == 1024


def test_llm_reads_output_tokens_from_response_usage():
    assert _usage_of(_usage(output_tokens=388)).output_tokens == 388


def test_llm_missing_usage_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _usage_of(None)


# ---------- SDK errors become domain errors ----------
def _status_error(error_class, status):
    return error_class("simulated", response=httpx2.Response(status, request=REQUEST), body=None)


SDK_TRANSIENT_ERRORS = [
    pytest.param(openai.APITimeoutError(request=REQUEST), id="timeout"),
    pytest.param(openai.APIConnectionError(request=REQUEST), id="connection"),
    pytest.param(_status_error(openai.RateLimitError, 429), id="rate-limit-429"),
    pytest.param(_status_error(openai.InternalServerError, 500), id="server-error-500"),
]


@pytest.mark.parametrize("sdk_error", SDK_TRANSIENT_ERRORS)
def test_llm_transient_sdk_error_raises_transient_llm_error(sdk_error):
    with pytest.raises(TransientLLMError):
        _call(_FakeClient(error=sdk_error))


def test_llm_schema_validation_failure_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _call(_FakeClient(error=SCHEMA_ERROR))


def test_llm_missing_parsed_output_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _call(_FakeClient(_response(output_parsed=None)))


def test_llm_authentication_error_raises_non_retryable_llm_error():
    # Exactly LLMError, not one of its retryable subclasses, so it is never retried.
    with pytest.raises(LLMError, check=lambda error: type(error) is LLMError):
        _call(_FakeClient(error=_status_error(openai.AuthenticationError, 401)))


# ---------- building the real LLM from the environment ----------
def test_llm_from_env_disables_sdk_retries():
    # Our retry logic owns retries, so every attempt shows up in the trace.
    assert llm_from_env(ENV).client.max_retries == 0


def test_llm_from_env_sets_request_timeout():
    assert llm_from_env(ENV).client.timeout == REQUEST_TIMEOUT_S


def test_llm_from_env_uses_endpoint_as_base_url():
    assert str(llm_from_env(ENV).client.base_url) == f"{ENDPOINT}/"


def test_llm_from_env_uses_deployment_from_environment():
    assert llm_from_env(ENV).deployment == DEPLOYMENT


def test_llm_from_env_missing_variable_raises_value_error_naming_it():
    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
        llm_from_env(ENV_WITHOUT_KEY)


# ---------- real Azure OpenAI deployment (slow, paid) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_llm_returns_nonzero_input_tokens():
    llm = llm_from_env(os.environ)

    response = llm(instructions=INSTRUCTIONS, prompt=PROMPT, schema=_Answer)

    assert response.usage.input_tokens > 0
