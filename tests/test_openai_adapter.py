import json
from types import SimpleNamespace

import httpx2
import openai
import pydantic
import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import StatusCode

from underwriting import prompts
from underwriting.errors import InvalidLLMResponse, LLMError, TransientLLMError
from underwriting.openai_adapter import (
    ANONYMOUS_API_KEY,
    NO_AUTH_HEADER,
    ChatCompletionsAdapter,
    ResponsesAdapter,
    openai_client,
)

DEPLOYMENT = "gpt-6-astra"
FALLBACK_MODEL = "Mistral-Small-3.2-24B-Instruct-2506"
INSTRUCTIONS = "Answer with the capital city only."
PROMPT = "What is the capital of France?"
ENDPOINT = "https://example.test/openai/v1"
REQUEST = httpx2.Request("POST", f"{ENDPOINT}/responses")


class _Answer(pydantic.BaseModel):
    city: str


ANSWER = _Answer(city="Paris")
SCHEMA_ERROR = pydantic.ValidationError.from_exception_data("_Answer", [])


def _status_error(error_class, status):
    return error_class("simulated", response=httpx2.Response(status, request=REQUEST), body=None)


SDK_TRANSIENT_ERRORS = [
    pytest.param(openai.APITimeoutError(request=REQUEST), id="timeout"),
    pytest.param(openai.APIConnectionError(request=REQUEST), id="connection"),
    pytest.param(_status_error(openai.RateLimitError, 429), id="rate-limit-429"),
    pytest.param(_status_error(openai.InternalServerError, 500), id="server-error-500"),
]
AUTH_ERROR = _status_error(openai.AuthenticationError, 401)


# Fakes shaped like the SDK objects: only the fields the adapters read.
def _responses_usage(input_tokens=120, cached_tokens=0, cache_write_tokens=0, output_tokens=40):
    details = SimpleNamespace(cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens)
    return SimpleNamespace(
        input_tokens=input_tokens, input_tokens_details=details, output_tokens=output_tokens
    )


DEFAULT_RESPONSES_USAGE = _responses_usage()


def _response(output_parsed=ANSWER, usage=DEFAULT_RESPONSES_USAGE, model=DEPLOYMENT):
    return SimpleNamespace(output_parsed=output_parsed, usage=usage, model=model)


def _chat_usage(prompt_tokens=19, completion_tokens=15, details=None):
    # OVHcloud reports no prompt_tokens_details, so None is the default.
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=details,
    )


DEFAULT_CHAT_USAGE = _chat_usage()


def _completion(parsed=ANSWER, usage=DEFAULT_CHAT_USAGE, model=FALLBACK_MODEL):
    choices = [] if parsed is None else [SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
    return SimpleNamespace(choices=choices, usage=usage, model=model)


class _FakeClient:
    """Stands in for openai.OpenAI: records parse() calls on both APIs, then returns or raises."""

    def __init__(self, result, error=None):
        self.calls = []
        self.result = result
        self.error = error
        self.responses = SimpleNamespace(parse=self.parse)
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def _azure(result=None, error=None, **options):
    return ResponsesAdapter(_FakeClient(result or _response(), error), DEPLOYMENT, **options)


def _ovh(result=None, error=None, **options):
    return ChatCompletionsAdapter(
        _FakeClient(result or _completion(), error), FALLBACK_MODEL, **options
    )


def _ask(adapter):
    return adapter(instructions=INSTRUCTIONS, prompt=PROMPT, schema=_Answer)


def _sent(adapter):
    _ask(adapter)
    return adapter.client.calls[0]


# ---------- ResponsesAdapter: request and parsed output ----------
def test_responses_adapter_returns_parsed_output():
    assert _ask(_azure()).output == ANSWER


def test_responses_adapter_reports_model_named_in_response():
    assert _ask(_azure(_response(model="gpt-6-astra-2026-09-22"))).model == "gpt-6-astra-2026-09-22"


def test_responses_adapter_sends_deployment_name_as_model():
    assert _sent(_azure())["model"] == DEPLOYMENT


def test_responses_adapter_sends_instructions():
    assert _sent(_azure())["instructions"] == INSTRUCTIONS


def test_responses_adapter_sends_prompt_as_input():
    assert _sent(_azure())["input"] == PROMPT


def test_responses_adapter_requests_output_in_given_schema():
    assert _sent(_azure())["text_format"] is _Answer


def test_responses_adapter_disables_server_side_storage():
    assert _sent(_azure())["store"] is False


RESPONSES_OPTIONS = [
    pytest.param({"temperature": 0.2}, "temperature", 0.2, id="temperature"),
    pytest.param({"max_output_tokens": 8000}, "max_output_tokens", 8000, id="max-output-tokens"),
    pytest.param(
        {"reasoning_effort": "low"}, "reasoning", {"effort": "low"}, id="reasoning-effort"
    ),
]


@pytest.mark.parametrize(("options", "key", "expected"), RESPONSES_OPTIONS)
def test_responses_adapter_sends_generation_parameter_when_set(options, key, expected):
    assert _sent(_azure(**options))[key] == expected


@pytest.mark.parametrize("key", ["temperature", "max_output_tokens", "reasoning"])
def test_responses_adapter_leaves_generation_parameter_unset_by_default(key):
    # Unset means the provider default; reasoning models may reject an explicit temperature.
    assert key not in _sent(_azure())


# ---------- ResponsesAdapter: token usage (from the API, never estimated) ----------
def _responses_usage_of(usage):
    return _ask(_azure(_response(usage=usage))).usage


def test_responses_adapter_reads_input_tokens():
    assert _responses_usage_of(_responses_usage(input_tokens=1412)).input_tokens == 1412


def test_responses_adapter_reads_cached_input_tokens():
    assert _responses_usage_of(_responses_usage(cached_tokens=256)).cached_input_tokens == 256


def test_responses_adapter_reads_cache_write_tokens():
    usage = _responses_usage(cache_write_tokens=1024)

    assert _responses_usage_of(usage).cache_write_input_tokens == 1024


def test_responses_adapter_reads_output_tokens():
    assert _responses_usage_of(_responses_usage(output_tokens=388)).output_tokens == 388


def test_responses_adapter_missing_usage_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _responses_usage_of(None)


# ---------- ResponsesAdapter: SDK errors become domain errors ----------
@pytest.mark.parametrize("sdk_error", SDK_TRANSIENT_ERRORS)
def test_responses_adapter_transient_sdk_error_raises_transient_llm_error(sdk_error):
    with pytest.raises(TransientLLMError):
        _ask(_azure(error=sdk_error))


def test_responses_adapter_schema_validation_failure_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _ask(_azure(error=SCHEMA_ERROR))


def test_responses_adapter_missing_parsed_output_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _ask(_azure(_response(output_parsed=None)))


def test_responses_adapter_authentication_error_raises_non_retryable_llm_error():
    # Exactly LLMError, not one of its retryable subclasses, so it is never retried.
    with pytest.raises(LLMError, check=lambda error: type(error) is LLMError):
        _ask(_azure(error=AUTH_ERROR))


# ---------- ChatCompletionsAdapter: request and parsed output ----------
def test_chat_adapter_returns_parsed_output():
    assert _ask(_ovh()).output == ANSWER


def test_chat_adapter_reports_model_named_in_response():
    assert _ask(_ovh(_completion(model="mistral-small-3.2"))).model == "mistral-small-3.2"


def test_chat_adapter_sends_model_name():
    assert _sent(_ovh())["model"] == FALLBACK_MODEL


def test_chat_adapter_sends_instructions_then_prompt_as_messages():
    assert _sent(_ovh())["messages"] == [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": PROMPT},
    ]


def test_chat_adapter_requests_output_in_given_schema():
    assert _sent(_ovh())["response_format"] is _Answer


def test_chat_adapter_anonymous_omits_authorization_header():
    assert _sent(_ovh(anonymous=True))["extra_headers"] == NO_AUTH_HEADER


def test_chat_adapter_with_credentials_sends_no_extra_headers():
    assert "extra_headers" not in _sent(_ovh())


CHAT_OPTIONS = [
    pytest.param({"temperature": 0.0}, "temperature", 0.0, id="temperature"),
    pytest.param({"max_output_tokens": 2000}, "max_tokens", 2000, id="max-output-tokens"),
]


@pytest.mark.parametrize(("options", "key", "expected"), CHAT_OPTIONS)
def test_chat_adapter_sends_generation_parameter_when_set(options, key, expected):
    assert _sent(_ovh(**options))[key] == expected


@pytest.mark.parametrize("key", ["temperature", "max_tokens"])
def test_chat_adapter_leaves_generation_parameter_unset_by_default(key):
    assert key not in _sent(_ovh())


# ---------- ChatCompletionsAdapter: token usage ----------
def _chat_usage_of(usage):
    return _ask(_ovh(_completion(usage=usage))).usage


def test_chat_adapter_reads_prompt_tokens_as_input_tokens():
    assert _chat_usage_of(_chat_usage(prompt_tokens=19)).input_tokens == 19


def test_chat_adapter_reads_completion_tokens_as_output_tokens():
    assert _chat_usage_of(_chat_usage(completion_tokens=15)).output_tokens == 15


def test_chat_adapter_reads_cached_tokens_when_reported():
    details = SimpleNamespace(cached_tokens=64, cache_write_tokens=None)

    assert _chat_usage_of(_chat_usage(details=details)).cached_input_tokens == 64


def test_chat_adapter_reads_cache_write_tokens_when_reported():
    details = SimpleNamespace(cached_tokens=None, cache_write_tokens=128)

    assert _chat_usage_of(_chat_usage(details=details)).cache_write_input_tokens == 128


def test_chat_adapter_missing_token_details_count_as_zero_cached():
    assert _chat_usage_of(_chat_usage(details=None)).cached_input_tokens == 0


def test_chat_adapter_missing_usage_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _chat_usage_of(None)


def test_chat_adapter_missing_parsed_output_raises_invalid_llm_response():
    with pytest.raises(InvalidLLMResponse):
        _ask(_ovh(_completion(parsed=None)))


# ---------- ChatCompletionsAdapter: SDK errors become domain errors ----------
@pytest.mark.parametrize("sdk_error", SDK_TRANSIENT_ERRORS)
def test_chat_adapter_transient_sdk_error_raises_transient_llm_error(sdk_error):
    with pytest.raises(TransientLLMError):
        _ask(_ovh(error=sdk_error))


def test_chat_adapter_authentication_error_raises_non_retryable_llm_error():
    with pytest.raises(LLMError, check=lambda error: type(error) is LLMError):
        _ask(_ovh(error=AUTH_ERROR))


# ---------- both adapters: one LLM span per call ----------
ADAPTERS = [pytest.param(_azure, id="responses"), pytest.param(_ovh, id="chat")]
REQUESTED_MODELS = [
    pytest.param(_azure, DEPLOYMENT, id="responses"),
    pytest.param(_ovh, FALLBACK_MODEL, id="chat"),
]


def _llm_span(spans):
    (span,) = spans()
    return span


def _parameters(spans):
    return json.loads(_llm_span(spans).attributes[SpanAttributes.LLM_INVOCATION_PARAMETERS])


def _fail(adapter):
    with pytest.raises(LLMError):
        _ask(adapter(error=AUTH_ERROR))


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_adapter_call_records_one_llm_span(spans, adapter):
    _ask(adapter())

    assert [span.attributes[SpanAttributes.OPENINFERENCE_SPAN_KIND] for span in spans()] == ["LLM"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_adapter_llm_span_records_tokens_the_api_reported(spans, adapter):
    response = _ask(adapter())

    tokens = _llm_span(spans).attributes[SpanAttributes.LLM_TOKEN_COUNT_PROMPT]

    assert tokens == response.usage.input_tokens


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_adapter_llm_span_records_prompt_version(spans, adapter):
    adapter()(instructions=prompts.INTAKE.instructions, prompt=PROMPT, schema=_Answer)

    version = _llm_span(spans).attributes[SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION]

    assert version == prompts.INTAKE.version


@pytest.mark.parametrize(("adapter", "model"), REQUESTED_MODELS)
def test_adapter_failed_call_records_requested_model(spans, adapter, model):
    _fail(adapter)

    assert _llm_span(spans).attributes[SpanAttributes.LLM_MODEL_NAME] == model


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_adapter_failed_call_marks_llm_span_error(spans, adapter):
    _fail(adapter)

    assert _llm_span(spans).status.status_code is StatusCode.ERROR


def test_responses_adapter_llm_span_records_generation_parameters_sent(spans):
    _ask(_azure(max_output_tokens=8000, reasoning_effort="low"))

    assert _parameters(spans) == {"max_output_tokens": 8000, "reasoning": {"effort": "low"}}


def test_chat_adapter_llm_span_records_generation_parameters_sent(spans):
    _ask(_ovh(temperature=0.0, max_output_tokens=2000))

    assert _parameters(spans) == {"temperature": 0.0, "max_tokens": 2000}


def test_chat_adapter_llm_span_leaves_auth_header_out_of_parameters(spans):
    _ask(_ovh(anonymous=True))

    assert _parameters(spans) == {}


# ---------- openai_client ----------
def test_openai_client_disables_sdk_retries():
    # Our retry logic owns retries, so every attempt shows up in the trace.
    assert openai_client(ENDPOINT, "test-key", timeout_s=60.0).max_retries == 0


def test_openai_client_sets_request_timeout():
    assert openai_client(ENDPOINT, "test-key", timeout_s=45.0).timeout == 45.0


def test_openai_client_uses_base_url():
    assert str(openai_client(ENDPOINT, "test-key", timeout_s=60.0).base_url) == f"{ENDPOINT}/"


def test_openai_client_uses_given_api_key():
    assert openai_client(ENDPOINT, "test-key", timeout_s=60.0).api_key == "test-key"


def test_openai_client_without_key_uses_anonymous_placeholder():
    assert openai_client(ENDPOINT, None, timeout_s=60.0).api_key == ANONYMOUS_API_KEY
