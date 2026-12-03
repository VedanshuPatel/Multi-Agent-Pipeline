import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pydantic
import pytest

from underwriting import tracing
from underwriting.bootstrap import (
    build_applications,
    build_driver_records,
    build_llm,
    build_retry_policy,
    build_tracer_provider,
)
from underwriting.config import OVH_AI_ENDPOINTS, Settings
from underwriting.llm import FallbackLLM
from underwriting.openai_adapter import ChatCompletionsAdapter, ResponsesAdapter
from underwriting.retry import RetryPolicy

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


# ---------- repositories ----------
def _settings_with_file(tmp_path, variable, content):
    path = tmp_path / "data.json"
    path.write_text(json.dumps(content))
    return Settings.from_env(ENV | {variable: str(path)})


def test_build_driver_records_reads_configured_file(tmp_path):
    record = {"license_status": "valid", "violations": [], "claims": [], "vehicle": None}
    settings = _settings_with_file(tmp_path, "DRIVER_RECORDS_PATH", {"D1234567": record})

    assert build_driver_records(settings).find("D1234567") == record


def test_build_applications_reads_configured_file(tmp_path):
    application = {"case_id": "APP-T01"}
    content = [{"expected_decision": "approve", "application": application}]
    settings = _settings_with_file(tmp_path, "APPLICATIONS_PATH", content)

    assert build_applications(settings).list() == [application]


# ---------- retry policy ----------
def test_build_retry_policy_uses_configured_attempts_and_base_delay():
    settings = Settings.from_env(ENV | {"RETRY_MAX_ATTEMPTS": "5", "RETRY_BASE_DELAY_S": "0.5"})

    assert build_retry_policy(settings) == RetryPolicy(max_attempts=5, base_delay_s=0.5)


# ---------- tracing ----------
class _FakeCollector(BaseHTTPRequestHandler):
    """A stand-in for Phoenix's trace collector: accepts OTLP posts and remembers their paths."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.paths.append(self.path)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass  # keep test output quiet


@pytest.fixture
def phoenix():
    server = HTTPServer(("127.0.0.1", 0), _FakeCollector)
    server.paths = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def tracer_provider():
    """Builds tracer providers from env values and shuts each one down after the test."""
    providers = []

    def build(env=ENV, stream=None):
        provider = build_tracer_provider(Settings.from_env(env), stream or io.StringIO())
        providers.append(provider)
        return provider

    yield build
    for provider in providers:
        provider.shutdown()


def _end_case(provider):
    root = provider.get_tracer("test").start_span(
        "underwriting_case", attributes={tracing.CASE_ID: "APP-T01"}
    )
    root.end()


def test_build_tracer_provider_prints_each_case_to_given_stream(tracer_provider):
    stream = io.StringIO()
    provider = tracer_provider(stream=stream)

    _end_case(provider)

    assert stream.getvalue().startswith("case APP-T01")


def test_build_tracer_provider_with_phoenix_endpoint_sends_spans_there(tracer_provider, phoenix):
    endpoint = f"http://127.0.0.1:{phoenix.server_port}/v1/traces"
    provider = tracer_provider(ENV | {"PHOENIX_COLLECTOR_ENDPOINT": endpoint})

    _end_case(provider)
    provider.force_flush()

    assert phoenix.paths == ["/v1/traces"]


RESOURCE_ATTRIBUTES = [
    pytest.param("service.name", "underwriting", id="service"),
    pytest.param("openinference.project.name", "underwriting", id="phoenix-project"),
]


@pytest.mark.parametrize(("attribute", "expected"), RESOURCE_ATTRIBUTES)
def test_build_tracer_provider_names_the_service(tracer_provider, attribute, expected):
    assert tracer_provider().resource.attributes[attribute] == expected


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
