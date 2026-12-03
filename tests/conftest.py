"""Shared test setup.

- Loads `.env` (if present) so slow tests can reach the real LLMs.
- Skips every test marked `eval` (a live LLM call, to Azure or the OVHcloud fallback) when
  AZURE_OPENAI_API_KEY is not set, with a reason that `pytest -rs` prints. CI sets no key, so
  it never calls an LLM and its slow stage reports skips.

Fixtures:
- `fake_llm`: the FakeLLM class. `fake_llm(output, ...)` builds a stub LLM that answers each
  call with the given output matching the requested schema, and records every call.
- `exploding_llm`: an LLM that fails the test if it is ever called.
- `fake_driver_records`: the FakeDriverRecords class. `fake_driver_records({license: record})`
  builds a DriverRecordRepository over a dict that remembers every license looked up.
- `spans`: starts the test with no recorded spans; `spans()` returns the spans finished so far.
  Spans stay in memory: the test tracer provider has no other exporter.
- `real_llm`: the real LLM (Azure primary + OVHcloud fallback) from `bootstrap`, slow tests only.
- `applications`: the mock applications in `data/`, by case ID, read through the repository.
- `driver_records`: the mock driver records in `data/`, as a `DriverRecordRepository`.
"""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from underwriting.bootstrap import build_llm
from underwriting.config import Settings
from underwriting.llm import LLMResponse, Usage
from underwriting.repositories import JsonApplications, JsonDriverRecords

load_dotenv()

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FAKE_USAGE = Usage(
    input_tokens=100, cached_input_tokens=0, cache_write_input_tokens=0, output_tokens=50
)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        return
    skip_live = pytest.mark.skip(reason="AZURE_OPENAI_API_KEY not set: live LLM test")
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip_live)


class FakeLLM:
    """Stub and spy: returns the given output whose type is the requested schema."""

    def __init__(self, *outputs):
        self.calls = []
        self._outputs = {type(output): output for output in outputs}

    def __call__(self, *, instructions, prompt, schema):
        self.calls.append({"instructions": instructions, "prompt": prompt, "schema": schema})
        return LLMResponse(output=self._outputs[schema], usage=FAKE_USAGE, model="fake-model")


def _exploding_llm(**kwargs):
    raise AssertionError("the LLM must not be called in this situation")


class FakeDriverRecords:
    """Stub and spy: a DriverRecordRepository over a dict that remembers every lookup."""

    def __init__(self, records):
        self.looked_up = []
        self._records = records

    def find(self, license_number):
        self.looked_up.append(license_number)
        return self._records.get(license_number)


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture
def exploding_llm():
    return _exploding_llm


@pytest.fixture
def fake_driver_records():
    return FakeDriverRecords


@pytest.fixture(scope="session")
def span_exporter():
    # OpenTelemetry allows one global tracer provider per process, so it is set once per session.
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def spans(span_exporter):
    span_exporter.clear()
    return span_exporter.get_finished_spans


@pytest.fixture(scope="session")
def real_llm():
    return build_llm(Settings.from_env(os.environ))


@pytest.fixture(scope="session")
def applications():
    listed = JsonApplications(DATA_DIR / "applications.json").list()
    return {application["case_id"]: application for application in listed}


@pytest.fixture(scope="session")
def driver_records():
    return JsonDriverRecords(DATA_DIR / "driver_records.json")
