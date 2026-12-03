"""Composition root: the one place that turns ``Settings`` into concrete objects.

Swapping a provider, data source or trace exporter is a change here only. Nothing else in the
package constructs adapters or SDK clients.
"""

import sys
from typing import TextIO

from openinference.semconv.resource import ResourceAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

from underwriting.config import Settings
from underwriting.llm import FallbackLLM
from underwriting.openai_adapter import ChatCompletionsAdapter, ResponsesAdapter, openai_client
from underwriting.repositories import JsonApplications, JsonDriverRecords
from underwriting.retry import RetryPolicy
from underwriting.tracing import TerminalTraceExporter

SERVICE_NAME = "underwriting"


def build_llm(settings: Settings) -> FallbackLLM:
    """Azure GPT-6 Astra as the primary, with the keyless OVHcloud model as the fallback that
    answers within the same attempt whenever the primary fails."""
    timeout_s = settings.llm_request_timeout_s
    primary = ResponsesAdapter(
        openai_client(
            settings.azure_openai_endpoint,
            settings.azure_openai_api_key.get_secret_value(),
            timeout_s,
        ),
        settings.azure_openai_deployment,
        temperature=settings.primary_temperature,
        max_output_tokens=settings.primary_max_output_tokens,
        reasoning_effort=settings.primary_reasoning_effort,
    )
    fallback = ChatCompletionsAdapter(
        openai_client(settings.fallback_base_url, None, timeout_s),
        settings.fallback_model,
        temperature=settings.fallback_temperature,
        max_output_tokens=settings.fallback_max_output_tokens,
        anonymous=True,
    )
    return FallbackLLM(primary, fallback)


def build_driver_records(settings: Settings) -> JsonDriverRecords:
    return JsonDriverRecords(settings.driver_records_path)


def build_applications(settings: Settings) -> JsonApplications:
    return JsonApplications(settings.applications_path)


def build_retry_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=settings.retry_max_attempts, base_delay_s=settings.retry_base_delay_s
    )


def build_tracer_provider(settings: Settings, stream: TextIO = sys.stdout) -> TracerProvider:
    """Where spans go: every case is printed to ``stream`` as it finishes and, when
    PHOENIX_COLLECTOR_ENDPOINT is set, also sent to Phoenix.

    The caller registers it with ``opentelemetry.trace.set_tracer_provider`` and shuts it down
    on exit, which sends any spans still queued for Phoenix.
    """
    resource = Resource.create(
        {"service.name": SERVICE_NAME, ResourceAttributes.PROJECT_NAME: SERVICE_NAME}
    )
    provider = TracerProvider(resource=resource)
    # Synchronous, so each case prints the moment it finishes.
    provider.add_span_processor(SimpleSpanProcessor(TerminalTraceExporter(stream)))
    if settings.phoenix_collector_endpoint:
        # Batched in the background, so a slow or absent Phoenix never slows the pipeline.
        exporter = OTLPSpanExporter(endpoint=settings.phoenix_collector_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider
