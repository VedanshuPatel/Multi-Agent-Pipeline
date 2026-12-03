"""Composition root: the one place that turns ``Settings`` into concrete objects.

Swapping a provider, data source or trace exporter is a change here only. Nothing else in the
package constructs adapters or SDK clients.
"""

from underwriting.config import Settings
from underwriting.llm import FallbackLLM
from underwriting.openai_adapter import ChatCompletionsAdapter, ResponsesAdapter, openai_client
from underwriting.repositories import JsonApplications, JsonDriverRecords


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
