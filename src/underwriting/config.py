"""Typed, validated configuration from environment variables (and `.env`), with defaults in code.

Each setting is read from the environment variable of the same name in upper case, e.g.
``primary_temperature`` from PRIMARY_TEMPERATURE. Empty values count as unset.

Business rules (knockout window, risk bands, required fields), prompts and prices are not
configuration: they live in code, where changes go through review and tests.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

import pydantic

OVH_AI_ENDPOINTS = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Settings(pydantic.BaseModel):
    """Everything that may differ between environments. Loaded once, then read-only."""

    model_config = pydantic.ConfigDict(frozen=True)

    # Primary LLM: Azure OpenAI. Endpoint and key are required.
    azure_openai_endpoint: str
    azure_openai_api_key: pydantic.SecretStr
    azure_openai_deployment: str = "gpt-6-astra"
    # Unset means the provider default; reasoning models may reject an explicit temperature.
    primary_temperature: float | None = pydantic.Field(default=None, ge=0, le=2)
    primary_reasoning_effort: ReasoningEffort | None = None
    primary_max_output_tokens: int = pydantic.Field(default=8000, gt=0)

    # Fallback LLM: keyless OVHcloud AI Endpoints.
    fallback_base_url: str = OVH_AI_ENDPOINTS
    fallback_model: str = "Mistral-Small-3.2-24B-Instruct-2506"
    fallback_temperature: float = pydantic.Field(default=0.0, ge=0, le=2)
    fallback_max_output_tokens: int = pydantic.Field(default=2000, gt=0)

    # Resilience.
    llm_request_timeout_s: float = pydantic.Field(default=60.0, gt=0)
    retry_max_attempts: int = pydantic.Field(default=3, ge=1)
    retry_base_delay_s: float = pydantic.Field(default=1.0, ge=0)

    # Data and tracing.
    driver_records_path: Path = Path("data/driver_records.json")
    applications_path: Path = Path("data/applications.json")
    phoenix_collector_endpoint: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Self:
        """Read each setting from its environment variable and validate it.

        Fails fast with a message that names missing variables but never prints values.
        """
        fields = cls.model_fields
        values = {name: environ[name.upper()] for name in fields if environ.get(name.upper())}
        missing = [
            name.upper()
            for name, field in fields.items()
            if field.is_required() and name not in values
        ]
        if missing:
            raise ValueError(
                f"Missing environment variables: {', '.join(missing)} (see .env.example)"
            )
        return cls.model_validate(values)
