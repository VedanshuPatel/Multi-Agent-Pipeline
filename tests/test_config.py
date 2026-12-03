from pathlib import Path

import pydantic
import pytest

from underwriting.config import Settings

REQUIRED_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://example.test/openai/v1",
    "AZURE_OPENAI_API_KEY": "test-key",
}
DEFAULTS = [
    ("azure_openai_deployment", "gpt-6-astra"),
    ("primary_temperature", None),
    ("primary_reasoning_effort", None),
    ("primary_max_output_tokens", 8000),
    ("fallback_base_url", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"),
    ("fallback_model", "Mistral-Small-3.2-24B-Instruct-2506"),
    ("fallback_temperature", 0.0),
    ("fallback_max_output_tokens", 2000),
    ("llm_request_timeout_s", 60.0),
    ("retry_max_attempts", 3),
    ("retry_base_delay_s", 1.0),
    ("driver_records_path", Path("data/driver_records.json")),
    ("applications_path", Path("data/applications.json")),
    ("phoenix_collector_endpoint", None),
]
OVERRIDES = [
    ("PRIMARY_TEMPERATURE", "0.2", "primary_temperature", 0.2),
    ("PRIMARY_REASONING_EFFORT", "low", "primary_reasoning_effort", "low"),
    ("FALLBACK_MODEL", "Qwen3.5-9B", "fallback_model", "Qwen3.5-9B"),
    ("RETRY_MAX_ATTEMPTS", "5", "retry_max_attempts", 5),
    (
        "DRIVER_RECORDS_PATH",
        "fixtures/records.json",
        "driver_records_path",
        Path("fixtures/records.json"),
    ),
]
INVALID = [
    ("PRIMARY_TEMPERATURE", "3"),
    ("PRIMARY_TEMPERATURE", "hot"),
    ("PRIMARY_REASONING_EFFORT", "extreme"),
    ("PRIMARY_MAX_OUTPUT_TOKENS", "0"),
    ("LLM_REQUEST_TIMEOUT_S", "0"),
    ("RETRY_MAX_ATTEMPTS", "0"),
    ("RETRY_BASE_DELAY_S", "-1"),
]


def _settings(**env):
    return Settings.from_env(REQUIRED_ENV | env)


# ---------- required values ----------
def test_settings_from_env_reads_azure_endpoint():
    assert _settings().azure_openai_endpoint == "https://example.test/openai/v1"


def test_settings_from_env_reads_api_key_as_secret():
    assert _settings().azure_openai_api_key.get_secret_value() == "test-key"


def test_settings_from_env_missing_required_variable_raises_value_error_naming_it():
    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
        Settings.from_env({"AZURE_OPENAI_ENDPOINT": "https://example.test/openai/v1"})


def test_settings_repr_hides_api_key():
    assert "test-key" not in repr(_settings())


# ---------- defaults and overrides ----------
@pytest.mark.parametrize(("field", "expected"), DEFAULTS, ids=[field for field, _ in DEFAULTS])
def test_settings_unset_variable_uses_default(field, expected):
    assert getattr(_settings(), field) == expected


@pytest.mark.parametrize(
    ("variable", "value", "field", "expected"), OVERRIDES, ids=[o[0] for o in OVERRIDES]
)
def test_settings_variable_overrides_default(variable, value, field, expected):
    assert getattr(_settings(**{variable: value}), field) == expected


def test_settings_empty_variable_counts_as_unset():
    # .env.example ships optional variables empty; empty must mean "use the default".
    assert _settings(PRIMARY_TEMPERATURE="").primary_temperature is None


# ---------- validation ----------
@pytest.mark.parametrize(("variable", "value"), INVALID, ids=[f"{v}={x}" for v, x in INVALID])
def test_settings_invalid_value_raises_value_error(variable, value):
    with pytest.raises(ValueError):
        _settings(**{variable: value})


def test_settings_cannot_be_changed_after_loading():
    settings = _settings()

    with pytest.raises(pydantic.ValidationError):
        settings.retry_max_attempts = 9
