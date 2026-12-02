"""Gateway to Azure OpenAI's Responses API.

This is the only module that imports ``openai``. It turns each response into an
``LLMResponse`` (token usage taken from the API, never estimated) and turns SDK errors into
domain errors, so agents and retry logic never depend on the SDK.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import openai
import pydantic

REQUEST_TIMEOUT_S = 60.0
ENV_VARS = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")
# Worth retrying. APIConnectionError also covers APITimeoutError.
_TRANSIENT_SDK_ERRORS = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


class LLMError(Exception):
    """An LLM call failed in a way that retrying will not fix (e.g. bad credentials)."""


class TransientLLMError(LLMError):
    """Timeout, connection failure, rate limit or server error: worth retrying."""


class InvalidLLMResponse(LLMError):
    """The model answered, but the answer is missing, malformed or breaks the contract.

    Worth retrying: a fresh sample usually comes back well-formed.
    """


@dataclass(frozen=True)
class Usage:
    """Token counts the API reported for one call."""

    input_tokens: int
    cached_input_tokens: int
    cache_write_input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMResponse:
    """One model answer: the parsed output, its token usage and the model that produced it."""

    output: pydantic.BaseModel
    usage: Usage
    model: str


class LLM(Protocol):
    """What every agent depends on: instructions + prompt in, a schema-shaped answer out."""

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse: ...


class OpenAIResponsesLLM:
    """Calls one Azure OpenAI deployment through ``client.responses.parse``."""

    def __init__(self, client: openai.OpenAI, deployment: str) -> None:
        self.client = client
        self.deployment = deployment

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        try:
            response = self.client.responses.parse(
                model=self.deployment,
                instructions=instructions,
                input=prompt,
                text_format=schema,
                store=False,
            )
        except _TRANSIENT_SDK_ERRORS as exc:
            raise TransientLLMError(f"{type(exc).__name__}: {exc}") from exc
        except pydantic.ValidationError as exc:
            raise InvalidLLMResponse(f"output does not match {schema.__name__}: {exc}") from exc
        except openai.OpenAIError as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if response.output_parsed is None:
            raise InvalidLLMResponse("response carried no parsed output")
        if response.usage is None:
            raise InvalidLLMResponse("response carried no token usage")
        details = response.usage.input_tokens_details
        usage = Usage(
            input_tokens=response.usage.input_tokens,
            cached_input_tokens=details.cached_tokens,
            cache_write_input_tokens=details.cache_write_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return LLMResponse(output=response.output_parsed, usage=usage, model=response.model)


def llm_from_env(environ: Mapping[str, str]) -> OpenAIResponsesLLM:
    """Build the real LLM from the AZURE_OPENAI_* variables.

    The SDK's own retries are off, so every attempt goes through our retry logic and shows up
    in the trace. Errors name missing variables but never print their values.
    """
    missing = [name for name in ENV_VARS if not environ.get(name)]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
    client = openai.OpenAI(
        base_url=environ["AZURE_OPENAI_ENDPOINT"],
        api_key=environ["AZURE_OPENAI_API_KEY"],
        timeout=REQUEST_TIMEOUT_S,
        max_retries=0,
    )
    return OpenAIResponsesLLM(client, environ["AZURE_OPENAI_DEPLOYMENT"])
