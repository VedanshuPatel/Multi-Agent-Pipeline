"""Adapters from the OpenAI SDK to the ``LLM`` interface; the only module that imports ``openai``.

- ``ResponsesAdapter``: Azure OpenAI through the Responses API (the primary).
- ``ChatCompletionsAdapter``: any OpenAI-compatible Chat Completions endpoint, including
  anonymous ones (the keyless OVHcloud fallback).

Both return an ``LLMResponse`` whose token usage comes from the API (never estimated), and turn
SDK errors into domain errors, so agents and retry logic never depend on the SDK. Each call is
recorded as one LLM span: model, prompt version, generation parameters sent, and tokens.
"""

from collections.abc import Generator
from contextlib import contextmanager

import openai
import pydantic

from underwriting import tracing
from underwriting.errors import InvalidLLMResponse, LLMError, TransientLLMError
from underwriting.llm import LLMResponse, Usage

# Never sent: the SDK refuses to start without a key, and anonymous calls omit the header.
ANONYMOUS_API_KEY = "anonymous"
# The SDK only honours an omitted Authorization header when it is set on each request.
NO_AUTH_HEADER = {"Authorization": openai.omit}
# Worth retrying. APIConnectionError also covers APITimeoutError.
_TRANSIENT_SDK_ERRORS = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


def openai_client(base_url: str, api_key: str | None, timeout_s: float) -> openai.OpenAI:
    """An SDK client with its own retries off, so every attempt goes through our retry logic and
    shows up in the trace. ``api_key=None`` means an anonymous endpoint."""
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key or ANONYMOUS_API_KEY,
        timeout=timeout_s,
        max_retries=0,
    )


class ResponsesAdapter:
    """Calls one Azure OpenAI deployment through ``client.responses.parse``."""

    def __init__(
        self,
        client: openai.OpenAI,
        deployment: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.client = client
        self.deployment = deployment
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        parameters = _set_only(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            reasoning={"effort": self.reasoning_effort} if self.reasoning_effort else None,
        )
        with tracing.llm_span(self.deployment, instructions, parameters) as span:
            answer = self._ask(instructions, prompt, schema, parameters)
            tracing.record_llm_response(span, answer)
        return answer

    def _ask(
        self,
        instructions: str,
        prompt: str,
        schema: type[pydantic.BaseModel],
        parameters: dict[str, object],
    ) -> LLMResponse:
        with _domain_errors(schema):
            response = self.client.responses.parse(
                model=self.deployment,
                instructions=instructions,
                input=prompt,
                text_format=schema,
                store=False,
                **parameters,
            )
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


class ChatCompletionsAdapter:
    """Calls one model on an OpenAI-compatible Chat Completions endpoint.

    With ``anonymous=True`` no credentials are sent, as anonymous endpoints require.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        anonymous: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.anonymous = anonymous

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        parameters = _set_only(temperature=self.temperature, max_tokens=self.max_output_tokens)
        with tracing.llm_span(self.model, instructions, parameters) as span:
            answer = self._ask(instructions, prompt, schema, parameters)
            tracing.record_llm_response(span, answer)
        return answer

    def _ask(
        self,
        instructions: str,
        prompt: str,
        schema: type[pydantic.BaseModel],
        parameters: dict[str, object],
    ) -> LLMResponse:
        # The header is a transport option, so it stays out of the traced generation parameters.
        headers = _set_only(extra_headers=NO_AUTH_HEADER if self.anonymous else None)
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]
        with _domain_errors(schema):
            completion = self.client.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=schema,
                **parameters,
                **headers,
            )
        parsed = completion.choices[0].message.parsed if completion.choices else None
        if parsed is None:
            raise InvalidLLMResponse("response carried no parsed output")
        if completion.usage is None:
            raise InvalidLLMResponse("response carried no token usage")
        details = completion.usage.prompt_tokens_details
        usage = Usage(
            input_tokens=completion.usage.prompt_tokens,
            cached_input_tokens=(details and details.cached_tokens) or 0,
            cache_write_input_tokens=(details and details.cache_write_tokens) or 0,
            output_tokens=completion.usage.completion_tokens,
        )
        return LLMResponse(output=parsed, usage=usage, model=completion.model)


@contextmanager
def _domain_errors(schema: type[pydantic.BaseModel]) -> Generator[None]:
    """Turn SDK exceptions into domain errors, the same way for every adapter."""
    try:
        yield
    except _TRANSIENT_SDK_ERRORS as exc:
        raise TransientLLMError(_describe(exc)) from exc
    except pydantic.ValidationError as exc:
        raise InvalidLLMResponse(f"output does not match {schema.__name__}: {exc}") from exc
    except openai.OpenAIError as exc:
        raise LLMError(_describe(exc)) from exc


def _set_only(**options: object) -> dict[str, object]:
    """Keep only the options that were set, so unset ones fall back to the provider default."""
    return {name: value for name, value in options.items() if value is not None}


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
