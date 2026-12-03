"""The LLM interface every agent depends on (the "port"), plus provider-neutral decorators.

Agents only ever see ``LLM``. Concrete providers plug in through adapters (see
``openai_adapter.py``), and decorators such as ``FallbackLLM`` wrap any ``LLM`` while keeping
the same interface. Nothing here imports a provider SDK.
"""

from dataclasses import dataclass, replace
from typing import Protocol

import pydantic

from underwriting import tracing
from underwriting.errors import LLMError


@dataclass(frozen=True)
class Usage:
    """Token counts the API reported for one call."""

    input_tokens: int
    cached_input_tokens: int
    cache_write_input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMResponse:
    """One model answer: the parsed output, its token usage and the model that produced it.

    ``fallback_error`` is set when the primary model failed and a fallback answered instead.
    """

    output: pydantic.BaseModel
    usage: Usage
    model: str
    fallback_error: str | None = None


class LLM(Protocol):
    """What every agent depends on: instructions + prompt in, a schema-shaped answer out."""

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse: ...


class FallbackLLM:
    """Asks ``primary``; if it fails with any ``LLMError``, asks ``fallback`` instead.

    The answer records why the primary failed, and so does a ``fallback`` event on the running
    step's span. If the fallback fails too, its error type is raised, with both failures in the
    message, so retry-then-escalate still applies.
    """

    def __init__(self, primary: LLM, fallback: LLM) -> None:
        self.primary = primary
        self.fallback = fallback

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        request = {"instructions": instructions, "prompt": prompt, "schema": schema}
        try:
            return self.primary(**request)
        except LLMError as primary_error:
            tracing.add_event(
                "fallback", f"primary failed ({_describe(primary_error)}); asking the fallback"
            )
            try:
                response = self.fallback(**request)
            except LLMError as fallback_error:
                raise type(fallback_error)(
                    f"primary failed ({_describe(primary_error)}); "
                    f"fallback failed ({_describe(fallback_error)})"
                ) from fallback_error
            return replace(response, fallback_error=_describe(primary_error))


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
