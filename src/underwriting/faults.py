"""Fault injection for the SCOPE Part 5 failure simulation.

Nothing in the pipeline imports this module. Only the ``demo-failure`` command and the tests
pass it in place of a real LLM, so the failure is injected, never patched in.
"""

import sys

import pydantic

from underwriting.errors import TransientLLMError
from underwriting.llm import LLM, FallbackLLM, LLMResponse

FAILURE_MODES = ("recover", "fallback", "exhaust")
_EVERY_CALL = sys.maxsize


class TimeoutInjectingLLM:
    """Wraps an LLM so that its first ``fail_first`` calls time out.

    Each injected failure raises ``TransientLLMError``, the same error the gateway raises for a
    real timeout, so retry and escalation logic can't tell them apart. Later calls go to
    ``inner``.
    """

    def __init__(self, inner: LLM, fail_first: int) -> None:
        if fail_first < 0:
            raise ValueError("fail_first must be 0 or more")
        self._inner = inner
        self._failures_left = fail_first

    def __call__(
        self, *, instructions: str, prompt: str, schema: type[pydantic.BaseModel]
    ) -> LLMResponse:
        if self._failures_left > 0:
            self._failures_left -= 1
            raise TransientLLMError("simulated timeout")
        return self._inner(instructions=instructions, prompt=prompt, schema=schema)


def faulty_llm(mode: str, llm: FallbackLLM) -> LLM:
    """The LLM the failing step uses in one ``demo-failure`` mode, built from the real one.

    - ``recover``: the first attempt times out for Azure and OVH together; the retry succeeds.
    - ``fallback``: Azure times out on every call; OVH answers within the same attempt.
    - ``exhaust``: every attempt times out; the case escalates to a human underwriter.
    """
    if mode == "recover":
        return TimeoutInjectingLLM(llm, fail_first=1)
    if mode == "fallback":
        return FallbackLLM(TimeoutInjectingLLM(llm.primary, fail_first=_EVERY_CALL), llm.fallback)
    if mode == "exhaust":
        return TimeoutInjectingLLM(llm, fail_first=_EVERY_CALL)
    raise ValueError(f"unknown failure mode {mode!r}: use one of {', '.join(FAILURE_MODES)}")
