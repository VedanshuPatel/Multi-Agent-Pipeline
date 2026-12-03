import contextlib

import pydantic
import pytest

from underwriting.errors import TransientLLMError
from underwriting.faults import TimeoutInjectingLLM

INNER_ANSWER = "answer from the inner llm"


def _inner_llm(**kwargs):
    return INNER_ANSWER


def _call(llm):
    return llm(instructions="Be brief.", prompt="Capital of France?", schema=pydantic.BaseModel)


# ---------- TimeoutInjectingLLM ----------
def test_timeout_injecting_llm_raises_timeout_on_first_call():
    with pytest.raises(TransientLLMError, match="simulated timeout"):
        _call(TimeoutInjectingLLM(_inner_llm, fail_first=1))


def test_timeout_injecting_llm_delegates_after_failures():
    llm = TimeoutInjectingLLM(_inner_llm, fail_first=1)
    with contextlib.suppress(TransientLLMError):
        _call(llm)  # the one injected timeout

    answer = _call(llm)

    assert answer == INNER_ANSWER


def test_timeout_injecting_llm_zero_failures_delegates_immediately():
    assert _call(TimeoutInjectingLLM(_inner_llm, fail_first=0)) == INNER_ANSWER


def test_timeout_injecting_llm_negative_failures_raises_value_error():
    with pytest.raises(ValueError):
        TimeoutInjectingLLM(_inner_llm, fail_first=-1)
