import contextlib

import pydantic
import pytest

from underwriting.errors import TransientLLMError
from underwriting.faults import FAILURE_MODES, TimeoutInjectingLLM, faulty_llm
from underwriting.llm import FallbackLLM, LLMResponse, Usage

INNER_ANSWER = "answer from the inner llm"
USAGE = Usage(input_tokens=10, cached_input_tokens=0, cache_write_input_tokens=0, output_tokens=5)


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


# ---------- faulty_llm: the risk step's LLM in each demo-failure mode ----------
class _Answer(pydantic.BaseModel):
    city: str


def _answering(model):
    def llm(**kwargs):
        return LLMResponse(output=_Answer(city="Paris"), usage=USAGE, model=model)

    return llm


def _azure_then_ovh():
    return FallbackLLM(_answering("azure-model"), _answering("ovh-model"))


def _failed_calls(llm, calls):
    failed = 0
    for _ in range(calls):
        try:
            _call(llm)
        except TransientLLMError:
            failed += 1
    return failed


def test_failure_modes_are_recover_fallback_and_exhaust():
    assert FAILURE_MODES == ("recover", "fallback", "exhaust")


def test_faulty_llm_recover_fails_once_then_answers():
    assert _failed_calls(faulty_llm("recover", _azure_then_ovh()), calls=3) == 1


def test_faulty_llm_recover_answers_from_primary_after_its_failure():
    llm = faulty_llm("recover", _azure_then_ovh())
    with contextlib.suppress(TransientLLMError):
        _call(llm)  # the one injected timeout, for Azure and OVH together

    assert _call(llm).model == "azure-model"


def test_faulty_llm_fallback_answers_from_fallback_model():
    assert _call(faulty_llm("fallback", _azure_then_ovh())).model == "ovh-model"


def test_faulty_llm_fallback_records_primary_timeout():
    answer = _call(faulty_llm("fallback", _azure_then_ovh()))

    assert answer.fallback_error == "TransientLLMError: simulated timeout"


def test_faulty_llm_exhaust_fails_every_call():
    assert _failed_calls(faulty_llm("exhaust", _azure_then_ovh()), calls=10) == 10


def test_faulty_llm_unknown_mode_raises_value_error():
    with pytest.raises(ValueError, match="recover, fallback, exhaust"):
        faulty_llm("explode", _azure_then_ovh())
