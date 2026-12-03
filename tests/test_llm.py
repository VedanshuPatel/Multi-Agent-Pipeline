import pydantic
import pytest
from opentelemetry import trace

from underwriting import tracing
from underwriting.errors import InvalidLLMResponse, LLMError, TransientLLMError
from underwriting.llm import FallbackLLM, LLMResponse, Usage

USAGE = Usage(input_tokens=10, cached_input_tokens=0, cache_write_input_tokens=0, output_tokens=5)


class _Answer(pydantic.BaseModel):
    city: str


PRIMARY_ANSWER = LLMResponse(output=_Answer(city="Paris"), usage=USAGE, model="gpt-6-astra")
FALLBACK_ANSWER = LLMResponse(output=_Answer(city="Paris"), usage=USAGE, model="gpt-6-sol")
PRIMARY_ERRORS = [
    pytest.param(TransientLLMError("Request timed out."), id="transient"),
    pytest.param(InvalidLLMResponse("output is not valid JSON"), id="invalid-response"),
    pytest.param(LLMError("AuthenticationError: 401"), id="non-retryable"),
]


def _answering(response):
    def llm(**kwargs):
        return response

    return llm


def _failing(error):
    def llm(**kwargs):
        raise error

    return llm


def _exploding(**kwargs):
    raise AssertionError("the fallback must not be called when the primary answers")


def _call(llm):
    return llm(instructions="Be brief.", prompt="Capital of France?", schema=_Answer)


# ---------- FallbackLLM ----------
def test_fallback_llm_primary_success_returns_primary_answer():
    assert _call(FallbackLLM(_answering(PRIMARY_ANSWER), _answering(FALLBACK_ANSWER))).model == (
        "gpt-6-astra"
    )


def test_fallback_llm_primary_success_does_not_call_fallback():
    _call(FallbackLLM(_answering(PRIMARY_ANSWER), _exploding))  # raises if the fallback is called


def test_fallback_llm_primary_success_has_no_fallback_error():
    assert _call(FallbackLLM(_answering(PRIMARY_ANSWER), _exploding)).fallback_error is None


@pytest.mark.parametrize("primary_error", PRIMARY_ERRORS)
def test_fallback_llm_primary_failure_returns_fallback_answer(primary_error):
    llm = FallbackLLM(_failing(primary_error), _answering(FALLBACK_ANSWER))

    assert _call(llm).model == "gpt-6-sol"


def test_fallback_llm_records_primary_error_on_fallback_answer():
    llm = FallbackLLM(
        _failing(TransientLLMError("Request timed out.")), _answering(FALLBACK_ANSWER)
    )

    assert _call(llm).fallback_error == "TransientLLMError: Request timed out."


def test_fallback_llm_both_failing_raises_fallback_error_type():
    llm = FallbackLLM(_failing(LLMError("down")), _failing(TransientLLMError("also down")))

    with pytest.raises(TransientLLMError):
        _call(llm)


def test_fallback_llm_both_failing_names_both_errors():
    llm = FallbackLLM(_failing(LLMError("primary down")), _failing(TransientLLMError("busy")))

    with pytest.raises(LLMError, match=r"primary failed .*primary down.*fallback failed .*busy"):
        _call(llm)


def test_fallback_llm_non_llm_error_is_not_swallowed():
    # A bug is not an LLM failure: it must surface, not silently switch models.
    with pytest.raises(KeyError):
        _call(FallbackLLM(_failing(KeyError("bug")), _answering(FALLBACK_ANSWER)))


# ---------- FallbackLLM: the fallback shows in the trace ----------
def _events_of_step(llm, spans):
    """Call the LLM inside a stand-in agent step and return that step's span events."""
    with trace.get_tracer("test").start_as_current_span("step"):
        _call(llm)
    (step,) = spans()
    return step.events


def test_fallback_llm_primary_failure_adds_fallback_event_to_current_step(spans):
    llm = FallbackLLM(
        _failing(TransientLLMError("Request timed out.")), _answering(FALLBACK_ANSWER)
    )

    assert [event.name for event in _events_of_step(llm, spans)] == ["fallback"]


def test_fallback_llm_fallback_event_names_primary_error(spans):
    llm = FallbackLLM(
        _failing(TransientLLMError("Request timed out.")), _answering(FALLBACK_ANSWER)
    )

    (event,) = _events_of_step(llm, spans)

    assert "TransientLLMError: Request timed out." in event.attributes[tracing.EVENT_MESSAGE]


def test_fallback_llm_primary_success_adds_no_event(spans):
    llm = FallbackLLM(_answering(PRIMARY_ANSWER), _exploding)

    assert list(_events_of_step(llm, spans)) == []
