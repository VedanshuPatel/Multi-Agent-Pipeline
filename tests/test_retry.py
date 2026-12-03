import time

import pytest
from opentelemetry import trace

from underwriting import tracing
from underwriting.errors import (
    InvalidApplication,
    InvalidLLMResponse,
    LLMError,
    StepFailed,
    TransientLLMError,
)
from underwriting.retry import RetryPolicy, call_with_retry

TIMEOUT = "TransientLLMError: simulated timeout"


class _FakeSleep:
    """Records each wait instead of waiting."""

    def __init__(self):
        self.delays = []

    def __call__(self, seconds):
        self.delays.append(seconds)


class _Flaky:
    """Raises the given errors in order, one per call, then returns "done"."""

    def __init__(self, *errors):
        self.calls = 0
        self._errors = list(errors)

    def __call__(self):
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return "done"


def _timeouts(count):
    return [TransientLLMError("simulated timeout") for _ in range(count)]


def _retry(call, sleep=None, base_delay_s=1.0):
    policy = RetryPolicy(max_attempts=3, base_delay_s=base_delay_s, sleep=sleep or _FakeSleep())
    return call_with_retry(call, policy)


def _failure(call, sleep=None):
    with pytest.raises(StepFailed) as failure:
        _retry(call, sleep=sleep)
    return failure.value


def _step_span(call, spans):
    """Retry inside a stand-in agent step and return that step's span."""
    with trace.get_tracer("test").start_as_current_span("step"):
        try:
            _retry(call)
        except StepFailed:
            pass
    (step,) = spans()
    return step


RETRYABLE = [
    pytest.param(TransientLLMError("simulated timeout"), id="transient"),
    pytest.param(InvalidLLMResponse("output does not match the schema"), id="invalid-response"),
]
NOT_RETRYABLE = [
    pytest.param(LLMError("AuthenticationError: 401"), id="llm-error"),
    pytest.param(InvalidApplication("missing sections: vehicle"), id="invalid-application"),
    pytest.param(KeyError("bug"), id="bug"),
]


# ---------- RetryPolicy ----------
def test_retry_policy_waits_on_the_real_clock_by_default():
    assert RetryPolicy().sleep is time.sleep


def test_retry_policy_without_any_attempt_raises_value_error():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


# ---------- call_with_retry: success ----------
def test_call_with_retry_first_try_success_returns_result():
    assert _retry(_Flaky()) == "done"


def test_call_with_retry_first_try_success_does_not_wait():
    sleep = _FakeSleep()

    _retry(_Flaky(), sleep=sleep)

    assert sleep.delays == []


@pytest.mark.parametrize("error", RETRYABLE)
def test_call_with_retry_retryable_error_then_success_returns_result(error):
    assert _retry(_Flaky(error)) == "done"


def test_call_with_retry_backoff_doubles_from_base_delay():
    sleep = _FakeSleep()

    _retry(_Flaky(*_timeouts(2)), sleep=sleep, base_delay_s=0.5)

    assert sleep.delays == [0.5, 1.0]


# ---------- call_with_retry: retries run out ----------
def test_call_with_retry_always_failing_stops_after_max_attempts():
    call = _Flaky(*_timeouts(5))

    _failure(call)

    assert call.calls == 3


def test_call_with_retry_exhausted_reports_attempts():
    assert _failure(_Flaky(*_timeouts(5))).attempts == 3


def test_call_with_retry_exhausted_reports_every_attempts_error():
    assert _failure(_Flaky(*_timeouts(5))).errors == [TIMEOUT, TIMEOUT, TIMEOUT]


def test_call_with_retry_exhausted_reason_is_retries_exhausted():
    assert _failure(_Flaky(*_timeouts(5))).reason == "retries exhausted"


def test_call_with_retry_does_not_wait_after_last_attempt():
    sleep = _FakeSleep()

    _failure(_Flaky(*_timeouts(5)), sleep=sleep)

    assert sleep.delays == [1.0, 2.0]


# ---------- call_with_retry: errors not worth retrying ----------
@pytest.mark.parametrize("error", NOT_RETRYABLE)
def test_call_with_retry_non_retryable_error_gives_up_after_one_attempt(error):
    call = _Flaky(error)

    _failure(call)

    assert call.calls == 1


def test_call_with_retry_non_retryable_reason_is_not_retryable():
    assert _failure(_Flaky(LLMError("AuthenticationError: 401"))).reason == "not retryable"


def test_call_with_retry_non_retryable_error_does_not_wait():
    sleep = _FakeSleep()

    _failure(_Flaky(LLMError("AuthenticationError: 401")), sleep=sleep)

    assert sleep.delays == []


# ---------- call_with_retry: every attempt shows in the trace ----------
def test_call_with_retry_adds_an_event_per_failed_attempt(spans):
    step = _step_span(_Flaky(*_timeouts(2)), spans)

    assert [event.name for event in step.events] == ["attempt_failed", "attempt_failed"]


def test_call_with_retry_first_try_success_adds_no_event(spans):
    assert list(_step_span(_Flaky(), spans).events) == []


def _messages(step):
    return [event.attributes[tracing.EVENT_MESSAGE] for event in step.events]


def test_call_with_retry_events_name_error_and_backoff_then_giving_up(spans):
    step = _step_span(_Flaky(*_timeouts(5)), spans)

    assert _messages(step) == [
        f"attempt 1/3 failed: {TIMEOUT} -> retrying in 1 s",
        f"attempt 2/3 failed: {TIMEOUT} -> retrying in 2 s",
        f"attempt 3/3 failed: {TIMEOUT} -> giving up",
    ]


def test_call_with_retry_non_retryable_event_says_not_retryable(spans):
    step = _step_span(_Flaky(LLMError("AuthenticationError: 401")), spans)

    assert _messages(step) == [
        "attempt 1/3 failed: LLMError: AuthenticationError: 401 -> not retryable, giving up"
    ]


def test_call_with_retry_records_attempts_on_current_span(spans):
    step = _step_span(_Flaky(*_timeouts(1)), spans)

    assert step.attributes[tracing.ATTEMPTS] == 2
