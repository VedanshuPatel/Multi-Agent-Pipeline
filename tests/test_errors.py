import pytest

from underwriting.errors import (
    RETRYABLE_ERRORS,
    InvalidApplication,
    InvalidLLMResponse,
    LLMError,
    StepFailed,
    TransientLLMError,
    UnderwritingError,
    describe,
)

DOMAIN_ERRORS = [InvalidApplication, LLMError, TransientLLMError, InvalidLLMResponse, StepFailed]


# ---------- the error hierarchy ----------
@pytest.mark.parametrize("error", DOMAIN_ERRORS, ids=lambda error: error.__name__)
def test_domain_error_is_an_underwriting_error(error):
    # One `except UnderwritingError` catches every deliberate failure.
    assert issubclass(error, UnderwritingError)


def test_invalid_application_is_a_value_error():
    assert issubclass(InvalidApplication, ValueError)


# ---------- what gets retried ----------
@pytest.mark.parametrize("error", [TransientLLMError, InvalidLLMResponse], ids=lambda e: e.__name__)
def test_retryable_errors_include_error(error):
    assert issubclass(error, RETRYABLE_ERRORS)


@pytest.mark.parametrize("error", [LLMError, InvalidApplication], ids=lambda e: e.__name__)
def test_retryable_errors_exclude_error(error):
    assert not issubclass(error, RETRYABLE_ERRORS)


# ---------- describe ----------
def test_describe_names_error_type_and_message():
    assert (
        describe(TransientLLMError("Request timed out.")) == "TransientLLMError: Request timed out."
    )


# ---------- StepFailed: a step that gave up ----------
TIMEOUT = "TransientLLMError: simulated timeout"


def test_step_failed_message_names_attempts_and_last_error():
    failure = StepFailed(attempts=3, errors=["LLMError: down", TIMEOUT, TIMEOUT], retryable=True)

    assert str(failure) == f"gave up after 3 attempts: {TIMEOUT}"


def test_step_failed_message_after_one_attempt_is_singular():
    failure = StepFailed(attempts=1, errors=[TIMEOUT], retryable=False)

    assert str(failure) == f"gave up after 1 attempt: {TIMEOUT}"


@pytest.mark.parametrize(
    ("retryable", "reason"),
    [(True, "retries exhausted"), (False, "not retryable")],
    ids=["retryable", "not-retryable"],
)
def test_step_failed_reason_says_why_it_gave_up(retryable, reason):
    assert StepFailed(attempts=1, errors=[TIMEOUT], retryable=retryable).reason == reason
