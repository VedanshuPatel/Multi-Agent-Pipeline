import pytest

from underwriting.errors import (
    RETRYABLE_ERRORS,
    InvalidApplication,
    InvalidLLMResponse,
    LLMError,
    TransientLLMError,
    UnderwritingError,
)

DOMAIN_ERRORS = [InvalidApplication, LLMError, TransientLLMError, InvalidLLMResponse]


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
