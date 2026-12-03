"""Every error the pipeline raises on purpose, and which of them are worth retrying."""


class UnderwritingError(Exception):
    """Base class for every deliberate failure in the pipeline."""


class InvalidApplication(UnderwritingError, ValueError):
    """The raw application is malformed. Rejected before any LLM call; never retried."""


class LLMError(UnderwritingError):
    """An LLM call failed in a way that retrying will not fix (e.g. bad credentials)."""


class TransientLLMError(LLMError):
    """Timeout, connection failure, rate limit or server error: worth retrying."""


class InvalidLLMResponse(LLMError):
    """The model answered, but the answer is missing, malformed or breaks a guardrail.

    Worth retrying: a fresh sample usually comes back well-formed.
    """


RETRYABLE_ERRORS = (TransientLLMError, InvalidLLMResponse)


class StepFailed(UnderwritingError):
    """A pipeline step gave up: its retries ran out, or its error was not worth retrying.

    Carries what the escalation record needs: how many attempts ran and each one's error.
    """

    def __init__(self, attempts: int, errors: list[str], retryable: bool) -> None:
        self.attempts = attempts
        self.errors = errors
        self.reason = "retries exhausted" if retryable else "not retryable"
        plural = "" if attempts == 1 else "s"
        super().__init__(f"gave up after {attempts} attempt{plural}: {errors[-1]}")


def describe(error: BaseException) -> str:
    """An error as one line for traces and records, e.g. ``TransientLLMError: timed out``."""
    return f"{type(error).__name__}: {error}"
