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
