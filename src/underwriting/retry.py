"""Retry with exponential backoff, then give up (DESIGN.md section 9).

Only transient errors and invalid LLM responses are retried; anything else gives up at once.
Every failed attempt is an event on the running step's span, so retries are visible in the
trace, not just counted.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

from underwriting import tracing
from underwriting.errors import RETRYABLE_ERRORS, StepFailed, describe


@dataclass(frozen=True)
class RetryPolicy:
    """How many attempts a step gets, and how long to wait between them.

    The wait starts at ``base_delay_s`` and doubles after each failed attempt (1 s, 2 s, ...).
    ``sleep`` is injectable so tests never wait.
    """

    max_attempts: int = 3
    base_delay_s: float = 1.0
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")


def call_with_retry[T](call: Callable[[], T], policy: RetryPolicy) -> T:
    """Return ``call()``'s result, retrying retryable errors; raise ``StepFailed`` on giving up.

    Any exception counts as a failed attempt, so a bug also ends in ``StepFailed`` and the
    case is escalated instead of crashing the pipeline.
    """
    errors: list[str] = []
    for attempt in range(1, policy.max_attempts + 1):
        tracing.record_attempts(attempt)
        try:
            return call()
        except Exception as error:
            errors.append(describe(error))
            retryable = isinstance(error, RETRYABLE_ERRORS)
            failed = f"attempt {attempt}/{policy.max_attempts} failed: {describe(error)}"
            if not retryable:
                tracing.add_event("attempt_failed", f"{failed} -> not retryable, giving up")
                raise StepFailed(attempt, errors, retryable=False) from error
            if attempt == policy.max_attempts:
                tracing.add_event("attempt_failed", f"{failed} -> giving up")
                raise StepFailed(attempt, errors, retryable=True) from error
            delay = policy.base_delay_s * 2 ** (attempt - 1)
            tracing.add_event("attempt_failed", f"{failed} -> retrying in {delay:g} s")
            policy.sleep(delay)
    raise AssertionError("unreachable: the last attempt returns or raises")
