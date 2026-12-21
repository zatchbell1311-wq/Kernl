"""Exception types used across dspm."""
from __future__ import annotations

from typing import Any, List, Optional


class DSPMError(Exception):
    """Base class for every error raised by dspm."""


class BudgetTooSmallError(DSPMError):
    """The active constraints/decisions cannot be rendered intact within the budget.

    ``required`` is the smallest budget (in DSPM tokens) that fits every active
    critical patch in its most compact lossless form.
    """

    def __init__(self, message: str, required: Optional[int] = None,
                 budget: Optional[int] = None, n_criticals: Optional[int] = None):
        super().__init__(message)
        self.required = required
        self.budget = budget
        self.n_criticals = n_criticals


class ExtractionError(DSPMError):
    """A turn could not be converted into patches (after retries)."""

    def __init__(self, message: str, turn_index: Optional[int] = None,
                 raw_output: Optional[str] = None):
        super().__init__(message)
        self.turn_index = turn_index
        self.raw_output = raw_output


class BackendError(DSPMError, RuntimeError):
    """Base class for LLM backend failures."""

    def __init__(self, message: str, status_code: Optional[int] = None,
                 provider_message: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.provider_message = provider_message


class FatalBackendError(BackendError):
    """Authentication, permission, unknown model or invalid request: retrying will not help."""


class ResponseFormatUnsupported(FatalBackendError):
    """The provider/model rejected ``response_format`` (JSON mode)."""


class RequestTooLargeError(FatalBackendError):
    """The request exceeds the model's context window or a per-request token limit
    (e.g. Groq HTTP 413).  Waiting does not help; a smaller request might."""


class JSONGenerationError(BackendError):
    """JSON mode was on and the model's output failed the provider's JSON validation
    (Groq ``json_validate_failed``).  ``failed_generation`` holds the raw output,
    which often still contains usable items."""

    def __init__(self, message: str, status_code: Optional[int] = None,
                 provider_message: str = "", failed_generation: str = ""):
        super().__init__(message, status_code, provider_message)
        self.failed_generation = failed_generation or ""


class RateLimitError(BackendError):
    """HTTP 429.  ``retry_after`` is in seconds when the provider said so.

    ``daily`` is True for per-day quotas (TPD/RPD), which cannot be waited out
    inside a request.
    """

    def __init__(self, message: str, status_code: Optional[int] = 429,
                 provider_message: str = "", retry_after: Optional[float] = None,
                 daily: bool = False):
        super().__init__(message, status_code, provider_message)
        self.retry_after = retry_after
        self.daily = daily


class TransientBackendError(BackendError):
    """Timeouts, connection problems, 5xx and malformed provider responses."""


class CorruptMemoryError(DSPMError):
    """A saved memory file is unreadable or fails validation."""


# Backward-compatible name used by dspm <= 0.6.x
CorruptNotebookError = CorruptMemoryError


class BatchExtractionError(DSPMError):
    """Some turns of an async batch failed.

    Successful turns were merged before this was raised.  ``failed`` lists
    ``{"turn_index", "role", "text", "error"}`` dicts; ``added`` holds the
    patches that were stored.  Failed turns can be retried with
    ``retry_failed_turns_async()``.
    """

    def __init__(self, message: str, failed: List[dict], added: List[Any]):
        super().__init__(message)
        self.failed = failed
        self.added = added
