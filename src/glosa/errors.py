"""Exception types raised by glosa.

All public errors derive from :class:`GlosaError`. Messages never contain API
keys, Authorization headers or request bodies.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ConfigError",
    "DocumentRejected",
    "GlosaError",
    "InvalidInputError",
    "LLMError",
    "NotFoundError",
]


# Top-level modules that define the exceptions glosa's own work can raise. ctypes is left
# out on purpose: when a signal handler raises while ctypes converts an argument, ctypes
# puts its own ArgumentError in the place of that exception.
_OWN_MODULES = frozenset({"builtins", "glosa", "pypdfium2", "sqlite3", "struct"})


def is_foreign(exc: BaseException) -> bool:
    """Whether ``exc`` is the caller's rather than a failure of glosa's own work.

    A time limit such as Celery's ``SoftTimeLimitExceeded`` is an ordinary exception
    that a signal handler raises between any two instructions of glosa. A handler that
    contains "any error" (a damaged page, a failing tool) must raise it again, or the
    limit is lost: ``if is_foreign(exc): raise`` comes first in each of them. A
    ``TimeoutError`` counts as foreign too: signal handlers raise it, glosa never does.
    """
    if type(exc) is Exception:  # `raise Exception("time is up")` in a handler; no library raises the bare class
        return True
    return isinstance(exc, TimeoutError) or type(exc).__module__.partition(".")[0] not in _OWN_MODULES


class GlosaError(Exception):
    """Base class for every glosa error.

    Attributes:
        status_code: HTTP-like status (404 for not found, the LLM server's
            status for :class:`LLMError`), or None.
        code: short machine-readable code such as ``"NOT_FOUND"``, or None.
        usage: token usage spent before the failure (chat and indexing attach it).
        partial_answer: text produced before a chat run was cut short.
    """

    def __init__(self, *args: Any, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(*args)
        self.status_code = status_code
        self.code = code
        self.usage: dict[str, Any] | None = None
        self.partial_answer: str | None = None


class CallCancelled(Exception):
    """Internal: the run a model call belongs to has ended. Never reaches a caller."""


class ConfigError(GlosaError, ValueError):
    """Invalid client, backend or limits configuration."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args, code="CONFIG")


class InvalidInputError(GlosaError, ValueError):
    """An argument is malformed (bad doc id, page spec, metadata, ...)."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args, status_code=400, code="INVALID_INPUT")


class NotFoundError(GlosaError, LookupError):
    """A document (or node) does not exist."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args, status_code=404, code="NOT_FOUND")


class DocumentRejected(GlosaError):
    """The input document cannot be indexed (not a PDF, encrypted, scanned, too large, ...)."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args, status_code=422, code="DOCUMENT_REJECTED")


class LLMError(GlosaError):
    """The OpenAI-compatible server failed or refused a request.

    Attributes:
        status_code: HTTP status from the server, or None for transport errors.
        retryable: whether the failure class is retryable (429, 5xx, transport).
        exhausted: True when the retry ladder ran out.
    """

    def __init__(
        self,
        *args: Any,
        status_code: int | None = None,
        retryable: bool = False,
        exhausted: bool = False,
    ) -> None:
        super().__init__(*args, status_code=status_code, code="LLM_ERROR")
        self.retryable = retryable
        self.exhausted = exhausted

    @property
    def fatal(self) -> bool:
        """True when an indexing run must abort rather than fall back for one prompt.

        Auth/routing failures (401, 403, 404, 407) and an exhausted retry ladder
        on anything other than a per-prompt rejection abort the run. A non-retryable
        4xx such as 400/413/422 is specific to one prompt and is absorbed by callers.
        """
        if self.status_code in (401, 403, 404, 407):
            return True
        return self.exhausted
