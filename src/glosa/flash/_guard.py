"""Fault isolation helpers: log a contained failure without any document content.

A failure is described by its exception type and the innermost code location
(module file name and line) only. The exception message is never logged: it
can quote document text (``ValueError: invalid literal ...: '<text>'``).
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("glosa.flash")

__all__ = ["describe", "log", "page_failed", "stage_failed"]


def describe(exc: BaseException) -> str:
    """``"<ExceptionType> at <file>:<line>"`` for the innermost frame, without the message.

    Walks the traceback links directly (no source lines are read, so even a
    1000-frame ``RecursionError`` is described at once).
    """
    name = type(exc).__name__
    tb = exc.__traceback__
    if tb is None:
        return name
    while tb.tb_next is not None:
        tb = tb.tb_next
    return f"{name} at {os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}"


def page_failed(
    page_number: int, stage: str, exc: BaseException, effect: str = "its layout is ignored"
) -> None:
    """Warn that ``stage`` failed on 1-based ``page_number``, with ``effect``."""
    log.warning("flash: page %d: %s failed (%s); %s", page_number, stage, describe(exc), effect)


def stage_failed(stage: str, exc: BaseException, fallback: str) -> None:
    """Warn that a document-level ``stage`` failed and ``fallback`` is used instead."""
    log.warning("flash: %s failed (%s); %s", stage, describe(exc), fallback)
