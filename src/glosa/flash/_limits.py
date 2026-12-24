"""Hardening limits shared across the flash engine (and standard mode's page text)."""

from __future__ import annotations

from time import monotonic
from typing import NoReturn, Optional

__all__ = ["BUDGET_CHECK_MASK", "MAX_TREE_DEPTH", "ParseBudget", "ParseBudgetExceeded", "cap_title"]

# Deepest nesting an output outline may have. Detected outlines are at most 4
# levels deep on the corpus and bookmarks stop at 15 levels (pypdfium2's
# get_toc), so this only binds on crafted input; deeper nodes are flattened.
MAX_TREE_DEPTH = 16

# The per-glyph loops look at the clock once every BUDGET_CHECK_MASK + 1
# glyphs (``if not index & BUDGET_CHECK_MASK``): every 256 glyphs, so at
# most a fraction of a second apart even at PDFium's slowest per-glyph cost
# (about 0.5 ms on a single huge text run).
BUDGET_CHECK_MASK = 255


def cap_title(title: str, max_chars: Optional[int]) -> str:
    """``title`` cut to ``max_chars`` characters, ending in "…", when it is longer; unchanged otherwise.

    Same shape as ``glosa.text.clean_title``'s cap, but nothing else is
    normalized, so titles within the cap stay byte-identical.
    """
    if max_chars is None or len(title) <= max_chars:
        return title
    return title[: max(1, max_chars - 1)].rstrip() + "\u2026"


class ParseBudgetExceeded(Exception):
    """A document used up its :class:`ParseBudget`; the whole parse is abandoned.

    Page and stage fault isolation re-raise it (it must never leave a page
    merely empty). The public entry points turn it into
    ``glosa.errors.DocumentRejected`` with the same message, which names only
    the limit, never document content.
    """


class ParseBudget:
    """Document-wide budget for one parse: characters read and a wall-clock deadline.

    ``max_chars`` caps the PDFium text-page characters read over the whole
    document (``Limits.max_total_chars``): :meth:`charge` counts a page's
    characters before they are read. ``max_seconds`` (``Limits.max_parse_seconds``)
    starts counting at construction: :meth:`check` raises once it has passed.
    None disables either part. A budget that has failed stays failed: every
    later :meth:`check` or :meth:`charge` raises again, and ``exceeded`` holds
    the message, so a failure swallowed by mistake is caught at the next
    check or by the caller.
    """

    __slots__ = ("chars_left", "deadline", "exceeded", "max_chars", "max_seconds", "reason")

    def __init__(self, max_chars: Optional[int] = None, max_seconds: Optional[float] = None) -> None:
        self.max_chars = max_chars
        self.max_seconds = max_seconds
        self.chars_left = max_chars
        self.deadline = None if max_seconds is None else monotonic() + max_seconds
        self.exceeded: Optional[str] = None
        self.reason: Optional[str] = None  # DocumentRejected.reason for the failure

    def _fail(self, message: str, reason: Optional[str] = None) -> NoReturn:
        if self.exceeded is None:
            self.exceeded, self.reason = message, reason
        raise ParseBudgetExceeded(self.exceeded)

    def charge(self, n_chars: int) -> None:
        """Count ``n_chars`` more characters read; raise when the document total passes ``max_chars``."""
        if self.exceeded is not None:
            self._fail(self.exceeded)
        if self.chars_left is not None:
            self.chars_left -= n_chars
            if self.chars_left < 0:
                self._fail(
                    f"the PDF is too large or complex to parse: more than {self.max_chars} "
                    "characters (max_total_chars)",
                    "too_large",
                )

    def check(self) -> None:
        """Raise when the deadline has passed (or the budget already failed)."""
        if self.exceeded is not None:
            self._fail(self.exceeded)
        if self.deadline is not None and monotonic() > self.deadline:
            self._fail(
                f"parsing the PDF took longer than max_parse_seconds ({self.max_seconds} s)",
                "parse_timeout",
            )
