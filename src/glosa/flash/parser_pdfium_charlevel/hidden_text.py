"""Text that a PDF prints, but hides from readers of its text behind a blank replacement.

A PDF can give a part of a page a replacement text (``/ActualText``), and PDFium returns that
instead of the glyphs. Some writers mean it for a tab or a space and end it too late, so that it
covers whole paragraphs: they are printed, and PDFium returns a blank for them. PyPDF2 ignores
replacement texts, so pageindex has those paragraphs.

A replacement is ignored here when it has no letter or digit, but covers one, and covers at
least two more visible characters than it has itself: a tab for "(1)" or for a paragraph, but
not a space for a glyph with a meaningless code, a bullet for a glyph of a symbol font, or a
space for a row of dots.
"""

from __future__ import annotations

import ctypes
import re
from collections.abc import Iterable
from typing import Any

import pypdfium2.raw as pdfium_c

from .geometry import _address, _iter_text_objs

_MAX_MARKS = 16  # looked at per text object, from the innermost
#: Bytes of replacement text read per page. Many marks can share one long text: a page with
#: more than this is left as PDFium reads it.
_MAX_REPLACEMENT_BYTES = 4_000_000
#: PDFDocEncoding where it differs from Latin-1: its letters, and its other visible characters.
_PDF_DOC = bytes.maketrans(
    b"\x86" + bytes(range(0x95, 0x9F)) + bytes(range(0x80, 0x86)) + bytes(range(0x87, 0x95)) + b"\xa0",
    b"L" * 11 + b"*" * 21,
)


class _Blank:
    """A replacement text without letters or digits: its visible characters, and the text
    objects it covers, each with its mark."""

    def __init__(self, visible: int) -> None:
        self.visible = visible
        self.covers: list[tuple[Any, Any]] = []

    def drop(self) -> None:
        for obj, mark in self.covers:
            pdfium_c.FPDFPageObj_RemoveMark(obj, mark)


def load_text_page(pdf: Any, index: int, page: Any, budget: Any = None) -> Any:
    """``page.get_textpage()`` of page ``index`` of ``pdf``, with the text that blank replacements hide.

    Their marks are dropped from the loaded ``page``; the document stays as it is.
    """
    blanks = _blanks(page, budget)
    if blanks:
        for blank, hides in zip(blanks, _hides_text(pdf, index, len(blanks), budget)):
            if hides:
                blank.drop()
    return page.get_textpage()


def _blanks(page: Any, budget: Any) -> list[_Blank]:
    """The page's replacements without letters or digits, in page order; none when the page
    has more replacement text than ``_MAX_REPLACEMENT_BYTES``."""
    left = _MAX_REPLACEMENT_BYTES
    known: dict[int, _Blank | None] = {}  # by mark
    found: list[_Blank] = []
    count_marks, get_mark = pdfium_c.FPDFPageObj_CountMarks, pdfium_c.FPDFPageObj_GetMark
    for obj, _ in _iter_text_objs(page.raw, pdfium_c.FS_MATRIX(), budget=budget, warn=False):
        count = count_marks(obj)
        for i in range(max(0, count - _MAX_MARKS), count):
            mark = get_mark(obj, i)
            if not mark:
                continue
            key = _address(mark)
            if key not in known:
                if budget is not None:
                    budget.check()
                size = ctypes.c_ulong(0)
                has_text = pdfium_c.FPDFPageObjMark_GetParamBlobValue(mark, b"ActualText", None, 0, size)
                left -= size.value
                if left < 0:
                    return []
                known[key] = blank = _as_blank(mark, size.value) if has_text else None
                if blank is not None:
                    found.append(blank)
            blank = known[key]
            if blank is not None:
                blank.covers.append((obj, mark))
    return found


def _as_blank(mark: Any, size: int) -> _Blank | None:
    # Not GetParamStringValue: it does not decode UTF-16 and drops bytes above 0x7F.
    raw = (ctypes.c_ubyte * max(1, size))()
    pdfium_c.FPDFPageObjMark_GetParamBlobValue(mark, b"ActualText", raw, size, ctypes.c_ulong(0))
    letters, visible = _count(map(ord, _decode(bytes(raw)[:size])))
    return None if letters else _Blank(visible)


def _decode(raw: bytes) -> str:
    """A PDF text string, without the language codes that may be in it (ESC, code, ESC)."""
    if raw[:2] in (b"\xfe\xff", b"\xff\xfe"):
        text = raw.decode("utf-16", "replace")
    elif raw[:3] == b"\xef\xbb\xbf":
        text = raw[3:].decode("utf-8", "replace")
    else:
        text = raw.translate(_PDF_DOC).decode("latin-1")
    return re.sub("\x1b[^\x1b]*\x1b", "", text)


def _count(codes: Iterable[int]) -> tuple[int, int]:
    """How many of the characters are letters or digits, and how many are visible at all.
    Half of a character outside the BMP counts as a letter."""
    letters = visible = 0
    for code in codes:
        char = chr(code)
        if char.isalnum() or 0xD800 <= code <= 0xDFFF:
            letters += 1
            visible += 1
        elif char.isprintable() and not char.isspace():
            visible += 1
    return letters, visible


def _hides_text(pdf: Any, index: int, expected: int, budget: Any) -> list[bool]:
    """Per blank replacement of the page: does it cover text? Looked at on a second copy of the
    page, as a mark that was dropped cannot be put back."""
    page = pdf[index]
    try:
        blanks = _blanks(page, budget)
        if len(blanks) != expected:
            return [False] * expected
        owner = {_address(obj): n for n, blank in enumerate(blanks) for obj, _ in blank.covers}
        for blank in blanks:
            blank.drop()
        codes: list[list[int]] = [[] for _ in blanks]
        text_page = page.get_textpage()
        try:
            for i in range(text_page.count_chars()):
                if budget is not None and not i & 1023:
                    budget.check()
                obj = pdfium_c.FPDFText_GetTextObject(text_page, i)
                number = owner.get(_address(obj)) if obj else None
                if number is not None:
                    codes[number].append(max(0, pdfium_c.FPDFText_GetUnicode(text_page, i)))
        finally:
            text_page.close()
        hides = []
        for blank, covered in zip(blanks, codes):
            letters, visible = _count(covered)
            hides.append(letters > 0 and visible >= blank.visible + 2)
        return hides
    finally:
        page.close()
