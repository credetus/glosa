"""Text that a PDF prints, but hides from readers of its text behind a blank replacement.

A PDF can give a part of a page a replacement text (``/ActualText``), and PDFium returns that
instead of the glyphs. Some writers mean it for a tab or a space and end it too late, so that it
covers whole paragraphs: they are printed, and PDFium returns a blank for them. PyPDF2 ignores
replacement texts, so pageindex has those paragraphs.

A replacement is ignored here when it has no letter or digit, but covers one, and covers at
least two more visible characters than it has itself: a tab for "(1)" or for a paragraph, but
not a space for a glyph with a meaningless code, a bullet for a glyph of a symbol font, or a
space for a row of dots. On a page with such a replacement one more character is enough, so
that a table row does not lose its one-digit cells.

Not counted are characters that the page also has without a replacement at the same place (a
shadow, or text drawn twice) and, under a visible replacement such as a brace, the codes of
glyphs that the font gives no meaning. Inside a replacement with letters nothing is ignored.
"""

from __future__ import annotations

import ctypes
import math
import re
from collections.abc import Iterable
from typing import Any

import pypdfium2.raw as pdfium_c

from .geometry import _address, _iter_text_objs

_MAX_MARKS = 256  # looked at per text object, from the innermost
_MAX_COVERS = 200_000  # text objects noted per page, once for each blank replacement around them
#: Bytes of replacement text read per page. Many marks can share one long text: a page with
#: more than this is left as PDFium reads it.
_MAX_REPLACEMENT_BYTES = 4_000_000
#: PDFDocEncoding where it differs from Latin-1: its letters, and its other visible characters.
_PDF_DOC = bytes.maketrans(
    b"\x86" + bytes(range(0x95, 0x9F)) + bytes(range(0x80, 0x86)) + bytes(range(0x87, 0x95)) + b"\xa0",
    b"L" * 11 + b"*" * 21,
)


_Place = tuple[float, int, int]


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
    has more of them than the limits above."""
    left, covers = _MAX_REPLACEMENT_BYTES, 0
    known: dict[int, _Blank | bool] = {}  # by mark; True: a replacement with letters
    found: list[_Blank] = []
    count_marks, get_mark = pdfium_c.FPDFPageObj_CountMarks, pdfium_c.FPDFPageObj_GetMark
    for obj, _ in _iter_text_objs(page.raw, pdfium_c.FS_MATRIX(), budget=budget, warn=False):
        count = count_marks(obj)
        for i in range(max(0, count - _MAX_MARKS), count):  # from the outermost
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
                known[key] = blank = _as_blank(mark, size.value) or True if has_text else False
                if isinstance(blank, _Blank):
                    found.append(blank)
            blank = known[key]
            if blank is True:
                break
            if blank:
                covers += 1
                if covers > _MAX_COVERS:
                    return []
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


def _place(text_page: Any, i: int) -> _Place:
    """Where the character is: its font size and its origin, in steps of a fifth of that size."""
    x, y = ctypes.c_double(), ctypes.c_double()
    pdfium_c.FPDFText_GetCharOrigin(text_page, i, x, y)
    matrix = pdfium_c.FS_MATRIX()
    pdfium_c.FPDFText_GetMatrix(text_page, i, matrix)
    size = abs(pdfium_c.FPDFText_GetFontSize(text_page, i)) * math.hypot(matrix.c, matrix.d)
    step = max(0.1, size / 5)
    return round(size, 1), math.floor(x.value / step), math.floor(y.value / step)


def _is_near(code: int, place: _Place, others: set[tuple[int, _Place]]) -> bool:
    size, x, y = place
    return any((code, (size, x + dx, y + dy)) in others for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def _hides_text(pdf: Any, index: int, expected: int, budget: Any) -> list[bool]:
    """Per blank replacement of the page: does it cover text? Looked at on a second copy of the
    page, as a mark that was dropped cannot be put back."""
    page = pdf[index]
    try:
        blanks = _blanks(page, budget)
        if len(blanks) != expected:
            return [False] * expected
        owners: dict[int, list[int]] = {}  # by text object: replacements can be nested
        for number, blank in enumerate(blanks):
            for obj, _ in blank.covers:
                owners.setdefault(_address(obj), []).append(number)
        for blank in blanks:
            blank.drop()
        covered: list[list[tuple[int, _Place, bool]]] = [[] for _ in blanks]
        uncovered: set[tuple[int, _Place]] = set()
        text_page = page.get_textpage()
        try:
            for i in range(text_page.count_chars()):
                if budget is not None and not i & 1023:
                    budget.check()
                obj = pdfium_c.FPDFText_GetTextObject(text_page, i)
                if not obj:
                    continue
                code = max(0, pdfium_c.FPDFText_GetUnicode(text_page, i))
                numbers = owners.get(_address(obj))
                if numbers is None:
                    uncovered.add((code, _place(text_page, i)))
                    continue
                known = pdfium_c.FPDFText_HasUnicodeMapError(text_page, i) != 1
                for number in numbers:
                    covered[number].append((code, _place(text_page, i), known))
        finally:
            text_page.close()
        counts = []
        for blank, chars in zip(blanks, covered):
            new = [
                (code, known)
                for code, place, known in chars
                if (known or not blank.visible) and not _is_near(code, place, uncovered)
            ]
            letters, visible = _count(code for code, _ in new)
            mapped, _ = _count(code for code, known in new if known)
            counts.append((letters, mapped, visible - blank.visible))
        hides = [letters > 0 and more >= 2 for letters, _, more in counts]
        if any(hides):
            hides = [hid or (mapped > 0 and more >= 1) for hid, (_, mapped, more) in zip(hides, counts)]
        return hides
    finally:
        page.close()
