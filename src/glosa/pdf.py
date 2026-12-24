"""PDF access through PDFium: one validated open, plain page text, one global lock.

PDFium is not thread-safe, so every use of pypdfium2 anywhere in glosa
happens while :data:`PDFIUM_LOCK` is held. The lock is re-entrant: a caller
that already holds it can call :func:`open_pdf` and :func:`plain_page_texts`.

This module imports pypdfium2 at the top; glosa imports it only when a
document is submitted.
"""

from __future__ import annotations

import base64
import ctypes
import logging
import os
import re
import stat
import sys
import threading
import time
import zlib
from collections.abc import Iterator
from typing import Any, BinaryIO

import pypdfium2
import pypdfium2.raw as pdfium_c

from .config import DEFAULT_LIMITS, Limits
from .errors import DocumentRejected, InvalidInputError, NotFoundError, is_foreign
from .flash._limits import ParseBudget, ParseBudgetExceeded
from .text import scrub_surrogates

__all__ = [
    "HEADER_WINDOW",
    "PDFIUM_LOCK",
    "PlainPages",
    "damaged_streams",
    "is_encrypted",
    "load_document",
    "open_pdf",
    "plain_page_texts",
]

log = logging.getLogger("glosa.pdf")

#: Held around every pypdfium2 call in every module (PDFium is not thread-safe).
PDFIUM_LOCK = threading.RLock()


def _after_fork_in_child() -> None:
    # Another thread of the parent may have held the lock; that thread does not
    # exist here, so nobody would ever release it.
    global PDFIUM_LOCK
    PDFIUM_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)

#: The ``%PDF-`` header must start within this many bytes of the file start,
#: the window PDF readers (PDFium included) scan.
HEADER_WINDOW = 1024

# PDFium puts U+FFFE (U+0002 in some builds) in the place of a line-end hyphen and its line
# break. Glyphs without text read as either too (see _mark_unmapped), or as control characters.
_HYPHENS = re.compile("[\ufffe\x02]")
_CONTROLS = [*range(0x01, 0x09), *range(0x0E, 0x20)]
_TEXT_FIXES = {**dict.fromkeys(_CONTROLS, "\ufffd"), 0xFFFE: "-\n", 0x02: "-\n", 0x00: None}

#: :func:`plain_page_texts` reads at most this many pages from one open
#: document. PDFium keeps every loaded page's parsed content (fonts, objects)
#: in a per-document cache until the document closes, so the pages of a longer
#: document are read in runs of this many, each from a freshly opened copy.
REOPEN_PAGES = 32


# FPDF_GetLastError() codes, worded as pypdfium2 words them.
_PDFIUM_ERRORS = {
    pdfium_c.FPDF_ERR_UNKNOWN: "Unknown error",
    pdfium_c.FPDF_ERR_FILE: "File access error",
    pdfium_c.FPDF_ERR_FORMAT: "Data format error",
    pdfium_c.FPDF_ERR_PASSWORD: "Incorrect password error",
    pdfium_c.FPDF_ERR_SECURITY: "Unsupported security scheme error",
    pdfium_c.FPDF_ERR_PAGE: "Page not found or content error",
}

# How pypdfium2 encodes a path for FPDF_LoadDocument.
_PATH_ERRORS = "strict" if sys.platform.startswith("win32") else "surrogateescape"


def load_document(path: str | os.PathLike[str], label: str = "the PDF") -> pypdfium2.PdfDocument:
    """Open ``path`` with PDFium and return the document; the caller closes it.

    ``label`` starts every error message, such as ``"the PDF report.pdf"``.
    Acquires :data:`PDFIUM_LOCK` (re-entrant).

    pypdfium2 cannot be asked to do this: it reports a document with no pages
    as a failed load and attaches ``FPDF_GetLastError()``, but PDFium sets no
    error for that case, so the code is whatever an earlier failure left (on
    Linux and macOS it survives until the next failure; Windows usually clears
    it in between). Loading through the raw API keeps the two cases apart: a
    failed load always comes with a fresh code, and a loaded document with no
    pages needs none.

    Raises:
        FileNotFoundError: ``path`` is not a file (as pypdfium2 raises it).
        DocumentRejected: PDFium cannot open the file, it needs a password or
            an unsupported security handler, or it has no pages.
    """
    full = os.path.realpath(os.path.expanduser(os.fspath(path)))  # as pypdfium2 resolves it
    if not os.path.isfile(full):
        raise FileNotFoundError(full)
    encoded = (full + "\x00").encode("utf-8", errors=_PATH_ERRORS)
    with PDFIUM_LOCK:
        handle = pdfium_c.FPDF_LoadDocument(encoded, None)
        if not handle:
            code = pdfium_c.FPDF_GetLastError()
            if code == pdfium_c.FPDF_ERR_PASSWORD:
                raise DocumentRejected(f"{label} is encrypted and needs a password; decrypt it before indexing", reason="password")
            if code == pdfium_c.FPDF_ERR_SECURITY:
                raise DocumentRejected(f"{label} is encrypted with an unsupported security handler", reason="unsupported_encryption")
            # PDFium's error class never quotes the file's content.
            reason = _PDFIUM_ERRORS.get(code, "no reason given")
            raise DocumentRejected(f"{label} could not be opened (PDFium: {reason})", reason="damaged")
        if pdfium_c.FPDF_GetPageCount(handle) < 1:
            pdfium_c.FPDF_CloseDocument(handle)
            raise DocumentRejected(f"{label} has no pages (its page tree is empty or unreadable)", reason="damaged")
        return pypdfium2.PdfDocument(handle)


def _display_name(path: str) -> str:
    name = os.path.basename(path) or path
    return name if len(name) <= 120 else name[:117] + "..."


def _check_file(path: str, limits: Limits) -> None:
    """Regular file, non-empty, within ``max_file_bytes``, with a ``%PDF-`` header."""
    name = _display_name(path)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise NotFoundError(f"PDF file not found: {name}") from None
    except (OSError, ValueError) as exc:  # permission, bad path characters, ...
        if is_foreign(exc):
            raise
        raise InvalidInputError(f"cannot access the PDF file {name} ({type(exc).__name__})") from None
    if not stat.S_ISREG(st.st_mode):
        raise InvalidInputError(f"not a regular file: {name}")
    if st.st_size == 0:
        raise DocumentRejected(f"the file {name} is empty", reason="not_pdf")
    if st.st_size > limits.max_file_bytes:
        raise DocumentRejected(
            f"the file {name} is {st.st_size} bytes, more than the limit of "
            f"{limits.max_file_bytes} bytes",
            reason="too_large",
        )
    try:
        with open(path, "rb") as fh:
            head = fh.read(HEADER_WINDOW)
    except OSError as exc:
        if is_foreign(exc):
            raise
        raise InvalidInputError(f"cannot read the PDF file {name} ({type(exc).__name__})") from None
    if b"%PDF-" not in head:
        raise DocumentRejected(f"the file {name} is not a PDF (no %PDF- header)", reason="not_pdf")


def open_pdf(path: str | os.PathLike[str], limits: Limits = DEFAULT_LIMITS) -> pypdfium2.PdfDocument:
    """Validate and open a PDF file; the caller closes the returned document.

    Checks, in order: the path is a regular file, it is not empty and at most
    ``limits.max_file_bytes`` long, a ``%PDF-`` header starts within its first
    1024 bytes, PDFium can open it without a password, and it has at most
    ``limits.max_pages`` pages. PDFium reads the file by path, on demand (the
    file is never read into memory whole).

    A PDF that needs a password to open is rejected. One encrypted with an
    owner password only (permission flags) opens without one and is accepted,
    as PDF readers do.

    Acquires :data:`PDFIUM_LOCK` (re-entrant); use the document only while
    holding it.

    Raises:
        NotFoundError: the file does not exist.
        InvalidInputError: the path is not a readable regular file.
        DocumentRejected: empty, too large, not a PDF, damaged, encrypted, or
            too many pages.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise InvalidInputError("the PDF path must be a str or os.PathLike")
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise InvalidInputError("the PDF path must be a text path")
    if not raw.strip() or "\x00" in raw:
        raise InvalidInputError("the PDF path is empty or contains NUL")
    full = os.path.abspath(os.path.expanduser(raw))
    if not isinstance(limits, Limits):
        limits = Limits.from_value(limits)
    _check_file(full, limits)
    name = _display_name(full)
    with PDFIUM_LOCK:
        pdf = load_document(full, f"the PDF {name}")
        try:
            n_pages = len(pdf)
            if n_pages > limits.max_pages:
                raise DocumentRejected(
                    f"the PDF {name} has {n_pages} pages, more than the limit of {limits.max_pages}",
                    reason="too_large",
                )
        except BaseException:
            pdf.close()
            raise
    return pdf


class PlainPages(list[str]):
    """Plain page texts plus ``notes``: why a 1-based page lacks text, or that it was cut.

    A note is ``"failed"`` (the page or its characters could not be read),
    ``"image"`` (no text, but pictures or drawings), ``"blank"`` or ``"truncated"``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.notes: dict[int, str] = {}
        self.damaged_streams: int | None = None  # see damaged_streams()

    def expect(self, n_pages: int) -> None:
        """Every page counts as unread until :meth:`read` has read it."""
        self[:] = [""] * n_pages
        self.notes = dict.fromkeys(range(1, n_pages + 1), "failed")

    def read(
        self,
        index: int,
        page: pypdfium2.PdfPage,
        textpage: pypdfium2.PdfTextPage,
        max_chars: int | None,
        budget: ParseBudget | None,
    ) -> None:
        """Page ``index``'s text: at most ``max_chars`` characters, charged to ``budget``
        before any is read, cleaned as :func:`plain_page_texts` describes."""
        total = max(textpage.count_chars(), 0)
        count = total if max_chars is None else min(total, max_chars)
        if budget is not None:
            budget.charge(count)
        # Characters without text at both ends are left out here: pypdfium2 would do it with
        # one level of recursion for each.
        first, last = 0, count
        while first < last and _has_no_text(textpage, first):
            first += 1
        while last > first and _has_no_text(textpage, last - 1):
            last -= 1
        raw = textpage.get_text_range(first, last - first) if last > first else ""
        if _HYPHENS.search(raw):
            raw = _mark_unmapped(raw, textpage, first, last, budget)
        text = scrub_surrogates(raw.replace("\r\n", "\n").translate(_TEXT_FIXES))
        readable = text.replace("\ufffd", "").strip()
        self[index] = text[:max_chars] if readable else ""
        if not readable and (len(raw) < count or raw.strip()):
            note = "failed"  # glyphs, but none that maps to text: unreadable, not blank
        elif count < total or len(self[index]) < len(text.rstrip()):
            note = "truncated"
        elif not readable:
            note = "image" if _shows_something(page) else "blank"
        else:
            self.notes.pop(index + 1, None)
            return
        self.notes[index + 1] = note


def _has_no_text(textpage: pypdfium2.PdfTextPage, index: int) -> bool:
    return bool(pdfium_c.FPDFText_GetTextIndexFromCharIndex(textpage, index) < 0)


def _mark_unmapped(
    raw: str,
    textpage: pypdfium2.PdfTextPage,
    first: int,
    last: int,
    budget: ParseBudget | None,
) -> str:
    """``raw`` (characters ``first..last - 1``) with U+FFFD where a :data:`_HYPHENS` character
    stands for a glyph without text, and not for a line-end hyphen."""
    places = [
        i for i in range(first, last) if pdfium_c.FPDFText_GetUnicode(textpage, i) in (0, 2)
    ]
    hyphens = {i for i in places if pdfium_c.FPDFText_IsHyphen(textpage, i) == 1}
    if not hyphens:
        return _HYPHENS.sub("\ufffd", raw)
    if len(hyphens) == len(_HYPHENS.findall(raw)):
        return raw
    # Both kinds on one page: pair them up, less the glyphs that ``raw`` leaves out. Each
    # lookup may walk the whole page, so the deadline is checked.
    kinds: list[bool] = []
    for n, i in enumerate(places):
        if budget is not None and n % 256 == 0:
            budget.check()
        if not _has_no_text(textpage, i):
            kinds.append(i in hyphens)
    kind = iter(kinds)
    return _HYPHENS.sub(lambda m: m.group() if next(kind, True) else "\ufffd", raw)


def _shows_something(page: pypdfium2.PdfPage) -> bool:
    """Whether the page paints anything but text and white areas."""
    seen = 0
    todo: list[Any] = [None]  # forms to look into (None: the page)
    while todo:
        form = todo.pop()
        count = (
            pdfium_c.FPDFPage_CountObjects(page)
            if form is None
            else pdfium_c.FPDFFormObj_CountObjects(form)
        )
        for i in range(count):
            seen += 1
            if seen > 10_000:
                return True
            obj = (
                pdfium_c.FPDFPage_GetObject(page, i)
                if form is None
                else pdfium_c.FPDFFormObj_GetObject(form, i)
            )
            kind = pdfium_c.FPDFPageObj_GetType(obj)
            if kind == pdfium_c.FPDF_PAGEOBJ_FORM:
                todo.append(obj)
            elif kind == pdfium_c.FPDF_PAGEOBJ_PATH:
                if _is_visible_path(obj):
                    return True
            elif kind != pdfium_c.FPDF_PAGEOBJ_TEXT:
                return True
    return False


def _is_visible_path(obj: Any) -> bool:
    fill, stroke = ctypes.c_int(0), ctypes.c_int(0)
    if not pdfium_c.FPDFPath_GetDrawMode(obj, fill, stroke) or stroke.value:
        return True
    if not fill.value:
        return False  # it only clips
    rgba = [ctypes.c_uint(0) for _ in range(4)]
    known = pdfium_c.FPDFPageObj_GetFillColor(obj, *rgba)
    return not known or any(part.value != 255 for part in rgba[:3])


def _read_page(
    pdf: pypdfium2.PdfDocument, index: int, max_chars: int, budget: ParseBudget, out: PlainPages
) -> None:
    """Read page ``index``'s text into ``out``, at most ``max_chars`` characters, charged to ``budget``.

    The budget's deadline is checked again once PDFium has loaded the page and
    its text page (the slow part of a page with a huge content stream), and
    the characters are charged before any is read, so a page that would pass
    the document total is never read.
    """
    from .flash.parser_pdfium_charlevel.hidden_text import load_text_page

    page = pdf[index]
    try:
        textpage = load_text_page(pdf, index, page, budget)
        try:
            budget.check()
            out.read(index, page, textpage, max_chars, budget)
        finally:
            textpage.close()
    finally:
        page.close()


def _reopen(source: str | os.PathLike[str] | bytes, n_pages: int, limits: Limits) -> pypdfium2.PdfDocument:
    """A fresh copy of the document (a path goes through :func:`open_pdf` again).

    Raises DocumentRejected when the copy has a different page count: the
    file was replaced while it was being read.
    """
    if isinstance(source, bytes):
        try:
            copy = pypdfium2.PdfDocument(source)
        except pypdfium2.PdfiumError as exc:
            raise DocumentRejected(f"the PDF could not be opened again ({exc})", reason="damaged") from None
    else:
        copy = open_pdf(source, limits)
    if len(copy) != n_pages:
        copy.close()
        raise DocumentRejected("the PDF changed while it was being read", reason="changed")
    return copy


def plain_page_texts(
    pdf: pypdfium2.PdfDocument,
    limits: Limits = DEFAULT_LIMITS,
    *,
    source: str | os.PathLike[str] | bytes | None = None,
) -> PlainPages:
    """The plain text of every page (standard mode's input), one string per page.

    PDFium's text in content order, with ``\\r\\n`` turned into ``\\n``, its
    marker for a line-end hyphen (U+FFFE) turned back into ``-`` and a new line, U+FFFD
    for a glyph without text between others (a page of only such glyphs gives ``""``),
    NULs removed, lone surrogates replaced, and at most ``limits.max_page_chars`` characters
    per page. Each page and text page is closed before the next is loaded. A
    page PDFium cannot load gives ``""`` (logged as a warning, without text).

    The whole document is bounded too: more than ``limits.max_total_chars``
    characters over all pages, or a call that runs longer than
    ``limits.max_parse_seconds`` (checked before every page and again once
    each page is loaded, before its text is read), raises
    :class:`~glosa.errors.DocumentRejected`; a page that would pass the
    character total is rejected before its text is read.

    Given ``source`` (the path or bytes ``pdf`` was opened from, without a
    password), a document of more than :data:`REOPEN_PAGES` pages is read in
    runs of that many pages, each from a fresh copy that is closed after its
    run, so PDFium's per-document cache never holds more than one run; ``pdf``
    itself then loads no page. A path is opened again through :func:`open_pdf`
    (same checks and ``limits``), and a copy whose page count differs raises
    :class:`~glosa.errors.DocumentRejected` ("the PDF changed while it was
    being read"). The budgets above cover the whole document across runs.

    Acquires :data:`PDFIUM_LOCK` for the whole call.
    """
    if not isinstance(limits, Limits):
        limits = Limits.from_value(limits)
    texts = PlainPages()
    budget = ParseBudget(limits.max_total_chars, limits.max_parse_seconds)
    with PDFIUM_LOCK:
        n_pages = len(pdf)
        texts.expect(n_pages)
        if n_pages <= REOPEN_PAGES:
            source = None
        doc = pdf
        try:
            for index in range(n_pages):
                budget.check()
                if source is not None and index % REOPEN_PAGES == 0:
                    if doc is not pdf:
                        doc.close()
                        doc = pdf
                    doc = _reopen(source, n_pages, limits)
                try:
                    _read_page(doc, index, limits.max_page_chars, budget, texts)
                except pypdfium2.PdfiumError as exc:
                    log.warning(
                        "glosa: page %d could not be read (%s); its text is left empty",
                        index + 1,
                        type(exc).__name__,
                    )
        except ParseBudgetExceeded as exc:
            raise DocumentRejected(str(exc), reason=budget.reason) from None
        finally:
            if doc is not pdf:
                doc.close()
    return texts


# ----------------------------------------------------------------------------- damage

#: :func:`damaged_streams` gives up after this long.
DAMAGE_CHECK_SECONDS = 5.0
_STREAM = re.compile(rb"(?<!end)stream[ \t]{0,4}(?:\r\n|\n|\r)")
_END = re.compile(rb"endstream")
_FLATE = re.compile(rb"/Filter\s*(?:\[\s*)?/(?:FlateDecode|Fl)\b")
_A85_FLATE = re.compile(rb"/Filter\s*\[\s*/(?:ASCII85Decode|A85)\s*/(?:FlateDecode|Fl)\b")
#: Any other filter, or one kept in an object of its own; not the filters made for images.
_OTHER_FILTER = re.compile(
    rb"/Filter\s*(?:\[\s*)?(?:\d|/(?!DCT|JPX|CCITT|CCF|JBIG2|Fl))"
)
_COMMENTS = re.compile(rb"(?<=>>)\s*(?:%[^\r\n]*[\r\n]\s*)+\Z")  # between a dictionary and its stream
_ESCAPED = re.compile(rb"#([0-9A-Fa-f]{2})")  # a character of a name
_IMAGE = re.compile(rb"/Subtype\s*/Image\b")
_LENGTH = re.compile(rb"/Length\s+(\d{1,12})\b(?!\s+\d+\s+R\b)")
_DICT_WINDOWS = (4096, 256 * 1024)  # how far before its stream an object is looked for
_BLOCK = 32 * 1024  # bytes read from the file at once; read again for each small stream
_STEP = 64 * 1024  # bytes fed to zlib at once
_MAX_STEP_OUT = 1024 * 1024  # and taken from it at once


def is_encrypted(pdf: pypdfium2.PdfDocument) -> bool:
    with PDFIUM_LOCK:
        return bool(pdfium_c.FPDF_GetSecurityHandlerRevision(pdf) != -1)


def damaged_streams(path: str | os.PathLike[str]) -> int | None:
    """How many compressed streams of the (unencrypted) file are damaged.

    PDFium keeps what it can decode of such a stream and reports nothing, so a page may
    lose part of its text, or show garbage, without a sign. Streams compressed with Flate
    are checked, also inside ASCII85. Images are left out: they hold no text. A wrong
    checksum counts only when most streams of the file have a right one; some writers never
    get it right. None when it is not known: the file is gone, the check took more than
    :data:`DAMAGE_CHECK_SECONDS`, or it found nothing but had to skip a stream with another
    filter.
    """
    deadline = time.monotonic() + DAMAGE_CHECK_SECONDS
    found = dict.fromkeys(("intact", "damaged", "checksum", "unverified"), 0)
    skipped = False
    try:
        # Not mmap: a mapped file that shrinks meanwhile ends the process (SIGBUS).
        with open(path, "rb") as file:
            size = os.fstat(file.fileno()).st_size
            pos = 0
            while match := _find(file, _STREAM, pos, deadline):
                at, start = match
                pos = start
                for window in _DICT_WINDOWS:
                    head = _read_at(file, max(0, at - window), min(at, window))
                    # Only near the end: many ">>%" on a line make the search slow.
                    head = head[:-4096] + _COMMENTS.sub(b"", head[-4096:])
                    if not head.rstrip().endswith(b">>") or b" obj" in head:
                        break
                if not head.rstrip().endswith(b">>"):
                    continue  # the word in other data
                head = head[head.rfind(b" obj") + 1 :]
                head = _ESCAPED.sub(lambda m: bytes.fromhex(m[1].decode()), head)
                length = _LENGTH.search(head)
                end = start + int(length.group(1)) if length else size
                if not _read_at(file, end, 16).lstrip().startswith(b"endstream"):
                    marker = _find(file, _END, start, deadline)
                    end = marker[0] if marker else size
                pos = end
                if _IMAGE.search(head):
                    continue
                a85 = bool(_A85_FLATE.search(head))
                if a85 or _FLATE.search(head):
                    blocks = _blocks(file, start, end)
                    found[_check_stream(_a85_decoded(blocks) if a85 else blocks, deadline)] += 1
                elif _OTHER_FILTER.search(head):
                    skipped = True
    except _OutOfTime:
        return found["damaged"] or None
    except OSError as exc:
        if is_foreign(exc):
            raise
        return None
    if found["checksum"] < found["intact"]:
        found["damaged"] += found["checksum"]
    return None if skipped and not found["damaged"] else found["damaged"]


class _OutOfTime(Exception):
    pass


def _read_at(file: BinaryIO, start: int, size: int) -> bytes:
    file.seek(start)
    return file.read(size)


def _find(
    file: BinaryIO, pattern: re.Pattern[bytes], pos: int, deadline: float
) -> tuple[int, int] | None:
    """Start and end of the first match at or after ``pos`` (matches are under 16 bytes)."""
    while True:
        if time.monotonic() > deadline:
            raise _OutOfTime
        before = min(pos, 3)  # what the pattern's lookbehind needs
        block = _read_at(file, pos - before, _BLOCK)
        match = pattern.search(block, before)
        last = len(block) < _BLOCK
        if match and (last or match.end() < len(block)):
            base = pos - before
            return base + match.start(), base + match.end()
        if last:
            return None
        pos += len(block) - before - 16


def _blocks(file: BinaryIO, start: int, end: int) -> Iterator[bytes]:
    while start < end and (block := _read_at(file, start, min(_STEP, end - start))):
        start += len(block)
        yield block


def _a85_decoded(blocks: Iterator[bytes]) -> Iterator[bytes]:
    """ASCII85 text decoded block by block; raises ValueError where it is malformed."""
    rest = b""
    for block in blocks:
        text = rest + block.translate(None, b" \t\r\n\f\0")
        text, marker, _ = text.partition(b"~")
        text = text.replace(b"z", b"!!!!!")  # so that every group has five characters
        whole = len(text) if marker else len(text) - len(text) % 5
        yield base64.a85decode(text[:whole])
        rest = text[whole:]
        if marker:
            return
    if rest:
        yield base64.a85decode(rest)


def _check_stream(blocks: Iterator[bytes], deadline: float) -> str:
    """What decoding a zlib stream shows, a key of ``found`` above."""
    checksum = 1
    # Raw deflate after the two header bytes, so that the checksum is judged apart.
    inflate = zlib.decompressobj(-zlib.MAX_WBITS)
    try:
        chunk = next(blocks, b"")
        if len(chunk) < 8:
            return "unverified"  # nothing, or an empty stream
        if chunk[0] & 0x0F != 8 or (chunk[0] << 8 | chunk[1]) % 31:
            return "damaged"
        chunk = chunk[2:]
        tail = chunk[-8:]
        while not inflate.eof:
            if not chunk:
                chunk = next(blocks, b"")
                tail = (tail + chunk)[-8:]
            out = inflate.decompress(chunk, _MAX_STEP_OUT)
            checksum = zlib.adler32(out, checksum)
            if not chunk and not out:  # the input ended, and nothing is held back
                break
            chunk = inflate.unconsumed_tail
            if time.monotonic() > deadline:
                raise _OutOfTime
        written = inflate.unused_data[:4]
        while inflate.eof and len(written) < 4 and (chunk := next(blocks, b"")):
            written += chunk[: 4 - len(written)]
    except (zlib.error, ValueError):
        return "damaged"
    if inflate.eof:
        if len(written) < 4:
            return "unverified"
        return "intact" if int.from_bytes(written, "big") == checksum else "checksum"
    # Some writers flush without closing the stream: all of its data is there.
    tail = tail.rstrip(b"\r\n")
    return "unverified" if tail.endswith(b"\x00\x00\xff\xff") else "damaged"
