"""PDF access through PDFium: one validated open, plain page text, one global lock.

PDFium is not thread-safe, so every use of pypdfium2 anywhere in glosa
happens while :data:`PDFIUM_LOCK` is held. The lock is re-entrant: a caller
that already holds it can call :func:`open_pdf` and :func:`plain_page_texts`.

This module imports pypdfium2 at the top; glosa imports it only when a
document is submitted.
"""

from __future__ import annotations

import logging
import os
import stat
import sys
import threading

import pypdfium2
import pypdfium2.raw as pdfium_c

from .config import DEFAULT_LIMITS, Limits
from .errors import DocumentRejected, InvalidInputError, NotFoundError
from .flash._limits import ParseBudget, ParseBudgetExceeded
from .text import scrub_surrogates

__all__ = ["HEADER_WINDOW", "PDFIUM_LOCK", "load_document", "open_pdf", "plain_page_texts"]

log = logging.getLogger("glosa.pdf")

#: Held around every pypdfium2 call in every module (PDFium is not thread-safe).
PDFIUM_LOCK = threading.RLock()

#: The ``%PDF-`` header must start within this many bytes of the file start,
#: the window PDF readers (PDFium included) scan.
HEADER_WINDOW = 1024

# PDFium reports a hyphen it removed at a line break as U+0002.
_TEXT_FIXES = str.maketrans({"\x02": "-", "\x00": None})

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
                raise DocumentRejected(f"{label} is encrypted and needs a password; decrypt it before indexing")
            if code == pdfium_c.FPDF_ERR_SECURITY:
                raise DocumentRejected(f"{label} is encrypted with an unsupported security handler")
            # PDFium's error class never quotes the file's content.
            reason = _PDFIUM_ERRORS.get(code, "no reason given")
            raise DocumentRejected(f"{label} could not be opened (PDFium: {reason})")
        if pdfium_c.FPDF_GetPageCount(handle) < 1:
            pdfium_c.FPDF_CloseDocument(handle)
            raise DocumentRejected(f"{label} has no pages (its page tree is empty or unreadable)")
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
        raise InvalidInputError(f"cannot access the PDF file {name} ({type(exc).__name__})") from None
    if not stat.S_ISREG(st.st_mode):
        raise InvalidInputError(f"not a regular file: {name}")
    if st.st_size == 0:
        raise DocumentRejected(f"the file {name} is empty")
    if st.st_size > limits.max_file_bytes:
        raise DocumentRejected(
            f"the file {name} is {st.st_size} bytes, more than the limit of "
            f"{limits.max_file_bytes} bytes"
        )
    try:
        with open(path, "rb") as fh:
            head = fh.read(HEADER_WINDOW)
    except OSError as exc:
        raise InvalidInputError(f"cannot read the PDF file {name} ({type(exc).__name__})") from None
    if b"%PDF-" not in head:
        raise DocumentRejected(f"the file {name} is not a PDF (no %PDF- header)")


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
                    f"the PDF {name} has {n_pages} pages, more than the limit of {limits.max_pages}"
                )
        except BaseException:
            pdf.close()
            raise
    return pdf


def _page_text(pdf: pypdfium2.PdfDocument, index: int, max_chars: int, budget: ParseBudget) -> str:
    """Page ``index``'s text, at most ``max_chars`` characters, charged to ``budget``.

    The budget's deadline is checked again once PDFium has loaded the page and
    its text page (the slow part of a page with a huge content stream), and
    the characters are charged before any is read, so a page that would pass
    the document total is never read.
    """
    page = pdf[index]
    try:
        textpage = page.get_textpage()
        try:
            budget.check()
            count = textpage.count_chars()
            if count <= 0:
                return ""
            count = min(count, max_chars)
            budget.charge(count)
            text = textpage.get_text_range(0, count)
        finally:
            textpage.close()
    finally:
        page.close()
    text = text.replace("\r\n", "\n").translate(_TEXT_FIXES)
    return scrub_surrogates(text)[:max_chars]


def _reopen(source: str | os.PathLike[str] | bytes, n_pages: int, limits: Limits) -> pypdfium2.PdfDocument:
    """A fresh copy of the document (a path goes through :func:`open_pdf` again).

    Raises DocumentRejected when the copy has a different page count: the
    file was replaced while it was being read.
    """
    if isinstance(source, bytes):
        try:
            copy = pypdfium2.PdfDocument(source)
        except pypdfium2.PdfiumError as exc:
            raise DocumentRejected(f"the PDF could not be opened again ({exc})") from None
    else:
        copy = open_pdf(source, limits)
    if len(copy) != n_pages:
        copy.close()
        raise DocumentRejected("the PDF changed while it was being read")
    return copy


def plain_page_texts(
    pdf: pypdfium2.PdfDocument,
    limits: Limits = DEFAULT_LIMITS,
    *,
    source: str | os.PathLike[str] | bytes | None = None,
) -> list[str]:
    """The plain text of every page (standard mode's input), one string per page.

    PDFium's text in content order, with ``\\r\\n`` turned into ``\\n``, its
    line-break hyphen marker (U+0002) turned back into ``-``, NULs removed,
    lone surrogates replaced, and at most ``limits.max_page_chars`` characters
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
    texts: list[str] = []
    budget = ParseBudget(limits.max_total_chars, limits.max_parse_seconds)
    with PDFIUM_LOCK:
        n_pages = len(pdf)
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
                    texts.append(_page_text(doc, index, limits.max_page_chars, budget))
                except pypdfium2.PdfiumError as exc:
                    log.warning(
                        "glosa: page %d could not be read (%s); its text is left empty",
                        index + 1,
                        type(exc).__name__,
                    )
                    texts.append("")
        except ParseBudgetExceeded as exc:
            raise DocumentRejected(str(exc)) from None
        finally:
            if doc is not pdf:
                doc.close()
    return texts
