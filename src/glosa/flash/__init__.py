# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Flash mode: model-free outline extraction from PDF layout statistics.

Importing this package is cheap: the layout engine, pypdfium2 and the data
tables load on the first :func:`extract_toc` call.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ..config import DEFAULT_LIMITS, Limits
from .api import FLAT_TREE_MAX_NODES, flash_rejection_reason, prepare_structure

if TYPE_CHECKING:
    import pypdfium2

__all__ = ["FLAT_TREE_MAX_NODES", "extract_toc", "flash_rejection_reason", "prepare_structure"]


def extract_toc(
    pdf: pypdfium2.PdfDocument | str | os.PathLike[str],
    *,
    use_embedded_toc: bool = True,
    limits: Limits = DEFAULT_LIMITS,
    close_document: bool = False,
    with_plain_texts: bool = False,
) -> dict[str, Any]:
    """Detect the outline of ``pdf`` from its layout.

    ``pdf`` is an open ``pypdfium2.PdfDocument``; the caller holds
    ``glosa.pdf.PDFIUM_LOCK`` for the whole call and keeps ownership: the
    document is left open unless ``close_document`` is True. Then it is closed
    as soon as its bookmarks and every page have been read, before the layout
    stages, and the caller must not use it afterwards (a later ``close()`` is a
    no-op). PDFium keeps a per-document cache of fonts and parsed objects that
    grows with every page read (about 17 MB on an 86-page paper) and is freed
    only when the document closes, so closing early lowers the peak of the
    call by that much.

    A path is accepted too, for tests and scripts: it is opened, processed and
    closed here (without the lock or the checks of ``glosa.pdf.open_pdf``),
    always as early as ``close_document`` would; a file PDFium cannot open
    raises ``DocumentRejected``. Runs sequentially in the calling thread.

    With ``with_plain_texts`` the same pass also reads every page's plain text, in the
    order the page draws it: a table row stays one line, which the layout's blocks do
    not keep. That is the text to store; ``page_texts`` places headings.

    Hostile input is contained (see ``_guard``): a page that fails to parse
    or lay out has only its plain text (without it, none), a failing outline stage gives an empty
    ``structure`` and a failing bookmark merge keeps the detected outline,
    each with a ``logging`` warning that holds no document text. ``limits``
    caps the bookmarks read (``max_bookmarks``), the glyphs read per page
    (``max_page_chars``) and every title (``max_title_chars``, cut with a
    trailing "…"); more than ``max_pages`` pages raises ``DocumentRejected``.
    Two document-wide budgets are never contained: more than
    ``max_total_chars`` glyphs read over all pages, or a call that runs longer
    than ``max_parse_seconds`` (checked every 256 glyphs, before every page of
    each per-page pass and between the layout and outline stages), abandons
    the extraction and raises ``DocumentRejected``.

    Returns ``{"structure", "page_texts", "toc_source", "doc_title",
    "has_abstract_or_references_section"}``: ``structure`` is a list of
    ``{"title", "node_id", "start_index", "end_index", "nodes"?}`` nodes
    (1-based pages, ids in preorder), ``page_texts`` one string per page, and
    ``toc_source`` one of ``"detected"``, ``"bookmarks"`` or ``"hybrid"``.
    ``"plain_texts"``, when asked for, is a :class:`glosa.pdf.PlainPages`: one string
    per page, and ``notes`` on the pages that lack text.
    """
    from ..errors import DocumentRejected
    from ..pdf import PlainPages
    from ._limits import ParseBudget, ParseBudgetExceeded
    from .main import extract_toc as _run

    plain_texts = PlainPages() if with_plain_texts else None
    owned = None
    if isinstance(pdf, (str, os.PathLike)):
        from ..pdf import load_document

        owned = pdf = load_document(pdf)
    try:
        n_pages = len(pdf)
        if n_pages > limits.max_pages:
            raise DocumentRejected(f"the PDF has {n_pages} pages, more than the limit of {limits.max_pages}", reason="too_large")
        budget = ParseBudget(limits.max_total_chars, limits.max_parse_seconds)
        try:
            result = _run(
                pdf,
                use_embedded_toc=use_embedded_toc,
                max_bookmarks=limits.max_bookmarks,
                release_document=pdf.close if owned is not None or close_document else None,
                max_page_chars=limits.max_page_chars,
                max_title_chars=limits.max_title_chars,
                budget=budget,
                plain_texts=plain_texts,
            )
        except ParseBudgetExceeded as exc:
            raise DocumentRejected(str(exc), reason=budget.reason) from None
        if budget.exceeded is not None:
            # A budget failure that some stage swallowed still rejects the document.
            raise DocumentRejected(budget.exceeded, reason=budget.reason)
    finally:
        if owned is not None:
            owned.close()
    out = {
        "structure": result["structure"],
        "page_texts": result["page_texts"],
        "toc_source": result["toc_source"],
        "doc_title": result["doc_title"],
        "has_abstract_or_references_section": result["has_abstract_or_references_section"],
    }
    if plain_texts is not None:
        out["plain_texts"] = plain_texts
    return out
