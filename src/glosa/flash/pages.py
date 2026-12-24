# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Sequential page builder: spans -> laid-out pages with blocks in reading order.

One pass parses every page into spans (closing each page as soon as it is
done), lays the spans out into lines, computes the document statistics, then
clusters each page's lines into blocks and orders them. Everything runs in the
calling thread; the caller serializes PDFium access.

Pages are isolated: a page whose line layout or block clustering raises is
left without lines and blocks, with a warning, and the document goes on; its
plain text, when asked for, takes the place of its layout's text. Only the document statistics are document-wide; if they
fail, neutral statistics (those of a document without text) are used. The
document-wide ``ParseBudget`` is checked before every page of each pass, and
its ``ParseBudgetExceeded`` abandons the whole document.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ..errors import is_foreign
from ._guard import page_failed, stage_failed
from .blocks import BlockClusterContext, cluster_lines_into_blocks
from .model import Rect, Span
from .parser_pdfium_charlevel import parse_charlevel_meta
from .phases import PageView, assign_reading_order, process_page
from .stats import DocStats, compute_doc_stats

__all__ = ["build_pages"]

# PDFium's default page size (US Letter), used for the page box only when no
# view box could be read at all.
_LETTER_BOX = (0.0, 0.0, 612.0, 792.0)


def _page_view(index: int, spans: list[Span], meta: tuple[Any, int]) -> PageView:
    viewport_box_value, rot = meta
    viewport_x0, viewport_y0, viewport_x1, viewport_y1 = viewport_box_value if viewport_box_value is not None else _LETTER_BOX
    # The page bbox uses the DISPLAYED (post-/Rotate) dimensions.
    viewport_width, viewport_height = abs(viewport_x1 - viewport_x0), abs(viewport_y1 - viewport_y0)
    page_width, page_height = (viewport_height, viewport_width) if rot % 180 == 90 else (viewport_width, viewport_height)
    page_bbox = Rect(0, page_width, page_height, 0)
    page = process_page(spans, page_num=index + 1, page_bbox=page_bbox)
    if viewport_box_value is not None:
        page.viewport_box, page.rot = viewport_box_value, rot
    return page


def _empty_page_view(index: int, meta: tuple[Any, int]) -> PageView:
    """The page laid out without any text; with the US Letter box if even its own box fails."""
    try:
        return _page_view(index, [], meta)
    except Exception as exc:
        if is_foreign(exc):
            raise
        return _page_view(index, [], (None, 0))


def _no_check() -> None:
    """The budget check of a parse without a budget."""


def _cluster(page: PageView, doc_stats: DocStats) -> None:
    ctx = BlockClusterContext(doc_stats, page.bounds, page.primary_slot, page.lines, page.tertiary_slot)
    page.blocks = cluster_lines_into_blocks(ctx)
    assign_reading_order(page, page.blocks)


def build_pages(
    pdf: Any,
    release_document: Optional[Callable[[], None]] = None,
    max_page_chars: Optional[int] = None,
    budget: Any = None,
    plain_texts: Any = None,
) -> tuple[list[PageView], DocStats]:
    """Every page of the open ``pypdfium2.PdfDocument`` laid out with its blocks in reading order, and the document's statistics.

    ``release_document`` (optional) is called once every page has been read,
    before the layout work: nothing reads ``pdf`` after that. At most
    ``max_page_chars`` glyphs are read per page (None: all). ``budget`` (a
    ``_limits.ParseBudget``, optional) bounds the whole document: see
    ``parse_charlevel_meta``; here its deadline is also checked before every
    page's line and block layout.
    """
    parsed, page_meta = parse_charlevel_meta(pdf, max_page_chars, budget, plain_texts)
    if release_document is not None:
        release_document()
    check = budget.check if budget is not None else _no_check
    pages: list[PageView] = []
    for index, spans in enumerate(parsed):
        check()
        try:
            page = _page_view(index, spans, page_meta[index])
        except Exception as exc:
            if is_foreign(exc):
                raise
            page_failed(index + 1, "line layout", exc)
            page = _empty_page_view(index, page_meta[index])
        parsed[index] = []
        pages.append(page)
    del parsed
    check()
    try:
        doc_stats = compute_doc_stats(pages)
    except Exception as exc:
        if is_foreign(exc):
            raise
        stage_failed("document statistics", exc, "neutral statistics are used")
        doc_stats = compute_doc_stats([])
    for page in pages:
        check()
        # The raw span list is read only by compute_doc_stats, and the page's
        # line list only by the block clustering (the blocks hold the lines).
        page.text = None
        try:
            _cluster(page, doc_stats)
        except Exception as exc:
            if is_foreign(exc):
                raise
            page_failed(page.page_index, "block layout", exc)
            page.blocks = []
            assign_reading_order(page, page.blocks)
        page.lines = []
    return pages, doc_stats
