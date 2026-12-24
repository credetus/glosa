# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Whole-document parse driver assembling per-page charlevel spans and metadata.

Everything comes from PDFium: glyph Unicode is ``FPDFText_GetUnicode`` as
reported, and the page view box is PDFium's inherited bounding box. The driver
works on an already-open ``pypdfium2.PdfDocument`` and never closes it.

Pages are isolated: a page that fails to parse (PDFium cannot load it, its
object lookups exceed their budget, or any other error) gets no spans and a
warning, and the document goes on. The one exception is the document-wide
``ParseBudget`` (characters read, wall-clock deadline): ``ParseBudgetExceeded``
abandons the whole parse. Spans whose geometry is not finite or not
sane (beyond ``_MAX_COORD`` or ``_MAX_FONT_SIZE``) are dropped at emission, so
the layout stages only ever see finite, bounded numbers.
"""

from __future__ import annotations

import ctypes
import math
import struct
from collections.abc import Callable
from typing import Any, Optional

import pypdfium2.raw as pdfium_c

from ...errors import is_foreign
from .._guard import page_failed
from .._limits import ParseBudgetExceeded
from ..data import normalized_unicodes
from ..model import Rect, Span
from .char_extract import (
    _accumulate_type3_extents,
    _apply_type3_sizes,
    _extract_raw_chars,
    _finalize_chars,
    _page_view_rect,
    _type3_size_by_font,
    _type3_sized,
)
from .geometry import _compute_skew
from .hidden_text import load_text_page
from .merge import _merge_text_items
from .remerge import _remerge_oblique, _remerge_rotated
from .text_normalize import _DROP_CHARS, _apply_bidi_reordering, _reverse_if_rtl

__all__ = ["parse_charlevel", "parse_charlevel_meta"]

# A span must lie within +/- _MAX_COORD page units and have a font size of at
# most _MAX_FONT_SIZE. The corpus peaks at 812 and 47.8; anything near these
# bounds comes from a degenerate matrix (1e30 scales, inf/NaN products), and
# keeping it would only feed overflowing arithmetic to the layout stages.
_MAX_COORD = 1e6
_MAX_FONT_SIZE = 1e5


def _f32_shortest(value: float) -> float:
    """The shortest decimal (at most 9 significant digits) that rounds to the same float32 as ``value``.

    PDFium reports page boxes as float32 widened to double (``841.8900146484375``);
    the files write short decimals (``841.89``). Snapping back to the shortest
    round-tripping decimal recovers the written number, so the view box and the
    page size derived from it carry no float32 noise. Non-finite values pass through.
    """
    if not math.isfinite(value):
        return value
    for digits in range(1, 10):
        candidate = float(f"{value:.{digits}g}")
        try:
            if struct.unpack("<f", struct.pack("<f", candidate))[0] == value:
                return candidate
        except OverflowError:
            continue
    return value


def _page_bbox(page: Any) -> tuple[float, ...] | None:
    """PDFium's inherited page box (``FPDF_GetPageBoundingBox``: the CropBox clamped to the MediaBox, both inherited through /Parent), snapped to the written decimals; None if PDFium fails."""
    try:
        return tuple(_f32_shortest(float(value)) for value in page.get_bbox())
    except Exception as exc:
        if is_foreign(exc):
            raise
        return None


def _page_meta(page: Any) -> tuple[Any, int]:
    """``(view box, /Rotate)`` of an open page; ``(None, 0)`` parts where PDFium fails."""
    try:
        # The inherited box serves as both MediaBox and CropBox, so a valid box
        # is used as is and a degenerate one falls back to PDFium's own
        # MediaBox/CropBox getters, then US Letter.
        box = _page_bbox(page)
        page_vb = _page_view_rect(page, box, box)  # (x0, y0, x1, y1) page space
    except Exception as exc:
        if is_foreign(exc):
            raise
        page_vb = None                      # no box -> off-page test disabled
    try:
        page_rot = int(page.get_rotation())  # PDFium /Rotate (0/90/180/270)
    except Exception as exc:
        if is_foreign(exc):
            raise
        page_rot = 0
    return page_vb, page_rot


def _safe_page_meta(pdf: Any, page_idx: int) -> tuple[Any, int]:
    """``_page_meta`` of a page whose parse failed, reopened on its own; ``(None, 0)`` if even that fails."""
    try:
        page = pdf[page_idx]
    except Exception as exc:
        if is_foreign(exc):
            raise
        return None, 0
    try:
        return _page_meta(page)
    finally:
        try:
            page.close()
        except Exception as exc:
            if is_foreign(exc):
                raise


def _read_plain(page: Any, text_page: Any, page_idx: int, plain: Any, max_chars: Optional[int], budget: Any) -> None:
    """Put the page's plain text into ``plain`` and charge its characters to ``budget``.

    Read before the layout glyphs, so a page whose layout fails keeps its text.
    """
    try:
        plain.read(page_idx, page, text_page, max_chars, budget)
    except ParseBudgetExceeded:
        raise
    except Exception as exc:
        if is_foreign(exc):
            raise
        page_failed(page_idx + 1, "plain text", exc, "the layout's text is stored instead")


def _page_pass1(
    pdf: Any, page_idx: int, type3_ext: dict, max_chars: Optional[int] = None,
    budget: Any = None, charge: bool = True, plain: Any = None,
) -> tuple[Any, list[dict], Any, int]:
    """Pass-1 body for ONE page: extract raw chars and accumulate Type-3 extents into ``type3_ext``.

    Returns ``(page, raw_chars, page_vb, page_rot)``. The PAGE is returned still
    open; the caller owns closing it (pages with Type-3 sized glyphs are held
    open until their pass 2 is done; see ``parse_charlevel_meta``). On an error
    the page is closed and the error propagates; ``type3_ext`` is only updated
    once every char of the page has been read. ``budget`` and ``charge``: see
    ``_extract_raw_chars``. A page with a /Rotate whose text is upright once it is applied
    is turned (``_turn_page``) and read again.
    """
    def read(page: Any, plain: Any, charge: bool) -> tuple[list[dict], Any, int]:
        page_vb, page_rot = _page_meta(page)
        text_page = load_text_page(pdf, page_idx, page, budget)
        try:
            if plain is not None:
                _read_plain(page, text_page, page_idx, plain, max_chars, budget)
                charge = False  # the same characters, counted once
            raw_chars, _ = _extract_raw_chars(
                page, text_page.raw, page_vb, max_chars, budget, charge, page_idx + 1)
        finally:
            text_page.close()
        return raw_chars, page_vb, page_rot

    page = pdf[page_idx]
    try:
        raw_chars, page_vb, page_rot = read(page, plain, charge)
        if page_rot and page_vb and _reads_upright(raw_chars, page_rot):
            turn_back = _turn_page(page, page_vb, page_rot)
            if turn_back is not None:
                unturned, page = page, None
                took = True
                try:
                    del raw_chars
                    page = pdf[page_idx]
                    raw_chars, page_vb, page_rot = read(page, None, False)  # its /Rotate is 0 now
                    took = _reads_upright(raw_chars, 0)
                finally:
                    turn_back(took)
                    unturned.close()
                if not took:  # a stray Q at the start of the content ended the turn
                    del raw_chars
                    page.close()
                    page = None
                    page = pdf[page_idx]
                    raw_chars, page_vb, page_rot = read(page, None, False)
        _accumulate_type3_extents(raw_chars, type3_ext)
    except BaseException:
        if page is not None:
            page.close()
        raise
    return page, raw_chars, page_vb, page_rot


def _reads_upright(raw_chars: list[dict], rotation: int) -> bool:
    """Whether most of the page's glyphs stand upright once the page is turned by its /Rotate."""
    turned = sum(char["obj"]["rot"] == rotation for char in raw_chars)
    return turned * 2 > len(raw_chars)


def _turn_page(page: Any, view_box: tuple, rotation: int) -> Optional[Callable[..., None]]:
    """Turn the content of the loaded document's page by its /Rotate and set that to 0.

    The layout stages read upright text only, and a landscape page is commonly a portrait
    one with turned text and a /Rotate. The page has to be loaded again to see the change;
    the file is not touched. Returns the function that turns it back, None when it did not
    work: other pages may share the page's list of content streams, which PDFium edits in
    place, and the document may be the caller's.
    """
    x0, y0, x1, y1 = view_box
    turn, back = {
        90: ((0, -1, 1, 0, -y0, x1), (0, 1, -1, 0, x1, y0)),
        180: ((-1, 0, 0, -1, x1, y1), (-1, 0, 0, -1, x1, y1)),
        270: ((0, 1, -1, 0, y1, -x0), (0, -1, 1, 0, x0, y1)),
    }.get(rotation, (None, None))
    if turn is None or not pdfium_c.FPDFPage_TransFormWithClip(page, pdfium_c.FS_MATRIX(*turn), None):
        return None
    boxes = [
        (pdfium_c.FPDFPage_SetMediaBox, _own_box(page, pdfium_c.FPDFPage_GetMediaBox) or view_box),
        (pdfium_c.FPDFPage_SetCropBox, _own_box(page, pdfium_c.FPDFPage_GetCropBox) or view_box),
    ]
    width, height = (x1 - x0, y1 - y0) if rotation == 180 else (y1 - y0, x1 - x0)
    for set_box, _ in boxes:
        set_box(page, 0, 0, width, height)
    pdfium_c.FPDFPage_SetRotation(page, 0)

    def turn_back(content: bool = True) -> None:
        if content:
            pdfium_c.FPDFPage_TransFormWithClip(page, pdfium_c.FS_MATRIX(*back), None)
        for set_box, box in boxes:
            set_box(page, *box)
        pdfium_c.FPDFPage_SetRotation(page, rotation // 90)

    return turn_back


def _own_box(page: Any, get_box: Any) -> Optional[tuple]:
    """A box of the page's own (left, bottom, right, top); None when it inherits one or has none."""
    sides = [ctypes.c_float() for _ in range(4)]
    return tuple(s.value for s in sides) if get_box(page, *map(ctypes.byref, sides)) else None


def _page_pass2(raw_chars: list[dict], page_vb: Any, size_by_font: dict) -> list[dict]:
    """Pass-2 body for ONE page: apply the document-wide Type-3 sizes, restore paint order, finalize glyph widths, run the text merger."""
    _apply_type3_sizes(raw_chars, size_by_font)
    # Text extraction emits glyphs in CONTENT-STREAM (paint) order; PDFium's
    # textpage reorders whole segments page-wide (margin labels or "Section N"
    # arrive at a different point of the char stream than their show ops).
    # obj["page_order"] is the object's stream position (objects parse
    # sequentially, incl. the Form XObject walk), so sorting real glyphs by it
    # restores processing order for the merger. GENERATED chars (PDFium's
    # synthetic layout whitespace) keep no position of their own: their
    # geometric object lookup can land on the WRONG object (a multi-column
    # "4 | Super | vision" heading puts the '4'->'S' gap space inside the
    # 'vision' object, which would re-emit it mid-word as "Super vision"), so
    # each one stays glued behind the real glyph that precedes it in textpage order.
    keys: list[tuple] = [()] * len(raw_chars)
    last_key = None
    lead_gens: list[int] = []
    for key_value, candidate_item in enumerate(raw_chars):
        if candidate_item["is_gen"]:
            if last_key is None:
                lead_gens.append(key_value)
            else:
                keys[key_value] = (last_key[0], last_key[1], 1, key_value)
        else:
            last_key = (candidate_item["obj"]["page_order"], candidate_item["i"])
            keys[key_value] = (last_key[0], last_key[1], 0, key_value)
    for key_value in lead_gens:
        keys[key_value] = (-1, -1, 1, key_value)
    raw_chars[:] = [raw_chars[key_value] for key_value in sorted(range(len(raw_chars)), key=keys.__getitem__)]
    fin = _finalize_chars(raw_chars)
    merged = _merge_text_items(fin, page_vb)
    merged = _remerge_rotated(merged)   # collapse cardinal-rotated per-glyph shards
    return _remerge_oblique(merged, fin)  # oblique objects: inverse-rotation projection re-merge


def _sane_geometry(item: dict) -> bool:
    """Whether a merged chunk's box and font size are finite and within the sanity bounds (NaN fails every test)."""
    limit = _MAX_COORD
    return (
        -limit <= item["left"] <= limit and -limit <= item["right"] <= limit
        and -limit <= item["top"] <= limit and -limit <= item["bottom"] <= limit
        and 0.0 <= item["fs"] <= _MAX_FONT_SIZE
    )


def _page_spans(raw: list[dict]) -> list[Span]:
    """Final emission for ONE page: merged chunks -> ``Span`` objects.

    A chunk with a non-finite or out-of-bounds box or font size is dropped (see
    ``_sane_geometry``); a NaN skew becomes +inf, the score of rotated text.
    """
    table = normalized_unicodes()
    spans: list[Span] = []
    for item in raw:
        if not _sane_geometry(item):
            continue
        # Each item["str"] piece is one glyph's Unicode (or a synthesized
        # space), so the normalized-Unicode table is looked up per piece: a
        # multi-code-point value is left intact when the whole-piece lookup
        # misses. The lookup is wrapped in the RTL ligature reversal, which
        # reverses a multi-char Arabic/Hebrew ligature value.
        joined = "".join(_reverse_if_rtl(table.get(piece, piece)) for piece in item["str"])
        # The joined item text then runs the bidi pass on top of the per-glyph
        # reversal (pass-through for LTR text).
        joined = _apply_bidi_reordering(joined, -1, False)
        text = joined.translate(_DROP_CHARS)
        if not text:
            continue
        skew = _compute_skew(item.get("mtx0") or item["obj"]["mtx"])
        if skew != skew:
            skew = math.inf
        spans.append(
            Span(
                bbox=Rect(item["left"], item["right"], item["top"], item["bottom"]),
                text=text,
                font_name_raw=item["font_name"],
                # The font size is taken once at the item's first glyph: the
                # merger breaks a chunk on any size change, so chunk["fs"] is it.
                font_size=item["fs"],
                # Bold is decided from the font name downstream; a weight-based
                # flag here would over-bold Demi/Medium math faces.
                bold=False,
                italic=False,
                # Skew score (b/a)^2 + (c/d)^2 of the FIRST glyph's object matrix
                # (IEEE: cardinal rotation -> Inf, upright -> 0); a standalone
                # synthetic space carries no mtx0 and uses its object's matrix.
                skew=skew,
            )
        )
    return spans


def parse_charlevel_meta(
    pdf: Any, max_page_chars: Optional[int] = None, budget: Any = None,
    plain_texts: Any = None,
) -> tuple[list[list[Span]], list[tuple[Any, int]]]:
    """Spans per page plus ``(view box, /Rotate)`` per page for an open ``pypdfium2.PdfDocument``.

    Pages are parsed one at a time and closed at once, so memory holds one
    page's chars, not the whole document's. The one cross-page input is the
    document-wide identity-matrix Type-3 extent union (``type3_ext``): each
    Type-3 font is sized once over every glyph it renders anywhere. A page
    carrying chars ``_apply_type3_sizes`` may resize is therefore held open
    with its chars dropped, and re-extracted once the union is complete. Held
    pages stay open to the end: ``type3_ext``/``size_by_font`` key on the raw
    FPDF_FONT pointer VALUE, and PDFium frees a font once the last page using it
    closes, so a later page's (different) font could be allocated at the same
    address and merge two fonts' extent bins. Pages closed early carry no such
    chars, so their fonts never key the union.

    The document itself is left open (the caller owns it). At most
    ``max_page_chars`` textpage chars are read per page (None: all). A page
    whose parse raises keeps its view box when PDFium can still read it, gets
    no spans, and is reported with ``_guard.page_failed``.

    ``budget`` (a ``_limits.ParseBudget``, optional) counts every page's chars
    once (a held page's second read is not counted again) and its deadline is
    checked before every page and within each page's char loop;
    ``ParseBudgetExceeded`` is never contained by the page isolation: it
    closes the held pages and propagates.
    """
    n_pages = len(pdf)
    check = budget.check if budget is not None else None
    out: list[list[Span]] = [[] for _ in range(n_pages)]
    page_meta: list[tuple[Any, int]] = [(None, 0)] * n_pages
    type3_ext: dict = {}
    held: dict[int, Any] = {}
    if plain_texts is not None:
        plain_texts.expect(n_pages)
    try:
        for page_idx in range(n_pages):
            if check is not None:
                check()
            try:
                page, raw_chars, page_vb, page_rot = _page_pass1(
                    pdf, page_idx, type3_ext, max_page_chars, budget, plain=plain_texts
                )
            except ParseBudgetExceeded:
                raise
            except Exception as exc:
                if is_foreign(exc):
                    raise
                page_failed(page_idx + 1, "parsing", exc)
                page_meta[page_idx] = _safe_page_meta(pdf, page_idx)
                continue
            page_meta[page_idx] = (page_vb, page_rot)
            if any(_type3_sized(char) for char in raw_chars):
                held[page_idx] = page
                continue
            try:
                out[page_idx] = _page_spans(_page_pass2(raw_chars, page_vb, {}))
            except ParseBudgetExceeded:
                raise
            except Exception as exc:
                if is_foreign(exc):
                    raise
                page_failed(page_idx + 1, "text merging", exc)
            finally:
                page.close()
            del raw_chars
        if held:
            size_by_font = _type3_size_by_font(type3_ext)
            for page_idx in held:
                if check is not None:
                    check()
                try:
                    page, raw_chars, page_vb, _page_rot = _page_pass1(
                        pdf, page_idx, {}, max_page_chars, budget, charge=False
                    )
                except ParseBudgetExceeded:
                    raise
                except Exception as exc:
                    if is_foreign(exc):
                        raise
                    page_failed(page_idx + 1, "parsing", exc)
                    continue
                try:
                    out[page_idx] = _page_spans(_page_pass2(raw_chars, page_vb, size_by_font))
                except ParseBudgetExceeded:
                    raise
                except Exception as exc:
                    if is_foreign(exc):
                        raise
                    page_failed(page_idx + 1, "text merging", exc)
                finally:
                    page.close()
                del raw_chars
    finally:
        for page in held.values():
            try:
                page.close()
            except Exception as exc:
                if is_foreign(exc):
                    raise
    return out, page_meta


def parse_charlevel(pdf: Any, max_page_chars: Optional[int] = None, budget: Any = None) -> list[list[Span]]:
    """Spans per page only (drops the per-page view-box metadata)."""
    return parse_charlevel_meta(pdf, max_page_chars, budget)[0]
