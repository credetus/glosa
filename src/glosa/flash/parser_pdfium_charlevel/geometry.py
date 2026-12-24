# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Transform matrices, text-object collection, and char-to-object mapping."""

from __future__ import annotations

import ctypes
import math

import pypdfium2.raw as pdfium_c

from .._guard import log

_get_font_name = getattr(pdfium_c, "FPDFFont_GetBaseFontName", None) or pdfium_c.FPDFFont_GetFontName


def _ieee_div(value: float, other_item: float) -> float:
    """IEEE-754 division, no ZeroDivisionError (``0/0 -> NaN``, ``x/±0 -> ±Inf`` with the usual sign rules)."""
    if other_item != 0.0:
        return value / other_item
    if value == 0.0 or value != value:
        return math.nan
    return math.inf if (value > 0.0) == (math.copysign(1.0, other_item) > 0.0) else -math.inf


def _compute_skew(mtx: tuple) -> float:
    """Return the text matrix skew score for an item: ``(b/a)^2 + (c/d)^2`` of its transform, with IEEE division and no zero guard (cardinal rotation -> Inf, upright -> 0). The PDFium object matrix keeps the font size separate, so ``Tf 0`` text still yields finite ratios (degenerate invisible text only)."""
    primary_item, secondary_item, candidate_item, reference_item = mtx
    quad_one = _ieee_div(secondary_item, primary_item)
    quad_two = _ieee_div(candidate_item, reference_item)
    return quad_one * quad_one + quad_two * quad_two


def _obj_rotation(value: float, other_item: float, candidate_item: float, reference_item: float) -> int:
    """Classify a text-object matrix as upright, cardinal rotation, or oblique. Near-cardinal matrices snap to the cardinal bucket; genuinely oblique matrices use the baseline remerge path."""
    x_scale = math.hypot(value, other_item)
    y_scale = math.hypot(candidate_item, reference_item)
    if x_scale < 1e-9 or y_scale < 1e-9:
        return 0
    eps = 1e-3
    if abs(other_item) < eps * x_scale and abs(candidate_item) < eps * y_scale:
        return 0 if value >= 0 else 180
    if abs(value) < eps * x_scale and abs(reference_item) < eps * y_scale:
        return 90 if other_item > 0 else 270
    return -1


def _xf_point(items: tuple, other_item: float, candidate_item: float) -> tuple[float, float]:
    """Apply an (a,b,c,d,e,f) PDF matrix to a point (row-vector convention)."""
    return (items[0] * other_item + items[2] * candidate_item + items[4], items[1] * other_item + items[3] * candidate_item + items[5])


def _compose_mtx(first_matrix: tuple, second_matrix: tuple) -> tuple:
    """Matrix product applying ``m1`` first, then ``m2``."""
    return (
        first_matrix[0] * second_matrix[0] + first_matrix[1] * second_matrix[2],
        first_matrix[0] * second_matrix[1] + first_matrix[1] * second_matrix[3],
        first_matrix[2] * second_matrix[0] + first_matrix[3] * second_matrix[2],
        first_matrix[2] * second_matrix[1] + first_matrix[3] * second_matrix[3],
        first_matrix[4] * second_matrix[0] + first_matrix[5] * second_matrix[2] + second_matrix[4],
        first_matrix[4] * second_matrix[1] + first_matrix[5] * second_matrix[3] + second_matrix[5],
    )


_IDENT_MTX = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

# Form XObjects are entered up to this nesting depth (the reference's cap).
_MAX_FORM_DEPTH = 10
# Page objects (of any type, nested ones included) visited per page, and text
# objects collected per page, before the walk stops. The densest corpus page
# has 825 text objects; a page past these bounds is a decompression or
# Form-fan-out bomb, and its remaining objects are ignored.
MAX_WALK_OBJECTS = 1_000_000
MAX_TEXT_OBJECTS = 100_000


def _iter_text_objs(page_raw, matrix, max_visits: int = MAX_WALK_OBJECTS, page_no=None, budget=None, warn=True):
    """Yield ``(raw_text_obj, ancestor_matrix)`` in stream order, descending into Form XObjects (depth < 10).

    Iterative pre-order walk with an explicit stack (one frame per open Form
    level), so neither nesting nor fan-out can recurse; it stops after
    ``max_visits`` page objects. ``matrix`` is a reusable ``FS_MATRIX`` out
    buffer. The deadline of ``budget`` is checked every 1024 objects. ``warn``: log that it stopped.
    """
    # Frame: [parent form (None: the page), ancestor matrix, depth, next index, object count].
    stack = [[None, _IDENT_MTX, 0, 0, pdfium_c.FPDFPage_CountObjects(page_raw)]]
    visits = 0
    while stack:
        frame = stack[-1]
        parent, anc_mtx, depth, index, object_count = frame
        if index >= object_count:
            stack.pop()
            continue
        frame[3] = index + 1
        visits += 1
        if visits > max_visits:
            if warn:
                log.warning("flash: page %s has more than %d objects; the outline ignores the rest",
                            page_no, max_visits)
            return
        if budget is not None and not visits & 1023:
            budget.check()
        raw = (pdfium_c.FPDFFormObj_GetObject(parent, index) if parent is not None
               else pdfium_c.FPDFPage_GetObject(page_raw, index))
        if not raw:
            continue
        typ = pdfium_c.FPDFPageObj_GetType(raw)
        if typ == pdfium_c.FPDF_PAGEOBJ_TEXT:
            yield raw, anc_mtx
        elif typ == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
            pdfium_c.FPDFPageObj_GetMatrix(raw, matrix)
            font_matrix = (matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f)
            stack.append([raw, _compose_mtx(font_matrix, anc_mtx), depth + 1, 0,
                          pdfium_c.FPDFFormObj_CountObjects(raw)])


def _address(font) -> int:
    """A PDFium handle's address; for an FPDF_FONT, a hashable per-document font identity.

    Read straight from the pointer's buffer: ``ctypes.cast`` would store the
    source pointer in its own ``_objects`` dict, a reference cycle per call.
    """
    return ctypes.c_void_p.from_buffer(font).value or 0


def _collect_text_objs(page, text_page, page_no=None, budget=None) -> list[dict]:
    """Per-page list of (font_handle, fs_raw, matrix_scale_*, bbox, ...) for each text object. Used for bbox-containment lookup. Walks Form XObjects manually in stream order, composing each ancestor form's matrix. Without the composition a scaled or shifted chart's text objects land at the wrong page position and every chart glyph fails the bbox-containment lookup."""
    objects: list[dict] = []
    sz_field = ctypes.c_float(0)
    matrix = pdfium_c.FS_MATRIX()
    font_name_buffer = (ctypes.c_char * 256)()
    bounds_left = ctypes.c_float(0)
    value = ctypes.c_float(0)
    bounds_right = ctypes.c_float(0)
    bounds_top = ctypes.c_float(0)

    for raw_obj, anc_mtx in _iter_text_objs(page.raw, matrix, page_no=page_no, budget=budget):
        if len(objects) >= MAX_TEXT_OBJECTS:
            log.warning("flash: page %s has more than %d text objects; the outline ignores the rest",
                        page_no, MAX_TEXT_OBJECTS)
            break
        font = pdfium_c.FPDFTextObj_GetFont(raw_obj)
        if not font:
            continue
        pdfium_c.FPDFTextObj_GetFontSize(raw_obj, ctypes.byref(sz_field))
        fs_raw = sz_field.value
        pdfium_c.FPDFPageObj_GetMatrix(raw_obj, matrix)
        # Effective (page-space) matrix: the object's own matrix composed with
        # its ancestor forms' -- text extraction folds that ancestor chain into the text matrix.
        matrix_a, matrix_b, matrix_c, matrix_d, _, _ = _compose_mtx(
            (matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f), anc_mtx)
        scale_x = math.sqrt(matrix_a * matrix_a + matrix_b * matrix_b) or 1.0
        scale_y = math.sqrt(matrix_c * matrix_c + matrix_d * matrix_d) or 1.0

        if not pdfium_c.FPDFPageObj_GetBounds(
                raw_obj, ctypes.byref(bounds_left), ctypes.byref(value),
                ctypes.byref(bounds_right), ctypes.byref(bounds_top)):
            continue
        # Bounds include the object's own matrix but not its ancestors'; map
        # the four corners into page space.
        x00, y00 = _xf_point(anc_mtx, bounds_left.value, value.value)
        x01, y01 = _xf_point(anc_mtx, bounds_left.value, bounds_top.value)
        x10, y10 = _xf_point(anc_mtx, bounds_right.value, value.value)
        x11, y11 = _xf_point(anc_mtx, bounds_right.value, bounds_top.value)
        object_left = min(x00, x01, x10, x11)
        object_right = max(x00, x01, x10, x11)
        text = min(y00, y01, y10, y11)
        object_top = max(y00, y01, y10, y11)
        ink_height = max(0.0, object_top - text)
        # text extraction folds Tfs (text font size) + FontMatrix into the text transform
        # so ``hypot(transform[2], transform[3])`` always gives the
        # rendered font size. PDFium splits these and doesn't fold non-identity
        # FontMatrix back. Rendered-font-size fallback chain:
        # raw >= 1.5 and scale > 0 -> raw * scale (normal text)
        # scale >= 1.5 -> scale (Type 3: raw=0.1, ctm=N)
        # raw >= 1.5 -> raw (no scale info)
        # else -> ink_h (Type 3 inside identity ctm)
        if anc_mtx is not _IDENT_MTX and fs_raw > 0 and scale_y > 0:
            # Inside a Form XObject, span merger font size = hypot(trm[2],trm[3])
            # with the form CTM folded in = Tfs * composed scale, exactly
            # (scaled vector-figure case: Tf 0.167 * 72 * form 0.5722 =
            # 6.88 == the heading heuristics' item height; the placeholder chain below
            # would misread it as Type-3-with-fs-in-ctm and emit 41pt boxes
            # that swallow the neighbouring "2.2" heading). The chain stays
            # for top-level objects, for top-level objects.
            fs_eff = fs_raw * scale_y
        elif fs_raw >= 1.5 and scale_y > 0:
            fs_eff = fs_raw * scale_y
        elif scale_y >= 1.5:
            fs_eff = scale_y
        elif fs_raw >= 1.5:
            fs_eff = fs_raw
        else:
            fs_eff = max(1.0, ink_height)
        # PDFium's FS_MATRIX is float32, so a size authored as 9.9pt arrives as
        # 9.89999962; text extraction parses the content stream in float64 and keeps 9.9.
        # Snap back to the shortest decimal so knife-edge font-size comparisons
        # match the content-stream value.
        fs_eff = float(f"{fs_eff:.6g}")
        name = _get_font_name(font, font_name_buffer, 256)
        font_name = (
            bytes(font_name_buffer[:name]).decode("latin-1", errors="replace").rstrip("\x00")
            if name > 1 else ""
        )
        weight = int(pdfium_c.FPDFFont_GetWeight(font))

        objects.append({
            "font": font,
            # Handle address as a hashable per-document font identity; computed
            # once here so per-char consumers never re-cast.
            "font_key": _address(font),
            "fs_raw": fs_raw,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "fs_eff": fs_eff,
            "l": object_left, "r": object_right, "b": text, "t": object_top,
            "area": max(0.0, (object_right - object_left) * (object_top - text)),
            "font_name": font_name,
            "weight": weight,
            # Rotation class of this text object (0/90/180/270, or -1 oblique).
            # text extraction normalises it inside position comparison; the charlevel
            # merger is horizontal-only, so cardinal runs (rotated-sidebar sidebar stamp,
            # chart axis labels) shatter per-glyph and are re-merged by
            # _remerge_rotated; oblique objects go to _remerge_oblique (needs the
            # matrix below for the inverse-rotation projection baseline projection).
            "rot": _obj_rotation(matrix_a, matrix_b, matrix_c, matrix_d),
            "mtx": (matrix_a, matrix_b, matrix_c, matrix_d),
            # Paint (content-stream) order. text extraction emits items in stream
            # order, but PDFium's textpage reorders some segments page-wide;
            # _page_pass2 sorts glyphs by this to restore the item order.
            "page_order": len(objects),
        })
    return objects


# Object index bounds. An object's padded key range is [floor(b) - 6, ceil(t) + 6]
# (the padding makes it a superset of every containment tolerance used, 1 and 5).
_KEY_PAD = 6
# Keys kept around the page view box. Beyond it, lookups scan a side list.
_WINDOW_MARGIN = 64
# The bucket window never spans more keys than this (a page about 11 m tall).
_MAX_WINDOW = 1 << 15
# An object covering more keys than this inside the window goes to the tall
# list instead of one bucket per key. No corpus object comes close (max 366
# keys, a rotated margin stamp); the lookup result is the same either way.
_MAX_SPAN = 256
# Bucket entries kept per page (8 bytes each). Past this, objects go to the
# tall list too, so the index stays within about 32 MB whatever the page holds
# (the corpus needs under 30k); lookups stay exact, only slower, and the
# lookup budget below bounds that.
_MAX_BUCKET_SLOTS = 4_000_000
# Candidate checks allowed per page. The densest corpus page needs 153k, and a
# 100 x 100 grid of one-glyph text objects 5.3M; a page past this budget
# (thousands of text objects stacked at one height) is abandoned instead of
# scanning quadratically. A check costs about 0.1 us, so the budget is a
# couple of seconds, no more than reading a page of max_page_chars glyphs.
MAX_LOOKUP_WORK = 20_000_000


class PageTooComplex(Exception):
    """A page needs more character-to-object lookup work than ``MAX_LOOKUP_WORK``."""


class ObjIndex:
    """Text objects by integer y key, for the per-character containment lookup.

    ``candidates(y)`` returns exactly the objects of the reference's bucket
    ``round(y)`` (every object whose key range ``[floor(b) - 6, ceil(t) + 6]``
    covers that key), in object (paint) order, without its unbounded
    allocation: one bucket per key is kept only inside a window around the page
    view box; an object taller than ``_MAX_SPAN`` keys there (or any object
    once ``_MAX_BUCKET_SLOTS`` bucket entries are used) is kept once in a
    tall list, and an object reaching outside the window is also kept in an
    outside list that serves the keys beyond it. Side-list entries carry their
    exact key range. An object with a NaN bound is left out (no point is ever
    inside it), and infinite bounds give an infinite key range. A NaN query
    finds nothing; an infinite one scans the outside list.
    """

    __slots__ = ("buckets", "low", "high", "tall", "outside", "work", "check", "check_at")

    def __init__(self, objects: list[dict], view_box: tuple | None = None):
        self.buckets: dict[int, list[dict]] = {}
        self.low, self.high = _key_window(view_box)
        self.tall: list[tuple[float, float, dict]] = []
        self.outside: list[tuple[float, float, dict]] = []
        self.work = MAX_LOOKUP_WORK
        self.check = None  # the deadline, looked at every million checks
        self.check_at = MAX_LOOKUP_WORK - 1_000_000
        low, high = self.low, self.high
        buckets = self.buckets
        slots_left = _MAX_BUCKET_SLOTS
        for obj in objects:
            bottom, top = obj["b"], obj["t"]
            if bottom != bottom or top != top or obj["l"] != obj["l"] or obj["r"] != obj["r"]:
                continue
            first = math.floor(bottom) - _KEY_PAD if math.isfinite(bottom) else bottom
            last = math.ceil(top) + _KEY_PAD if math.isfinite(top) else top
            if first > last:
                continue                    # empty key range: in no bucket
            if first < low or last > high:
                self.outside.append((first, last, obj))
            first_in, last_in = max(first, low), min(last, high)
            if first_in > last_in:
                continue
            if last_in - first_in >= _MAX_SPAN or last_in - first_in >= slots_left:
                self.tall.append((first_in, last_in, obj))
                continue
            slots_left -= int(last_in - first_in) + 1
            for key in range(int(first_in), int(last_in) + 1):
                bucket = buckets.get(key)
                if bucket is None:
                    buckets[key] = [obj]
                else:
                    bucket.append(obj)

    def candidates(self, y: float) -> list[dict] | tuple:
        """The objects of key ``round(y)`` in object order (see the class docstring)."""
        if y != y:
            return ()
        key = round(y) if y not in (math.inf, -math.inf) else y
        if self.low <= key <= self.high:
            found = self.buckets.get(key, ())
            work = len(found) + len(self.tall) + 1
            if self.tall:
                tall = [obj for first, last, obj in self.tall if first <= key <= last]
                if tall:
                    found = sorted([*found, *tall], key=_paint_order) if found else tall
        else:
            work = len(self.outside) + 1
            found = [obj for first, last, obj in self.outside if first <= key <= last]
        self.work -= work
        if self.work < self.check_at:
            self.check_at = self.work - 1_000_000
            if self.check is not None:
                self.check()
        if self.work < 0:
            raise PageTooComplex(f"more than {MAX_LOOKUP_WORK} character-to-object checks")
        return found


def _paint_order(obj: dict) -> int:
    return obj["page_order"]


def _key_window(view_box: tuple | None) -> tuple[int, int]:
    """The bucketed key range: the view box's y extent plus a margin, at most ``_MAX_WINDOW`` keys.

    Without a finite view box the window is US Letter's. The window only
    decides where buckets are kept; lookups outside it stay exact.
    """
    y_low, y_high = 0.0, 792.0
    if view_box is not None:
        y0, y1 = view_box[1], view_box[3]
        if math.isfinite(y0) and math.isfinite(y1) and abs(y0) < 1e15 and abs(y1) < 1e15:
            y_low, y_high = min(y0, y1), max(y0, y1)
    low = math.floor(y_low) - _WINDOW_MARGIN
    high = min(math.ceil(y_high) + _WINDOW_MARGIN, low + _MAX_WINDOW - 1)
    return low, high


def _build_obj_index(objects: list[dict], view_box: tuple | None = None) -> ObjIndex:
    """Index text objects by integer y so a per-character lookup scans only nearby baselines (see ``ObjIndex``)."""
    return ObjIndex(objects, view_box)


def _char_render_fs(text_page, char_idx: int) -> float:
    """True per-char rendered size: ``FPDFText_GetMatrix`` folds Tfs and FontMatrix into the rendered text matrix, so ``sqrt(c^2+d^2)`` is the text-item height. Returns 0.0 when the call is unavailable. Read lazily, only when a char is contained by more than one object, since the FFI call is expensive and most chars have a single, unambiguous host object."""
    current_matrix = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFText_GetMatrix(text_page, char_idx, ctypes.byref(current_matrix)):
        return math.sqrt(current_matrix.c * current_matrix.c + current_matrix.d * current_matrix.d)
    return 0.0


def _find_obj_for_char(
    obj_index: ObjIndex, query_origin_x: float, query_origin_y: float, tol: float = 1.0,
    char_fs: float | None = None, text_page=None, char_idx: int | None = None,
) -> dict | None:
    """Bbox containment lookup. When a char falls inside more than one text object, pick the candidate whose effective rendered size matches the char's true per-char matrix size from ``FPDFText_GetMatrix``. That folds Tfs and FontMatrix into the same glyph-to-font attribution used by the text-item reconstruction. This disambiguates overlapping objects such as a large figure-axis label drawn over a smaller heading, and avoids selecting tiny ghost objects that share the same raw textpage font size. Falls back to the PDFium ``fs_raw`` textpage font size and finally to smallest area."""
    first: dict | None = None
    cands: list[dict] | None = None
    for item_value in obj_index.candidates(query_origin_y):
        if (item_value["l"] - tol) <= query_origin_x <= (item_value["r"] + tol) and\
           (item_value["b"] - tol) <= query_origin_y <= (item_value["t"] + tol):
            if first is None:
                first = item_value
            elif cands is None:
                cands = [first, item_value]
            else:
                cands.append(item_value)
    if first is None:
        return None
    if cands is None:
        return first
    char_render = (
        _char_render_fs(text_page, char_idx) if text_page is not None and char_idx is not None
        else 0.0
    )
    if char_render > 0:
        # Match the per-char rendered size (== text extraction font size); area tiebreak.
        return min(
            cands,
            key=lambda item_value: (abs(item_value["fs_eff"] - char_render), item_value["area"]),
        )
    if char_fs is None and text_page is not None and char_idx is not None:
        # Deferred FPDFText_GetFontSize: only this rare branch (multi-candidate
        # AND no per-char matrix) consumes it, so the caller no longer pays the
        # FFI call on every char.
        char_fs = pdfium_c.FPDFText_GetFontSize(text_page, char_idx)
    if char_fs is not None and char_fs > 0:
        # Sort by absolute fs diff first, then smallest area as tiebreak.
        return min(
            cands,
            key=lambda item_value: (abs(item_value["fs_raw"] - char_fs) / max(char_fs, 0.01), item_value["area"]),
        )
    return min(cands, key=lambda item_value: item_value["area"])
