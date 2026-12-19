"""Flash engine hardening: hostile PDFs finish in bounded time with no escaping exception.

The hostile documents are hand-written raw PDF bytes (no PDF library): huge and
non-finite matrices and coordinates, thousands of tiny text objects, very long
lines, deeply nested and cyclic form XObjects, thousands of bookmarks with
absurd titles and levels, and corrupt or truncated data. The rewritten hot
paths (object index, dot-leader scanner, number grammar, fuzzy block
comparison, iterative tree walks, bisection lookups, the similarity
prefilter) are checked against the recursive or quadratic reference code they
replace.
"""

from __future__ import annotations

import ctypes
import difflib
import logging
import math
import random
import re
import sys
import time
import zlib
from types import SimpleNamespace

import pypdfium2
import pypdfium2.raw as pdfium_c
import pytest

from glosa.config import Limits
from glosa.errors import DocumentRejected
from glosa.flash import extract_toc

# A hostile case passes when it finishes within this many seconds (each takes
# well under two locally; the margin absorbs slow CI machines).
TIME_LIMIT = 8.0

SECRET = "Confidential-Body-Text-7Q"

# --------------------------------------------------------------------------- #
# Raw PDF builder
# --------------------------------------------------------------------------- #

HUGE = b"1" + b"0" * 30 + b".0"  # 1e30 as a real: PDFium reads an overflowing integer literal as 0
OVER = b"1" + b"0" * 40 + b".0"  # 1e40: inf once PDFium stores it as float32
BIG_CM = b"1000000000.0 0 0 1000000000.0 0 0 cm " * 5  # a 1e45 CTM scale: inf in float32


def build_pdf(objs: dict[int, bytes], root: int = 1) -> bytes:
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += b"%d 0 obj\n" % num + objs[num] + b"\nendobj\n"
    xref = len(out)
    size = max(objs) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for num in range(1, size):
        out += (b"%010d 00000 n \n" % offsets[num]) if num in offsets else b"0000000000 65535 f \n"
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, root, xref)
    return bytes(out)


def stream(data: bytes, extra: bytes = b"", *, length: int | None = None) -> bytes:
    n = len(data) if length is None else length
    return b"<< /Length %d %s>>\nstream\n" % (n, extra) + data + b"\nendstream"


def document(
    contents: list[bytes],
    *,
    mediabox: bytes = b"[0 0 612 792]",
    xobjects: dict[bytes, int] | None = None,
    extra: dict[int, bytes] | None = None,
    outlines: int | None = None,
    raw_streams: list[bytes] | None = None,
) -> bytes:
    """Pages with one content stream each (objects 10, 12, ...); 1-3 are catalog, page tree, Helvetica."""
    objs: dict[int, bytes] = {}
    kids = b" ".join(b"%d 0 R" % (10 + 2 * i) for i in range(len(contents)))
    catalog = b"<< /Type /Catalog /Pages 2 0 R"
    if outlines is not None:
        catalog += b" /Outlines %d 0 R" % outlines
    objs[1] = catalog + b" >>"
    objs[2] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(contents))
    objs[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    xo = b""
    if xobjects:
        xo = b" /XObject << " + b" ".join(b"/%s %d 0 R" % (k, v) for k, v in xobjects.items()) + b" >>"
    for i, content in enumerate(contents):
        num = 10 + 2 * i
        objs[num] = (b"<< /Type /Page /Parent 2 0 R /MediaBox %s /Resources << /Font << /F1 3 0 R >>%s >>"
                     b" /Contents %d 0 R >>" % (mediabox, xo, num + 1))
        objs[num + 1] = raw_streams[i] if raw_streams else stream(content)
    if extra:
        objs.update(extra)
    return build_pdf(objs)


def text(x: float, y: float, s: str, size: float = 12) -> bytes:
    esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return b"BT /F1 %s Tf %s %s Td (%s) Tj ET\n" % (
        str(size).encode(), str(x).encode(), str(y).encode(), esc.encode("latin-1"))


def normal_page(title: str = "1 Introduction", body: str = "This is body line") -> bytes:
    parts = [text(72, 720, title, 18)]
    y = 690
    for i in range(30):
        parts.append(text(72, y, f"{body} {i} of a normal page with ordinary words in it.", 10))
        y -= 14
    return b"".join(parts)


def bookmark_outline(titles: list[bytes], pages: list[int], first: int = 1000, outlines: int = 999,
                     levels: list[int] | None = None) -> dict[int, bytes]:
    """Outline objects for ``titles`` (raw literal-string bytes) pointing at 0-based ``pages``, nested by ``levels`` (1-based)."""
    levels = levels or [1] * len(titles)
    parents: list[int] = []
    children: dict[int, list[int]] = {outlines: []}
    stack: list[tuple[int, int]] = []
    for i, level in enumerate(levels):
        num = first + i
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else outlines
        parents.append(parent)
        children.setdefault(parent, []).append(num)
        children.setdefault(num, [])
        stack.append((level, num))
    objs: dict[int, bytes] = {}
    position = {num: pos for kids in children.values() for pos, num in enumerate(kids)}
    for i, title in enumerate(titles):
        num = first + i
        siblings = children[parents[i]]
        pos = position[num]
        fields = [b"/Title (%s)" % title, b"/Parent %d 0 R" % parents[i],
                  b"/Dest [%d 0 R /XYZ 0 792 0]" % (10 + 2 * pages[i])]
        if pos > 0:
            fields.append(b"/Prev %d 0 R" % siblings[pos - 1])
        if pos + 1 < len(siblings):
            fields.append(b"/Next %d 0 R" % siblings[pos + 1])
        if children[num]:
            fields.append(b"/First %d 0 R /Last %d 0 R /Count %d" % (children[num][0], children[num][-1], len(children[num])))
        objs[num] = b"<< " + b" ".join(fields) + b" >>"
    top = children[outlines]
    objs[outlines] = b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>" % (top[0], top[-1], len(top))
    return objs


def run(data: bytes, **kwargs):
    """``extract_toc`` on in-memory PDF bytes; ``(result, seconds)``."""
    start = time.perf_counter()
    pdf = pypdfium2.PdfDocument(data)
    try:
        result = extract_toc(pdf, **kwargs)
    finally:
        pdf.close()
    return result, time.perf_counter() - start


def tree_nodes(nodes: list[dict]) -> list[tuple[dict, int]]:
    """(node, depth) pairs in preorder."""
    out = []
    stack = [(node, 1) for node in reversed(nodes)]
    while stack:
        node, depth = stack.pop()
        out.append((node, depth))
        stack.extend((child, depth + 1) for child in reversed(node.get("nodes", [])))
    return out


def assert_no_document_text(caplog, *fragments: str) -> None:
    for record in caplog.records:
        message = record.getMessage()
        for fragment in fragments:
            assert fragment not in message


# --------------------------------------------------------------------------- #
# Hostile documents end to end
# --------------------------------------------------------------------------- #


def test_huge_font_matrix_and_font_size() -> None:
    pages = [
        b"BT /F1 12 Tf " + HUGE + b" 0 0 " + HUGE + b" 100 400 Tm (Huge matrix) Tj ET\n" + normal_page(),
        b"BT /F1 " + HUGE + b" Tf 100 400 Td (Huge font size) Tj ET\n" + normal_page(),
        b"BT /F1 " + OVER + b" Tf 100 400 Td (Infinite font size) Tj ET\n" + normal_page(),
        b"BT /F1 12 Tf " + OVER + b" 0 0 " + OVER + b" 100 400 Tm (Infinite matrix) Tj ET\n" + normal_page(),
        b"BT /F1 12 Tf 0.000001 0 0 " + HUGE + b" 100 400 Tm (Tall thin) Tj ET\n" + normal_page(),
    ]
    result, seconds = run(document(pages))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 5
    # The ordinary text around the degenerate objects survives.
    assert all("body line 29" in page for page in result["page_texts"])


def test_nonfinite_and_huge_coordinates() -> None:
    pages = [
        b"q " + BIG_CM + b"BT /F1 12 Tf 1 0 0 1 0.001 0.001 Tm (Inf CTM) Tj ET Q\n" + normal_page(),
        b"q " + BIG_CM + b"0 0 0 0 0 0 cm BT /F1 12 Tf 1 0 0 1 1 1 Tm (NaN CTM) Tj ET Q\n" + normal_page(),
        b"q 1 0 0 1 0 -" + HUGE + b" cm 1 0 0 " + HUGE + b" 0 0 cm BT /F1 12 Tf 1 0 0 1 10 1 Tm (Tall) Tj ET Q\n" + normal_page(),
        b"BT /F1 12 Tf 1 0 0 1 " + HUGE + b" " + HUGE + b" Tm (Far away) Tj ET\n" + normal_page(),
        b"BT /F1 12 Tf 1 0 0 1 -" + HUGE + b" -" + HUGE + b" Tm (Far negative) Tj ET\n" + normal_page(),
        b"BT /F1 12 Tf 1 0 0 1 100 " + OVER + b" Tm (Infinite y) Tj ET\n" + normal_page(),
        OVER + b" 0 0 " + OVER + b" 0 0 cm BT /F1 12 Tf 0 0 0 0 100 100 Tm (NaN from inf times zero) Tj ET\n" + normal_page(),
        b"1 0 0 1 " + OVER + b" -" + OVER + b" cm BT /F1 12 Tf 1 0 0 1 -" + OVER + b" " + OVER + b" Tm (inf minus inf) Tj ET\n",
    ]
    result, seconds = run(document(pages))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 8
    assert all("body line 29" in page for page in result["page_texts"][:6])


@pytest.mark.parametrize("mediabox", [
    b"[0 0 " + HUGE + b" " + HUGE + b"]",
    b"[-" + OVER + b" -" + OVER + b" " + OVER + b" " + OVER + b"]",
    b"[0 0 0 0]",
    b"[612 792 0 0]",
])
def test_degenerate_media_boxes(mediabox: bytes) -> None:
    result, seconds = run(document([normal_page(), normal_page("2 Next")], mediabox=mediabox))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 2


@pytest.mark.parametrize("layout", ["grid", "line", "stacked"])
def test_ten_thousand_tiny_text_objects(layout: str) -> None:
    parts = []
    for i in range(10_000):
        if layout == "grid":
            parts.append(b"BT /F1 4 Tf %.2f %.2f Td (a) Tj ET\n" % (20 + (i % 100) * 5.7, 760 - (i // 100) * 7.3))
        elif layout == "line":
            parts.append(b"BT /F1 1 Tf %.4f 400 Td (a) Tj ET\n" % (10 + i * 0.059))
        else:
            parts.append(b"BT /F1 10 Tf 300 400 Td (a) Tj ET\n")
    result, seconds = run(document([b"".join(parts)]))
    assert seconds < TIME_LIMIT
    if layout == "grid":
        # 10,000 one-glyph objects in a dense grid stay within the lookup budget.
        assert result["page_texts"][0].count("a") > 5_000


def test_lookup_budget_abandons_only_the_page(monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry, "MAX_LOOKUP_WORK", 200_000)
    # 2,000 non-overlapping glyph objects on one baseline: every glyph's lookup
    # scans all of them (4M checks, past the lowered budget).
    dense = b"".join(b"BT /F1 0.25 Tf %.3f 400 Td (a) Tj ET\n" % (50 + i * 0.25) for i in range(2_000))
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, seconds = run(document([dense, normal_page(body=SECRET)]))
    assert seconds < TIME_LIMIT
    assert result["page_texts"][0] == ""
    assert SECRET in result["page_texts"][1]
    messages = [record.getMessage() for record in caplog.records]
    assert any("page 1: parsing failed (PageTooComplex" in message for message in messages)
    assert_no_document_text(caplog, SECRET)


def test_text_object_cap(monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry, "MAX_TEXT_OBJECTS", 50)
    page = b"".join(text(20 + (i % 20) * 28, 700 - (i // 20) * 14, f"w{i}", 10) for i in range(200))
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, seconds = run(document([page]))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 1
    assert any("more than 50 text objects" in record.getMessage() for record in caplog.records)


def test_very_long_single_lines() -> None:
    n = 20_000
    pages = [
        b"BT /F1 0.5 Tf 1 0 0 1 10 400 Tm (" + b"word " * (n // 5) + b") Tj ET\n",
        b"BT /F1 0.5 Tf 1 0 0 1 10 400 Tm (" + b"." * n + b"x) Tj ET\n",
        b"BT /F1 0.5 Tf 1 0 0 1 10 400 Tm (" + b". " * (n // 2) + b"x) Tj ET\n" + text(10, 390, "5", 0.5),
    ]
    result, seconds = run(document(pages))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 3


def test_dot_leader_table_of_contents() -> None:
    parts = []
    y = 780.0
    for i in range(60):
        parts.append(b"BT /F1 0.8 Tf 10 %.2f Td (Section %d " % (y, i) + b". " * 400 + b"x) Tj ET\n")
        parts.append(b"BT /F1 0.8 Tf 600 %.2f Td (%d) Tj ET\n" % (y, i + 1))
        y -= 1.9
    result, seconds = run(document([b"".join(parts)]))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 1


def nested_forms(depth: int, cyclic: bool = False) -> bytes:
    extra: dict[int, bytes] = {}
    base = 100
    for level in range(depth):
        body = b"BT /F1 9 Tf 50 %d Td (Form level %d) Tj ET\n" % (700 - level * 10, level)
        resources = b"/Font << /F1 3 0 R >>"
        if level + 1 < depth:
            body += b"q 1 0 0 1 1 -1 cm /Fx Do Q\n"
            resources += b" /XObject << /Fx %d 0 R >>" % (base + level + 1)
        elif cyclic:
            body += b"/Fx Do\n"
            resources += b" /XObject << /Fx %d 0 R >>" % base
        extra[base + level] = stream(
            body, b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << %s >> " % resources)
    return document([b"/Fx Do\n" + normal_page()], xobjects={b"Fx": base}, extra=extra)


@pytest.mark.parametrize("variant", ["deep", "cyclic", "self"])
def test_nested_and_cyclic_form_xobjects(variant: str) -> None:
    if variant == "self":
        extra = {100: stream(b"BT /F1 9 Tf 50 700 Td (loop) Tj ET\n/Fx Do\n",
                             b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] "
                             b"/Resources << /Font << /F1 3 0 R >> /XObject << /Fx 100 0 R >> >> ")}
        data = document([b"/Fx Do\n" + normal_page()], xobjects={b"Fx": 100}, extra=extra)
    else:
        data = nested_forms(200 if variant == "deep" else 60, cyclic=variant == "cyclic")
    result, seconds = run(data)
    assert seconds < TIME_LIMIT
    assert "body line 29" in result["page_texts"][0]


def _address(handle) -> int:
    return ctypes.cast(handle, ctypes.c_void_p).value or 0


def _recursive_text_objs(page_raw, parent, anc_mtx, depth, matrix, out):
    """The recursive Form XObject walk the iterative one replaced (reference)."""
    from glosa.flash.parser_pdfium_charlevel.geometry import _compose_mtx

    count = pdfium_c.FPDFFormObj_CountObjects(parent) if parent is not None else pdfium_c.FPDFPage_CountObjects(page_raw)
    for index in range(count):
        raw = (pdfium_c.FPDFFormObj_GetObject(parent, index) if parent is not None
               else pdfium_c.FPDFPage_GetObject(page_raw, index))
        if not raw:
            continue
        typ = pdfium_c.FPDFPageObj_GetType(raw)
        if typ == pdfium_c.FPDF_PAGEOBJ_TEXT:
            out.append((_address(raw), anc_mtx))
        elif typ == pdfium_c.FPDF_PAGEOBJ_FORM and depth < 10:
            pdfium_c.FPDFPageObj_GetMatrix(raw, matrix)
            form = (matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f)
            _recursive_text_objs(page_raw, raw, _compose_mtx(form, anc_mtx), depth + 1, matrix, out)


def test_iterative_form_walk_matches_recursive_reference() -> None:
    from glosa.flash.parser_pdfium_charlevel.geometry import _IDENT_MTX, _iter_text_objs

    pdf = pypdfium2.PdfDocument(nested_forms(14))
    try:
        page = pdf[0]
        try:
            matrix = pdfium_c.FS_MATRIX()
            expected: list = []
            _recursive_text_objs(page.raw, None, _IDENT_MTX, 0, matrix, expected)
            got = [(_address(raw), mtx) for raw, mtx in _iter_text_objs(page.raw, matrix)]
        finally:
            page.close()
    finally:
        pdf.close()
    assert got == expected
    # Forms 0..9 (the depth cap) and the page's own 31 lines.
    assert len(got) == 10 + 31


def test_many_bookmarks_with_absurd_titles() -> None:
    pages = [normal_page(f"{i + 1} Chapter number {i + 1}") for i in range(30)]
    titles = []
    for i in range(5_000):
        title = b"T%d " % i + (b"\\376\\377" if i % 7 == 0 else b"") + b"A$b\\(c\\)[d]\\\\ " * 25
        if i % 5 == 0:
            title = b"\x01\x02\x03" + b"x" * 300
        titles.append(title)
    data = document(pages, extra=bookmark_outline(titles, [i % 30 for i in range(5_000)]), outlines=999)
    result, seconds = run(data)
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 30


def test_deeply_nested_bookmarks() -> None:
    pages = [normal_page(f"{i + 1} Chapter {i + 1}") for i in range(30)]
    n = 5_000
    titles = [b"Level %d " % i + b"y" * 200 for i in range(n)]
    data = document(pages, extra=bookmark_outline(titles, [min(i, 29) for i in range(n)], levels=list(range(1, n + 1))),
                    outlines=999)
    result, seconds = run(data)
    assert seconds < TIME_LIMIT
    assert all(depth <= 16 for _, depth in tree_nodes(result["structure"]))


def test_cyclic_bookmarks() -> None:
    pages = [normal_page(f"{i + 1} Chapter {i + 1}") for i in range(5)]
    extra = {
        999: b"<< /Type /Outlines /First 1000 0 R /Last 1001 0 R /Count 2 >>",
        1000: b"<< /Title (A) /Dest [10 0 R /XYZ 0 792 0] /Parent 999 0 R /Next 1001 0 R /First 1000 0 R >>",
        1001: b"<< /Title (B) /Dest [12 0 R /XYZ 0 792 0] /Parent 999 0 R /Next 1000 0 R /Prev 1000 0 R >>",
    }
    result, seconds = run(document(pages, extra=extra, outlines=999))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 5


def _bookmarked_document(title_len: int = 1_000) -> bytes:
    rng = random.Random(7)
    pages = [normal_page(f"{i + 1} Part {i + 1}") for i in range(40)]
    titles, levels = [], []
    for i in range(40):
        word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(9))
        titles.append(((word + " ") * (title_len // 10 + 1))[:title_len].encode())
        levels.append(1 if i % 5 == 0 else 2)
    return document(pages, extra=bookmark_outline(titles, list(range(40)), levels=levels), outlines=999)


def test_bookmark_titles_are_capped() -> None:
    result, seconds = run(_bookmarked_document())
    assert seconds < TIME_LIMIT
    assert result["toc_source"] == "bookmarks"
    nodes = tree_nodes(result["structure"])
    assert len(nodes) >= 40
    long_titles = [node["title"] for node, _ in nodes if len(node["title"]) > 100]
    assert len(long_titles) == 40
    assert all(len(title) == 300 and title.endswith("\u2026") for title in long_titles)

    # Titles within the cap are untouched.
    result, _ = run(_bookmarked_document(title_len=80))
    assert sorted(len(node["title"]) for node, _ in tree_nodes(result["structure"]))[-1] <= 80


def test_bookmark_count_cap() -> None:
    from glosa.flash.embedded_toc import read_bookmarks

    data = _bookmarked_document(title_len=50)
    pdf = pypdfium2.PdfDocument(data)
    try:
        assert len(read_bookmarks(pdf)) == 40
        assert len(read_bookmarks(pdf, 7)) == 7
        capped = read_bookmarks(pdf, None, 20)
        assert all(len(entry["title"]) == 20 and entry["title"].endswith("\u2026") for entry in capped)
    finally:
        pdf.close()
    # Two bookmarks are too few to use: the detected outline is kept.
    result, _ = run(data, limits=Limits(max_bookmarks=2))
    assert result["toc_source"] == "detected"


def test_corrupt_streams() -> None:
    good = normal_page()
    packed = zlib.compress(good)
    raws = [
        stream(b"x\x9c" + b"\x00garbage" * 50, b"/Filter /FlateDecode "),
        stream(packed[: len(packed) // 2], b"/Filter /FlateDecode "),
        stream(good[: len(good) // 3], length=len(good) * 4),
        stream(b"BT /F1 12 Tf 100 700 Td (unterminated string) Tj ET BT /F1 12 Tf (((((( " + b"[" * 5000),
        stream(good),
    ]
    result, seconds = run(document([b""] * len(raws), raw_streams=raws))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 5
    assert "body line 29" in result["page_texts"][4]


def test_damaged_file_keeps_readable_pages(caplog) -> None:
    full = document([normal_page(f"{i} Section", body=SECRET) for i in range(1, 9)])
    damaged = full[: int(len(full) * 0.4)] + full[int(len(full) * 0.6):]  # a hole: stale xref, lost pages
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, seconds = run(damaged)
    assert seconds < TIME_LIMIT
    texts = result["page_texts"]
    assert len(texts) == 8
    assert "" in texts and SECRET in texts[0] and SECRET in texts[-1]
    assert any("parsing failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_unopenable_file_is_rejected(tmp_path) -> None:
    full = document([normal_page(f"{i} Section") for i in range(1, 9)])
    path = tmp_path / "truncated.pdf"
    path.write_bytes(full[: int(len(full) * 0.6)])
    with pytest.raises(DocumentRejected):
        extract_toc(path)


def test_many_pages() -> None:
    pages = [text(72, 770, "Running header text", 8) + text(72, 700, f"{i + 1} Heading {i + 1}", 14)
             + text(72, 680, "Body text line for this page with words.", 10) + text(300, 30, str(i + 1), 8)
             for i in range(600)]
    result, seconds = run(document(pages))
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 600


def test_page_char_cap() -> None:
    data = document([normal_page()])
    full, _ = run(data)
    capped, _ = run(data, limits=Limits(max_page_chars=40))
    assert len(full["page_texts"][0]) > 1_000
    assert 0 < len(capped["page_texts"][0]) <= 60


# --------------------------------------------------------------------------- #
# Fault isolation
# --------------------------------------------------------------------------- #


def _three_pages() -> bytes:
    return document([normal_page("1 Alpha", body=SECRET), normal_page("2 Beta", body=SECRET),
                     normal_page("3 Gamma", body=SECRET)])


def test_parse_failure_empties_only_that_page(monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import pipeline

    original = pipeline._page_pass1

    def failing(pdf, page_idx, *args, **kwargs):
        if page_idx == 1:
            raise ValueError(f"cannot parse {SECRET}")
        return original(pdf, page_idx, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_page_pass1", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    texts = result["page_texts"]
    assert texts[1] == "" and SECRET in texts[0] and SECRET in texts[2]
    assert any(record.getMessage().startswith("flash: page 2: parsing failed (ValueError at test_flash_security.py:")
               for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_merge_failure_empties_only_that_page(monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import pipeline

    original = pipeline._page_pass2
    calls = []

    def failing(raw_chars, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError(SECRET)
        return original(raw_chars, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_page_pass2", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    assert [bool(page) for page in result["page_texts"]] == [True, True, False]
    assert any("page 3: text merging failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_layout_failures_empty_only_that_page(monkeypatch, caplog) -> None:
    from glosa.flash import pages

    original_view, original_cluster = pages._page_view, pages._cluster

    def failing_view(index, spans, meta):
        if index == 0 and spans:
            raise ZeroDivisionError(SECRET)
        return original_view(index, spans, meta)

    def failing_cluster(page, doc_stats):
        if page.page_index == 3:
            raise IndexError(SECRET)
        return original_cluster(page, doc_stats)

    monkeypatch.setattr(pages, "_page_view", failing_view)
    monkeypatch.setattr(pages, "_cluster", failing_cluster)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    assert [bool(page) for page in result["page_texts"]] == [False, True, False]
    messages = [record.getMessage() for record in caplog.records]
    assert any("page 1: line layout failed" in message for message in messages)
    assert any("page 3: block layout failed" in message for message in messages)
    assert_no_document_text(caplog, SECRET)


def test_document_statistics_failure_falls_back(monkeypatch, caplog) -> None:
    from glosa.flash import pages

    original = pages.compute_doc_stats

    def failing(page_list):
        if page_list:
            raise OverflowError(SECRET)
        return original(page_list)

    monkeypatch.setattr(pages, "compute_doc_stats", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    assert len(result["page_texts"]) == 3
    assert any("document statistics failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_outline_failure_gives_empty_structure(monkeypatch, caplog) -> None:
    from glosa.flash import main

    def failing(*args, **kwargs):
        raise KeyError(SECRET)

    monkeypatch.setattr(main, "_outline", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    assert result["structure"] == [] and result["doc_title"] is None
    assert result["has_abstract_or_references_section"] is False
    assert all(SECRET in page for page in result["page_texts"])
    assert any("outline detection failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_page_text_failure_gives_empty_text(monkeypatch, caplog) -> None:
    from glosa.flash import main

    def failing(block):
        raise TypeError(SECRET)

    monkeypatch.setattr(main, "block_text", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(_three_pages())
    assert result["page_texts"] == ["", "", ""]
    assert_no_document_text(caplog, SECRET)


def test_bookmark_merge_failure_keeps_detected_outline(monkeypatch, caplog) -> None:
    from glosa.flash import embedded_toc

    data = _bookmarked_document(title_len=50)
    detected, _ = run(data, use_embedded_toc=False)

    def failing(*args, **kwargs):
        raise AttributeError(SECRET)

    monkeypatch.setattr(embedded_toc, "apply_bookmarks", failing)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        result, _ = run(data)
    assert result["toc_source"] == "detected"
    assert result["structure"] == detected["structure"]
    assert any("bookmark merge failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_bookmark_read_failure_is_contained(caplog) -> None:
    from glosa.flash.embedded_toc import read_bookmarks

    class Broken:
        def get_toc(self):
            yield SimpleNamespace(get_dest=lambda: None, get_title=lambda: SECRET, level=0)
            raise RuntimeError(SECRET)

    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        assert read_bookmarks(Broken()) == []
    assert any("bookmark reading failed" in record.getMessage() for record in caplog.records)
    assert_no_document_text(caplog, SECRET)


def test_describe_never_includes_the_message() -> None:
    from glosa.flash._guard import describe

    try:
        raise ValueError(SECRET)
    except ValueError as exc:
        described = describe(exc)
    assert described.startswith("ValueError at test_flash_security.py:")
    assert SECRET not in described
    assert describe(RuntimeError(SECRET)) == "RuntimeError"


# --------------------------------------------------------------------------- #
# Object index: exact equivalence with the reference buckets
# --------------------------------------------------------------------------- #


def _key_range(bottom: float, top: float) -> tuple[float, float]:
    first = math.floor(bottom) - 6 if math.isfinite(bottom) else bottom
    last = math.ceil(top) + 6 if math.isfinite(top) else top
    return first, last


def _reference_candidates(objects: list[dict], y: float) -> list[int]:
    """The reference bucket ``round(y)``: objects whose padded key range covers it, in object order."""
    if y != y:
        return []
    key = round(y) if math.isfinite(y) else y
    out = []
    for obj in objects:
        if any(obj[side] != obj[side] for side in "lrbt"):
            continue
        first, last = _key_range(obj["b"], obj["t"])
        if first <= key <= last:
            out.append(obj["page_order"])
    return out


def _random_objects(rng: random.Random, n: int) -> list[dict]:
    specials = [math.inf, -math.inf, math.nan, 1e30, -1e30, 1e12]
    objects = []
    for order in range(n):
        bottom = rng.uniform(-200, 1000)
        height = rng.choice([rng.uniform(0, 20), rng.uniform(0, 400), rng.uniform(0, 2000)])
        top = bottom + height
        if rng.random() < 0.15:
            bottom = rng.choice(specials + [bottom])
        if rng.random() < 0.15:
            top = rng.choice(specials + [top])
        left = rng.choice([0.0, math.nan]) if rng.random() < 0.05 else 0.0
        objects.append({"l": left, "r": 10.0, "b": bottom, "t": top, "page_order": order})
    return objects


@pytest.mark.parametrize("view_box", [
    None, (0.0, 0.0, 612.0, 792.0), (0.0, -500.0, 612.0, 300.0), (0.0, 0.0, 612.0, 1e7),
    (0.0, -math.inf, 612.0, math.inf), (0.0, math.nan, 612.0, 792.0), (0.0, 0.0, 612.0, 1e30),
])
def test_object_index_matches_reference(view_box) -> None:
    from glosa.flash.parser_pdfium_charlevel.geometry import ObjIndex

    rng = random.Random(repr(view_box))
    objects = _random_objects(rng, 300)
    index = ObjIndex(objects, view_box)
    queries = [rng.uniform(-3000, 3000) for _ in range(400)] + [
        math.inf, -math.inf, math.nan, 1e30, -1e30, 0.5, 1.5, 2.5, -0.5, 1e7, 1e7 + 0.5]
    for y in queries:
        got = [obj["page_order"] for obj in index.candidates(y)]
        assert got == _reference_candidates(objects, y), y


def test_object_index_matches_literal_dict_buckets() -> None:
    """For finite objects the index equals the original dict-of-lists buckets exactly."""
    from glosa.flash.parser_pdfium_charlevel import geometry

    rng = random.Random(11)
    objects = []
    for order in range(400):
        bottom = rng.uniform(-100, 900)
        objects.append({"l": 0.0, "r": 1.0, "b": bottom, "t": bottom + rng.uniform(0, 600), "page_order": order})
    buckets: dict[int, list[dict]] = {}
    for obj in objects:
        for key in range(math.floor(obj["b"]) - 6, math.ceil(obj["t"]) + 7):
            buckets.setdefault(key, []).append(obj)
    index = geometry._build_obj_index(objects, (0.0, 0.0, 612.0, 792.0))
    assert index.tall  # some objects took the tall-list path
    for y in [rng.uniform(-200, 1600) for _ in range(2_000)]:
        assert list(index.candidates(y)) == buckets.get(round(y), [])


def test_object_index_slot_cap_keeps_results(monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    rng = random.Random(5)
    objects = _random_objects(rng, 200)
    full = geometry.ObjIndex(objects, (0.0, 0.0, 612.0, 792.0))
    monkeypatch.setattr(geometry, "_MAX_BUCKET_SLOTS", 500)
    capped = geometry.ObjIndex(objects, (0.0, 0.0, 612.0, 792.0))
    assert sum(len(bucket) for bucket in capped.buckets.values()) <= 500
    assert capped.tall
    for y in [rng.uniform(-300, 1200) for _ in range(500)]:
        assert list(capped.candidates(y)) == list(full.candidates(y))


def test_object_index_budget(monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry, "MAX_LOOKUP_WORK", 1_000)
    objects = [{"l": 0.0, "r": 1.0, "b": 100.0, "t": 110.0, "page_order": i} for i in range(100)]
    index = geometry.ObjIndex(objects)
    with pytest.raises(geometry.PageTooComplex):
        for _ in range(20):
            index.candidates(105.0)


def test_span_sanity_bounds() -> None:
    from glosa.flash.parser_pdfium_charlevel.pipeline import _sane_geometry

    good = {"left": 10.0, "right": 20.0, "top": 700.0, "bottom": 690.0, "fs": 12.0}
    assert _sane_geometry(good)
    for key, value in [("left", math.nan), ("right", math.inf), ("top", -1e7), ("bottom", 1e30),
                       ("fs", math.nan), ("fs", 1e6), ("fs", -1.0)]:
        assert not _sane_geometry(dict(good, **{key: value}))


# --------------------------------------------------------------------------- #
# Dot-leader scanner: exact and linear
# --------------------------------------------------------------------------- #


def test_dot_leader_scanner_matches_regex() -> None:
    from glosa.flash._unicode import WHITESPACE, ends_with_dot_leader
    from glosa.flash.model.char_stats import _UNICODE_WHITESPACE_CHARS, _UNICODE_WHITESPACE_CLASS

    assert WHITESPACE == frozenset(_UNICODE_WHITESPACE_CHARS)
    patterns = {n: re.compile(r"([.][" + _UNICODE_WHITESPACE_CLASS + r"]*){" + str(n) + r",}\Z") for n in (4, 5)}
    alphabet = [".", ".", ".", " ", "\t", "\n", "\u3000", "\ufeff", "\x85", "x", "5", "\u2028"]
    rng = random.Random(3)
    for _ in range(20_000):
        sample = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        for n, pattern in patterns.items():
            assert ends_with_dot_leader(sample, n) == bool(pattern.search(sample)), (sample, n)


def test_dot_leader_scanner_is_linear() -> None:
    from glosa.flash._unicode import ends_with_dot_leader

    hostile = ". " * 200_000 + "x"  # re.search with the old pattern: quadratic, about 20 minutes
    start = time.perf_counter()
    assert not ends_with_dot_leader(hostile, 5)
    assert ends_with_dot_leader(hostile[:-1], 5)
    assert time.perf_counter() - start < 1.0


# --------------------------------------------------------------------------- #
# Fuzzy block comparison: exact below its caps, bounded above them
# --------------------------------------------------------------------------- #


def _reference_bounded_edit_distance(text: str, other_text: str, candidate_item: float) -> float:
    """The banded DP as ported (header/footer and title-echo comparisons), before the caps."""
    candidate_item = max(len(text), len(other_text)) if candidate_item <= 0 else math.ceil(candidate_item)
    if len(text) <= 0:
        return min(len(other_text), candidate_item)
    if len(other_text) <= 0:
        return min(len(text), candidate_item)
    if len(text) < len(other_text):
        text, other_text = other_text, text
    if len(text) - len(other_text) >= candidate_item:
        return candidate_item
    left, right = 0, 0
    previous = [0] * (len(text) + 1)
    current = [0] * (len(text) + 1)
    for col in range(len(text) + 1):
        previous[col] = col
        if col > candidate_item:
            break
        right = col
    for row in range(1, len(other_text) + 1):
        char = other_text[row - 1]
        low, high = len(text), 0
        for col in range(left, min(right + 1, len(text)) + 1):
            if col == left:
                current[col] = 1 + previous[col]
            elif text[col - 1] == char:
                current[col] = previous[col - 1]
            else:
                current[col] = 1 + min(current[col - 1], previous[col - 1])
                if col <= right:
                    current[col] = min(current[col], 1 + previous[col])
            if current[col] < candidate_item:
                low = min(low, col)
                high = col
        if low > high:
            return candidate_item
        previous, current = current, previous
        left, right = low, high
    return min(previous[right] + len(text) - right, candidate_item)


def _levenshtein(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev_diag, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev_diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev_diag + (ca != cb))
    return row[-1]


def test_edit_distance_matches_reference_below_the_caps() -> None:
    from glosa.flash.classification.header_footer import EditBudget, bounded_edit_distance

    rng = random.Random(5)
    budget = EditBudget()
    for _ in range(5_000):
        alphabet = rng.choice(["ab", "abc", "abcdefgh", "a b.", "xyz123 "])

        def word(n: int) -> str:
            return "".join(rng.choice(alphabet) for _ in range(n))

        prefix, suffix = word(rng.choice([0, 0, 3, 20, 70])), word(rng.choice([0, 0, 2, 15, 50]))
        a = prefix + word(rng.randint(0, 24)) + suffix
        if rng.random() < 0.5:
            edited = list(a)
            for _ in range(rng.randint(0, 5)):
                op = rng.random()
                if op < 0.33 and edited:
                    edited[rng.randrange(len(edited))] = rng.choice(alphabet)
                elif op < 0.66:
                    edited.insert(rng.randint(0, len(edited)), rng.choice(alphabet))
                elif edited:
                    del edited[rng.randrange(len(edited))]
            b = "".join(edited)
        else:
            b = prefix + word(rng.randint(0, 24)) + suffix
        shorter = min(len(a), len(b))
        threshold = rng.choice([0, -2, 0.5, 1, 2.4, 3, 7.7, 30, shorter / 5, shorter / 2, 0.2 * shorter])
        expected = _reference_bounded_edit_distance(a, b, threshold)
        assert bounded_edit_distance(a, b, threshold) == expected, (a, b, threshold)
        assert bounded_edit_distance(a, b, threshold, budget) == expected, (a, b, threshold)
    # The reference is the exact distance, capped at the limit.
    for _ in range(2_000):
        a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 12)))
        b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 12)))
        threshold = rng.choice([1, 2.5, 4, 9])
        assert _reference_bounded_edit_distance(a, b, threshold) == min(_levenshtein(a, b), math.ceil(threshold))
    assert budget.cells < EditBudget().cells


def test_edit_distance_is_bounded_on_long_texts() -> None:
    from glosa.flash.classification.header_footer import bounded_edit_distance

    rng = random.Random(9)
    n = 200_000
    base = "".join(rng.choice("abcdefghij ") for _ in range(n))
    start = time.perf_counter()
    # Exact: equal texts, and texts differing in one short stretch (common prefix and suffix).
    assert bounded_edit_distance(base, base, n / 2) == 0
    assert bounded_edit_distance(base, base[: n // 2] + "Z" + base[n // 2 + 1:], n / 5) == 1
    assert bounded_edit_distance(base, base[:1000] + "XYZ" + base[1000:], n / 5) == 3
    # Long differing middles cost more than MAX_EDIT_CELLS: counted as different
    # (the old DP spent minutes here; for the first pair the true distance is 2).
    assert bounded_edit_distance(base, "Q" + base[1:-1] + "Q", n / 2) == n // 2
    other = "".join(rng.choice("abcdefghij ") for _ in range(n))
    assert bounded_edit_distance(base, other, n / 2) == n // 2
    # The per-comparison cap: 310 x 311 band cells run exactly, 320 x 321 do not.
    short = base[:310]
    assert bounded_edit_distance(short, "Z" + short[1:-1] + "Y", 155) == 2
    longer = base[:320]
    assert bounded_edit_distance(longer, "Z" + longer[1:-1] + "Y", 160) == 160
    assert time.perf_counter() - start < 1.0


def test_edit_budget_bounds_a_whole_pass() -> None:
    from glosa.flash.classification import header_footer
    from glosa.flash.classification.header_footer import (
        EditBudget,
        HeaderFooterContext,
        bounded_edit_distance,
    )

    rng = random.Random(4)
    a = "".join(rng.choice("abcdefghij") for _ in range(200))
    edited = list(a)
    for pos in [0, 199, *rng.sample(range(1, 199), 18)]:
        edited[pos] = "z"  # a letter ``a`` lacks: exactly 20 edits, none in a common prefix or suffix
    b = "".join(edited)
    exact = bounded_edit_distance(a, b, 100)
    assert exact == 20
    budget = EditBudget(cells=200 * 201 + 10)
    assert bounded_edit_distance(a, b, 100, budget) == exact  # charged 200 rows x 201 columns
    assert budget.cells == 10
    assert bounded_edit_distance(a, b, 100, budget) == 100  # spent: now counted as different
    assert budget.cells == 10
    assert bounded_edit_distance(a, a, 100, budget) == 0  # equal texts cost no DP
    # Every header/footer pass starts with a fresh budget.
    assert HeaderFooterContext(None, 1).edit_budget.cells == header_footer.MAX_PASS_EDIT_CELLS
    # 1,000 near-cap comparisons in one pass stay within a couple of seconds.
    budget = EditBudget()
    start = time.perf_counter()
    for _ in range(1_000):
        bounded_edit_distance(a + a[:100], b + b[:100], 150, budget)
    assert time.perf_counter() - start < TIME_LIMIT
    assert budget.cells < 100_000


# --------------------------------------------------------------------------- #
# Iterative and depth-capped tree walks
# --------------------------------------------------------------------------- #


class _Stub:
    """A plain attribute bag that stays hashable (``SimpleNamespace`` is not)."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


def _heading(title: str, page: int, *, prefix: str | None = None, at_top: bool = True, numbered: bool = False,
             prominent: bool = False, offset: float = 0.0):
    page_obj = _Stub(page_index=page, secondary_slot=[])
    group = _Stub(reading_order_index=5, type=0)
    if not at_top:
        page_obj.secondary_slot = [_Stub(reading_order_index=0, char_count=lambda: 3, type=0)]
    return _Stub(secondary_slot=prefix, primary_slot=title, page=page_obj, group_slot=group,
                 has_numbering=numbered, is_prominent=prominent, auxiliary_slot=offset)


def _random_outline(rng: random.Random, depth: int, budget: list[int]) -> list:
    from glosa.flash.outline_assembly.candidates import OutlineNode

    nodes = []
    for _ in range(rng.randint(0, 4)):
        if budget[0] <= 0:
            break
        budget[0] -= 1
        title = rng.choice(["", "", "Intro", " Spaced\u3000", "Methods", "Results and more"])
        node = OutlineNode(_heading(title, rng.randint(1, 40), prefix=rng.choice([None, "1.2 ", ""]),
                                    at_top=rng.random() < 0.5, numbered=rng.random() < 0.5,
                                    prominent=rng.random() < 0.3, offset=rng.random()))
        if depth < 9:
            node.child_nodes = _random_outline(rng, depth + 1, budget)
        nodes.append(node)
    return nodes


def _reference_outline_to_dict_tree(outline_node_list, total_pages):
    """The recursive serializer the iterative one replaced (reference, no depth cap)."""
    from glosa.flash.model import _trim_unicode_ws
    from glosa.flash.outline_assembly.assembly import _heading_appears_at_page_top

    def walk(items):
        result = []
        for item in items:
            prefix_tokens, token = item.heading.secondary_slot, item.heading.primary_slot
            child = _trim_unicode_ws(str(prefix_tokens)) if prefix_tokens is not None else ""
            node = _trim_unicode_ws(str(token)) if token is not None else ""
            title = (child + " " if child else "") + node
            if not title:
                if item.child_nodes:
                    result.extend(walk(item.child_nodes))
                continue
            result.append({
                "title": title, "node_id": "",
                "start_index": item.heading.page.page_index, "end_index": item.heading.page.page_index,
                "nodes": walk(item.child_nodes) if item.child_nodes else [],
                "_appear_start": _heading_appears_at_page_top(item.heading),
            })
        return result

    root = walk(outline_node_list)
    flat = []

    def collect(nodes):
        for node in nodes:
            flat.append(node)
            collect(node["nodes"])

    collect(root)
    for i, entry in enumerate(flat):
        if i + 1 < len(flat):
            nxt = flat[i + 1]
            boundary = nxt["start_index"] - 1 if nxt["_appear_start"] else nxt["start_index"]
        else:
            boundary = total_pages
        entry["end_index"] = max(entry["start_index"],
                                 boundary if boundary > entry["start_index"] else entry["start_index"])
    if flat:
        flat[-1]["end_index"] = max(flat[-1]["start_index"], total_pages)

    def promote(nodes):
        end = 0
        for child in nodes:
            if child["nodes"]:
                child["end_index"] = max(child["end_index"], promote(child["nodes"]))
            end = max(end, child["end_index"])
        return end

    promote(root)
    for i, entry in enumerate(flat):
        entry["node_id"] = str(i).zfill(4)
        del entry["_appear_start"]

    def drop(nodes):
        for item in nodes:
            if item["nodes"]:
                drop(item["nodes"])
            else:
                del item["nodes"]
        return nodes

    return drop(root)


def _reference_gap(nodes, other):
    if not nodes:
        return {"max_gap": 0, "last_page_position": other}
    gap = 0
    for node in nodes:
        pos = node.heading.page.page_index + node.heading.auxiliary_slot
        gap = max(gap, pos - other)
        other = pos
        rec = _reference_gap(node.child_nodes, other)
        gap = max(gap, rec["max_gap"])
        other = rec["last_page_position"]
    return {"max_gap": gap, "last_page_position": other}


def _reference_top_level(items):
    out, saw = [], False
    for node in items:
        if node.heading.is_prominent:
            if not saw:
                out.append(node)
            saw = True
        else:
            saw = False
            out.extend(_reference_top_level(node.child_nodes))
    return out


def test_outline_walks_match_recursive_reference() -> None:
    from glosa.flash.outline_assembly import (
        compute_max_heading_gap,
        extract_top_level_headings,
        mark_outline_block_types,
        outline_to_dict_tree,
    )

    rng = random.Random(17)
    for _ in range(300):
        outline = _random_outline(rng, 1, [rng.randint(1, 60)])
        assert outline_to_dict_tree(outline, 45) == _reference_outline_to_dict_tree(outline, 45)
        assert compute_max_heading_gap(outline, 1) == _reference_gap(outline, 1)
        assert extract_top_level_headings(outline) == _reference_top_level(outline)
        mark_outline_block_types(outline)
        for node, _ in _outline_preorder(outline):
            assert node.heading.group_slot.type == (8 if node.heading.has_numbering else 7)


def _outline_preorder(nodes):
    out, stack = [], [(node, 1) for node in reversed(nodes)]
    while stack:
        node, depth = stack.pop()
        out.append((node, depth))
        stack.extend((child, depth + 1) for child in reversed(node.child_nodes))
    return out


def _outline_chain(depth: int):
    from glosa.flash.outline_assembly.candidates import OutlineNode

    root = node = OutlineNode(_heading("Level 0", 1))
    for level in range(1, depth):
        child = OutlineNode(_heading(f"Level {level}", 1 + level // 10))
        node.child_nodes.append(child)
        node = child
    return [root]


def test_outline_tree_depth_is_capped_preserving_preorder() -> None:
    from glosa.flash._limits import MAX_TREE_DEPTH
    from glosa.flash.outline_assembly import outline_to_dict_tree

    outline = _outline_chain(100)
    uncapped = _reference_outline_to_dict_tree(outline, 20)
    capped = outline_to_dict_tree(outline, 20)
    flat_capped = tree_nodes(capped)
    flat_uncapped = tree_nodes(uncapped)
    assert max(depth for _, depth in flat_capped) == MAX_TREE_DEPTH
    assert [(n["title"], n["start_index"], n["node_id"]) for n, _ in flat_capped] == \
           [(n["title"], n["start_index"], n["node_id"]) for n, _ in flat_uncapped]


def test_outline_walks_survive_deep_input() -> None:
    from glosa.flash.outline_assembly import (
        compute_max_heading_gap,
        extract_top_level_headings,
        mark_outline_block_types,
        outline_to_dict_tree,
    )

    outline = _outline_chain(sys.getrecursionlimit() * 3)
    tree = outline_to_dict_tree(outline, 400, max_title_chars=5)
    assert all(depth <= 16 and len(node["title"]) <= 5 for node, depth in tree_nodes(tree))
    assert compute_max_heading_gap(outline, 1)["last_page_position"] > 1
    assert extract_top_level_headings(outline) == []
    mark_outline_block_types(outline)


def test_clique_and_numbering_walks_are_loops() -> None:
    from glosa.flash.outline_assembly.cliques import (
        CliqueTreeNode,
        find_ancestor_next_sibling,
        is_member_of_tree,
    )
    from glosa.flash.outline_assembly.style_context import (
        NumberingTrie,
        count_sibling_numberings,
        insert_numbering,
    )

    root = CliqueTreeNode(None, None)
    node = root
    for _ in range(sys.getrecursionlimit() * 3):
        child = CliqueTreeNode(_Stub(type=0, is_prominent=False, numbering=[1]), node)
        node.primary_slot.append(child)
        node = child
    assert find_ancestor_next_sibling(node) is None
    sibling = CliqueTreeNode(None, root)
    root.primary_slot[0].secondary_slot = sibling
    assert find_ancestor_next_sibling(node) is sibling
    # Every ancestor is numbered, so the walk climbs to the root: not a member.
    assert is_member_of_tree(None, _Stub(char_stats=None), "sig", False, node) is False

    rng = random.Random(23)
    trie = NumberingTrie()
    reference: dict[tuple, int] = {}
    for _ in range(500):
        numbering = [rng.randint(1, 3) for _ in range(rng.randint(0, 4))]
        insert_numbering(trie, _Stub(numbering=numbering), 0)
        reference[tuple(numbering)] = reference.get(tuple(numbering), 0) + 1
    for _ in range(200):
        numbering = [rng.randint(1, 3) for _ in range(rng.randint(0, 4))]
        # Distinct inserted numberings one level below the candidate's parent prefix.
        prefix = tuple(numbering[:-1])
        expected = len({key[-1] for key in reference if len(key) == len(prefix) + 1 and key[:-1] == prefix})
        assert count_sibling_numberings(trie, _Stub(numbering=numbering), 0) == expected


def test_xy_cut_depth_is_capped() -> None:
    from glosa.flash.columns.gutters import MAX_SPLIT_DEPTH, ColumnDetectionContext

    stats = SimpleNamespace(primary_slot=10.0, tertiary_slot=12.0, measure_slot=1.0)
    box = SimpleNamespace(bbox_width=lambda: 612.0)
    assert ColumnDetectionContext(box, stats, [None] * 100).tertiary_slot == 13
    assert ColumnDetectionContext(box, stats, [None] * 100_000).tertiary_slot == MAX_SPLIT_DEPTH == 16


# --------------------------------------------------------------------------- #
# Bookmark merge: bisection, similarity prefilter, deep trees
# --------------------------------------------------------------------------- #


def test_page_locator_matches_linear_scan() -> None:
    from glosa.flash.embedded_toc import _page_locator

    def scan(pages, page):
        idx = None
        for pos, value in enumerate(pages):
            if page >= value:
                idx = pos
            else:
                break
        return idx

    rng = random.Random(29)
    for _ in range(500):
        pages = [rng.randint(1, 30) for _ in range(rng.randint(0, 12))]
        if rng.random() < 0.7:
            pages.sort()
        locate = _page_locator(pages)
        for page in range(-1, 33):
            assert locate(page) == scan(pages, page)


def test_similarity_prefilter_is_exact() -> None:
    from glosa.flash.embedded_toc import _similarity_at_least

    rng = random.Random(31)
    for _ in range(3_000):
        a = "".join(rng.choice("abcde1") for _ in range(rng.randint(0, 12)))
        b = "".join(rng.choice("abcde2") for _ in range(rng.randint(0, 12)))
        threshold = rng.choice([0.0, 0.5, 0.7, 0.9, 1.0])
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        assert _similarity_at_least(a, b, threshold) == (ratio if ratio >= threshold else None)


def _deep_structure(depth: int, page_step: int = 1) -> list[dict]:
    root = node = {"title": "Node 0", "node_id": "", "start_index": 1, "end_index": 1, "nodes": []}
    for level in range(1, depth):
        child = {"title": f"Node {level}", "node_id": "", "start_index": 1 + level // page_step,
                 "end_index": 1 + level // page_step, "nodes": []}
        node["nodes"].append(child)
        node = child
    return [root]


def test_bookmark_merges_survive_deep_trees() -> None:
    from glosa.flash.embedded_toc import (
        bookmarks_to_structure,
        copy_tree,
        merge_bookmark_skeleton,
        merge_bookmark_tree,
    )

    depth = sys.getrecursionlimit() + 200
    n_pages = depth // 10 + 2
    entries = [{"title": f"Chapter {i} text", "level": 1 if i % 3 == 0 else 2, "page": 1 + i * 5} for i in range(30)]
    structure = _deep_structure(depth, page_step=10)
    copied = copy_tree(structure)

    def flat(tree: list[dict]) -> list[tuple]:
        # Iterative: on Python < 3.12, ``==`` on a tree this deep recurses in C
        # past the recursion limit.
        return [(n["title"], n["start_index"], n["end_index"], len(n.get("nodes") or ())) for n, _ in tree_nodes(tree)]

    assert flat(copied) == flat(structure) and copied[0] is not structure[0]
    full = merge_bookmark_tree(copy_tree(structure), entries, n_pages)
    skeleton = merge_bookmark_skeleton(copy_tree(structure), entries, n_pages, page_texts=["Chapter text"] * n_pages)
    deep = bookmarks_to_structure([{"title": f"B{i}", "level": i + 1, "page": 1} for i in range(depth)], n_pages)
    for tree in (full, skeleton, deep):
        ids = [node["node_id"] for node, _ in tree_nodes(tree)]
        assert ids == [str(i).zfill(4) for i in range(len(ids))]


# --------------------------------------------------------------------------- #
# Heading scan: a missing neighbour block is not dereferenced
# --------------------------------------------------------------------------- #


class _Tokens:
    def __len__(self) -> int:
        return 2

    def token_at(self, index: int):
        return SimpleNamespace(boundary_slot=True, type=0)

    def slice(self, start: int, end: int):
        return []


def _scan(monkeypatch, *, above, predecessor, right_sib, left_sib):
    from glosa.flash.heading_detection import page_scan as ps

    continued = []
    stats = SimpleNamespace(primary_slot=[0] * 8, secondary_slot=0)
    block = _Stub(
        char_count=lambda: 20, skew_frac=lambda: 0.0, type=0, state_slot=0, secondary_slot=None,
        orig_index=0, line_count=lambda: 1, bold_frac=lambda: 1.0, avg_font_size=lambda: 12.0,
        line=lambda: SimpleNamespace(bbox_width=lambda: 50.0, char_stats=stats), char_stats=stats,
        weighted_ratio_primary=1.0, measure_slot=False, top_edge=lambda: 700.0, bottom_edge=lambda: 690.0,
        bbox_width=lambda: 100.0, bbox_height=lambda: 10.0, primary_slot=[],
    )
    heading_kind = _Stub(numbering=[1], group_slot=block)
    page_stats = SimpleNamespace(primary_slot=10.0, tertiary_slot=12.0, state_slot="Body")
    page = SimpleNamespace(bounds=SimpleNamespace(bbox_width=lambda: 612.0, bbox_height=lambda: 792.0),
                           primary_slot=page_stats, tertiary_slot=[])
    doc = SimpleNamespace(secondary_slot=SimpleNamespace(auxiliary_slot=0.0, primary_slot=10.0))
    entry = SimpleNamespace(state_slot=False, measure_slot=right_sib, option_slot=left_sib)
    state = SimpleNamespace(secondary_slot=doc, primary_slot=page, tertiary_slot=SimpleNamespace(primary_slot=[entry]),
                            auxiliary_slot=[block], option_slot=[], measure_slot=set())
    for name, value in {
        "is_cover_page": lambda *a: False, "neighbor_above": lambda *a: above,
        "neighbor_right": lambda *a: predecessor, "tokenize_block": lambda b: _Tokens(),
        "advance_past_line": lambda *a: 1, "letter_count": lambda s: 10,
        "detect_chapter_appendix": lambda *a: None, "passes_neighbor_check": lambda *a: False,
        "matches_references": lambda *a: False, "heading_score": lambda b: 100.0,
        "detect_numbered_heading": lambda *a: heading_kind, "center_aligned": lambda *a: False,
        "is_heading_continuation": lambda prev, blk, n: continued.append(prev) or False,
    }.items():
        monkeypatch.setattr(ps, name, value)
    return ps.scan_page_headings(state), heading_kind, continued


def test_heading_scan_without_block_above(monkeypatch) -> None:
    right = _Stub(name="right")
    found, heading_kind, continued = _scan(monkeypatch, above=None, predecessor=None, right_sib=right, left_sib=None)
    assert found == [heading_kind]
    assert continued == [right]


def test_heading_scan_without_predecessor(monkeypatch) -> None:
    above = _Stub(secondary_slot=SimpleNamespace(contains=lambda other: False), bottom_edge=lambda: 720.0,
                  state_slot=0, type=1, line_count=lambda: 1, char_count=lambda: 10)
    left = _Stub(name="left")
    found, heading_kind, continued = _scan(monkeypatch, above=above, predecessor=None, right_sib=None, left_sib=left)
    assert found == [heading_kind]
    assert continued == [above, left]


def test_title_cap_helper() -> None:
    from glosa.flash._limits import cap_title

    assert cap_title("x" * 300, 300) == "x" * 300
    assert cap_title("x" * 301, 300) == "x" * 299 + "\u2026"
    assert cap_title("ab   " + "c" * 10, 6) == "ab\u2026"
    assert cap_title("anything", None) == "anything"


# --------------------------------------------------------------------------- #
# Numeric parsing of page text
# --------------------------------------------------------------------------- #


def test_to_number_is_linear_and_keeps_its_grammar() -> None:
    from glosa.flash.model.numbering import _TO_NUMBER_DEC, to_number

    # The grammar as ported: an ambiguous mantissa, quadratic on a failed match.
    ported = re.compile(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
    rng = random.Random(6)
    alphabet = "0123456789..eE+-x \n"
    for _ in range(30_000):
        sample = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        assert bool(_TO_NUMBER_DEC.match(sample)) == bool(ported.match(sample)), sample
    digits = "1" * 200_000
    start = time.perf_counter()
    # Whole lines reach to_number; the ported regex needs minutes on each of these.
    for hostile in (digits + "x", digits + "." + digits + "x", digits + "e" + digits + "x", "." + digits + "x"):
        assert math.isnan(to_number(hostile))
    assert to_number(digits) == math.inf
    assert time.perf_counter() - start < 1.0
    assert to_number("12.5e1") == 125.0 and to_number(" 0x1F ") == 31.0 and to_number("-Infinity") == -math.inf


def test_to_number_radix_literals_past_float_range() -> None:
    from glosa.flash.model.numbering import to_number

    # float(int(...)) raises OverflowError past 1.8e308; the value is Infinity.
    assert to_number("0x" + "f" * 400) == math.inf
    assert to_number("0o" + "7" * 400) == math.inf
    assert to_number("0b" + "1" * 1100) == math.inf
    assert to_number("0b101") == 5.0


def test_box_heading_with_a_huge_number(monkeypatch) -> None:
    from glosa.flash.heading_detection import detectors

    class Tokens:
        length = 2

        def slice(self, start, end=None):
            return self

        def token_at(self, index):
            return SimpleNamespace(type=1, str="1" * 400)  # a number token that reads as inf

    monkeypatch.setattr(detectors, "tokenize_block", lambda block: Tokens())
    monkeypatch.setattr(detectors, "trie_prefix_match", lambda trie, tokens: SimpleNamespace(length=1))
    assert detectors.detect_box_heading(None, None) is None


# --------------------------------------------------------------------------- #
# Document-wide parse budget (Limits.max_total_chars, Limits.max_parse_seconds)
# --------------------------------------------------------------------------- #


def shared_stream_document(content: bytes, n_pages: int) -> bytes:
    """``n_pages`` pages that all draw ONE Flate-compressed content stream: a few KB, however many glyphs."""
    kids = b" ".join(b"%d 0 R" % (10 + i) for i in range(n_pages))
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, n_pages),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        4: stream(zlib.compress(content, 9), b"/Filter /FlateDecode "),
    }
    for i in range(n_pages):
        objs[10 + i] = (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
                        b" /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>")
    return build_pdf(objs)


def single_line(n_glyphs: int, run: int = 10_000) -> bytes:
    """One baseline of ``n_glyphs`` glyphs, shown ``run`` at a time."""
    return b"BT /F1 1 Tf 10 400 Td " + b"".join(b"(" + b"A" * run + b") Tj " for _ in range(n_glyphs // run)) + b"ET\n"


def test_total_char_budget_rejects_pages_sharing_one_stream() -> None:
    data = shared_stream_document(normal_page(), 400)  # ~1,800 glyphs a page, 700K in all
    assert len(data) < 70_000  # one ~150-byte page object per page, the stream once
    with pytest.raises(DocumentRejected, match=r"more than 50000 characters \(max_total_chars\)"):
        run(data, limits=Limits(max_total_chars=50_000))
    # Below the budget the same pages parse normally.
    result, seconds = run(shared_stream_document(normal_page(), 20), limits=Limits(max_total_chars=50_000))
    assert seconds < TIME_LIMIT
    assert all("body line 29" in page for page in result["page_texts"])


def test_total_char_budget_rejects_one_huge_page_before_reading_it(monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import char_extract

    calls = []
    original = char_extract.pdfium_c.FPDFText_GetUnicode
    monkeypatch.setattr(char_extract.pdfium_c, "FPDFText_GetUnicode", lambda *a: calls.append(1) or original(*a))
    start = time.perf_counter()
    with pytest.raises(DocumentRejected, match="max_total_chars"):
        run(document([single_line(200_000)]), limits=Limits(max_total_chars=50_000))
    assert time.perf_counter() - start < TIME_LIMIT
    assert calls == []  # the page's 100,000 readable glyphs are charged before the first is read


def test_parse_deadline_bounds_a_slow_document() -> None:
    # 60 pages x 100,000 glyphs on one line: minutes of PDFium per-glyph calls without the deadline.
    data = shared_stream_document(single_line(100_000), 60)
    assert len(data) < 10_000
    start = time.perf_counter()
    with pytest.raises(DocumentRejected, match=r"parsing the PDF took longer than max_parse_seconds \(1 s\)"):
        run(data, limits=Limits(max_parse_seconds=1))
    assert time.perf_counter() - start < TIME_LIMIT


def _fake_clock(monkeypatch, step: float = 0.0) -> list[float]:
    """Replace the budget's clock: each reading returns ``now[0]``, then advances it by ``step``."""
    from glosa.flash import _limits

    now = [0.0]

    def clock() -> float:
        value = now[0]
        now[0] += step
        return value

    monkeypatch.setattr(_limits, "monotonic", clock)
    return now


def test_parse_deadline_is_checked_inside_a_page(monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import pipeline

    merged = []
    original = pipeline._page_pass2
    monkeypatch.setattr(pipeline, "_page_pass2", lambda *a: merged.append(1) or original(*a))
    # One second per clock reading: 50 readings in, the page's char loop
    # (100,000 glyphs, checked every 256) is still under way.
    _fake_clock(monkeypatch, step=1.0)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        with pytest.raises(DocumentRejected, match=r"max_parse_seconds \(50 s\)"):
            run(document([single_line(100_000)]), limits=Limits(max_parse_seconds=50))
    assert merged == []  # rejected before the page's chars were all read
    assert not caplog.records  # not contained as a failed page


@pytest.mark.parametrize("stage", ["mark_watermarks", "find_section_openers"])
def test_parse_deadline_escapes_the_outline_isolation(monkeypatch, caplog, stage: str) -> None:
    from glosa.flash import main

    now = _fake_clock(monkeypatch)
    original = getattr(main, stage)

    def slow_stage(*args):
        now[0] += 3_600.0  # the stage "takes" an hour
        return original(*args)

    monkeypatch.setattr(main, stage, slow_stage)
    with caplog.at_level(logging.WARNING, logger="glosa.flash"):
        with pytest.raises(DocumentRejected, match="max_parse_seconds"):
            run(_three_pages(), limits=Limits(max_parse_seconds=900))
    assert not any("outline detection failed" in record.getMessage() for record in caplog.records)


def test_parse_deadline_is_checked_between_layout_passes(monkeypatch) -> None:
    from glosa.flash import pages

    now = _fake_clock(monkeypatch)
    original = pages.compute_doc_stats
    clustered = []
    original_cluster = pages._cluster

    def slow_stats(*args):
        now[0] += 3_600.0
        return original(*args)

    monkeypatch.setattr(pages, "compute_doc_stats", slow_stats)
    monkeypatch.setattr(pages, "_cluster", lambda *a: clustered.append(1) or original_cluster(*a))
    with pytest.raises(DocumentRejected, match="max_parse_seconds"):
        run(_three_pages(), limits=Limits(max_parse_seconds=900))
    assert clustered == []


def test_parse_budget_semantics(monkeypatch) -> None:
    from glosa.flash._limits import ParseBudget, ParseBudgetExceeded

    now = _fake_clock(monkeypatch)
    budget = ParseBudget(max_chars=100, max_seconds=10)
    budget.charge(60)
    budget.charge(40)  # exactly the budget
    budget.check()
    with pytest.raises(ParseBudgetExceeded, match=r"more than 100 characters \(max_total_chars\)"):
        budget.charge(1)
    # Sticky: once failed, every later check fails with the same message.
    with pytest.raises(ParseBudgetExceeded, match="max_total_chars"):
        budget.check()
    assert budget.exceeded is not None and "max_total_chars" in budget.exceeded

    late = ParseBudget(max_chars=None, max_seconds=10)
    now[0] = 10.0
    late.check()  # at the deadline, not past it
    now[0] = 10.5
    with pytest.raises(ParseBudgetExceeded, match=r"longer than max_parse_seconds \(10 s\)"):
        late.check()

    unlimited = ParseBudget()
    unlimited.charge(10**12)
    now[0] = 1e12
    unlimited.check()
    assert unlimited.exceeded is None


def test_default_budget_accepts_an_ordinary_document() -> None:
    result, seconds = run(_three_pages())
    assert seconds < TIME_LIMIT
    assert len(result["page_texts"]) == 3
