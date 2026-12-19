"""Flash parity on the held-page path (tiny identity-matrix glyphs, sized document-wide).

No corpus PDF has glyphs below 1.5 pt with an identity matrix, so the
"hold the page open, size the font over the whole document, re-extract" path
is checked on a generated four-page PDF instead. Every expected value was
recorded from the reference engine (pageindex 0.8.13, sequential, patched
config, see tests/golden/README.md) on exactly these bytes, with pypdfium2
5.15.2 (PDFium 159.0.8149.0).

The PDF does not embed its Helvetica, so PDFium draws it with a substitute:
Arial on Windows, Helvetica on macOS (both give the same values), and on a
Linux machine with neither its own built-in "Chrom Sans OTF", whose taller
glyphs move the measured top edge and font size. The outline and the page
texts do not depend on the substitute; the span values are recorded per
substitute (on Windows 11, and on Ubuntu 26.04 with only the DejaVu and Ubuntu
fonts, which GitHub's ubuntu-latest runner matches).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

PDF_SHA256 = "d4b425ddad1a9a37ae0e1519ed979a904080c3f9047f483c97b651b415351bee"
PAGE_TEXT_SHA256 = [
    "2f15ff7e67e82ed9bf32395ec379027c78e59a41d9430a7beb370dc3ff8bf22e",
    "2e0762745729fb759d76dbbf4bdda70dc8b529c333e24f2e877e0e9ce5068e42",
    "be9593be5ade808667da1428e96ba41c5424d12ab1e44d931477e18f4b2dbfb0",
    "9ded775fa87d098e26f56c3fa9c43bf14e5a2b0e77f6339ae109c805831f4ecd",
]
STRUCTURE = [
    {"title": "1 Introduction", "node_id": "0000", "start_index": 1, "end_index": 1},
    {"title": "2 Methods", "node_id": "0001", "start_index": 1, "end_index": 2},
    {"title": "3 Results", "node_id": "0002", "start_index": 2, "end_index": 2},
    {"title": "4 Discussion", "node_id": "0003", "start_index": 3, "end_index": 3},
    {"title": "5 Conclusion", "node_id": "0004", "start_index": 3, "end_index": 3},
    {"title": "References", "node_id": "0005", "start_index": 4, "end_index": 4},
]

# (spans below 3 pt per page, sha256 of every span record) for each substitute.
_ARIAL_METRICS = (
    [
        [["tiny one point note on page one", 72.0, 560.0, 86.01, 561.364, 1.3644, "Helvetica"]],
        [["another tiny caption 1.2pt", 300.0, 400.0, 313.475, 401.364, 1.3644, "Helvetica"]],
        [],
        [["end note at point eight", 72.0, 300.0, 79.917, 301.364, 1.3644, "Helvetica"]],
    ],
    "ff555fd66ae5312d9bf1c68ef92a6c7ee52d5c43fb9a23fffd109e1f0227a5fd",
)
_PDFIUM_BUILTIN = (
    [
        [["tiny one point note on page one", 72.0, 560.0, 86.01, 561.373, 1.3728, "Helvetica"]],
        [["another tiny caption 1.2pt", 300.0, 400.0, 313.475, 401.373, 1.3728, "Helvetica"]],
        [],
        [["end note at point eight", 72.0, 300.0, 79.917, 301.373, 1.3728, "Helvetica"]],
    ],
    "0c3523e2c0393290a5cb193eb11883c4cf021ef0dfe5f4f7527e039caed4a5a6",
)
SPANS_BY_SUBSTITUTE = {
    "Arial": _ARIAL_METRICS,
    "Helvetica": _ARIAL_METRICS,
    "Chrom Sans OTF": _PDFIUM_BUILTIN,
}


def _build_pdf(pages: list[str]) -> bytes:
    """A minimal PDF: one content stream per page, /F1 Helvetica and /F2 Helvetica-Bold."""
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} /MediaBox [0 0 612 792] >>".encode(),
    ]
    font1 = 3 + 2 * n
    for i, content in enumerate(pages):
        data = content.encode("latin-1")
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font1} 0 R /F2 {font1 + 1} 0 R >> >>"
            f" /Contents {4 + 2 * i} 0 R >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % k + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def _text(x: float, y: float, size: float, s: str, font: str = "F1") -> str:
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({s}) Tj ET\n"


_BODY = (
    "The quick brown fox jumps over the lazy dog while the committee reviews the "
    "annual report and the budget for the coming year in great detail."
)


def _para(y0: float, lines: int = 6) -> str:
    return "".join(_text(72, y0 - 14 * k, 10, _BODY[: 80 - k]) for k in range(lines))


def small_print_pdf() -> bytes:
    pages = [
        _text(150, 720, 20, "A Study of Small Print", "F2") + _text(72, 680, 14, "1 Introduction", "F2")
        + _para(660) + _text(72, 560, 1, "tiny one point note on page one")
        + _text(72, 540, 14, "2 Methods", "F2") + _para(520),
        _para(720) + _text(72, 600, 14, "3 Results", "F2") + _para(580)
        + _text(300, 400, 1.2, "another tiny caption 1.2pt"),
        _text(72, 720, 14, "4 Discussion", "F2") + _para(700) + _text(72, 560, 14, "5 Conclusion", "F2") + _para(540),
        _text(72, 720, 14, "References", "F2") + _para(700, 10) + _text(72, 300, 0.8, "end note at point eight"),
    ]
    return _build_pdf(pages)


def _num(value: float, ndigits: int) -> float | str:
    return round(value, ndigits) if math.isfinite(value) else repr(value)


@pytest.fixture
def small_print(tmp_path: Path) -> Path:
    data = small_print_pdf()
    assert hashlib.sha256(data).hexdigest() == PDF_SHA256
    path = tmp_path / "small_print.pdf"
    path.write_bytes(data)
    return path


def _helvetica_substitute(pdf: Any) -> str:
    """The family of the font PDFium draws the PDF's (not embedded) Helvetica with."""
    import pypdfium2.raw as pdfium_c

    page = pdf[3]
    textpage = page.get_textpage()
    try:
        n = pdfium_c.FPDFText_CountChars(textpage.raw)
        text = "".join(chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, i)) for i in range(n))
        obj = pdfium_c.FPDFText_GetTextObject(textpage.raw, text.index("end note"))  # an /F1 glyph
        font = pdfium_c.FPDFTextObj_GetFont(obj)
        size = pdfium_c.FPDFFont_GetFamilyName(font, None, 0)
        buf = ctypes.create_string_buffer(size)
        pdfium_c.FPDFFont_GetFamilyName(font, buf, size)
        return buf.value.decode("utf-8", "replace")
    finally:
        textpage.close()
        page.close()


def _parse(path: Path) -> tuple[list[dict], list[list[list[Any]]], str]:
    """(what the document-wide sizing returned, span records per page, Helvetica's substitute)."""
    import pypdfium2

    from glosa.flash.parser_pdfium_charlevel import parse_charlevel_meta, pipeline

    sized: list[dict] = []
    original = pipeline._type3_size_by_font

    def spy(ext: dict) -> dict:
        result = original(ext)
        sized.append(result)
        return result

    pipeline._type3_size_by_font = spy
    try:
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            spans, _meta = parse_charlevel_meta(pdf)
            substitute = _helvetica_substitute(pdf)
        finally:
            pdf.close()
    finally:
        pipeline._type3_size_by_font = original
    records = [
        [
            [s.text, _num(s.left_edge(), 3), _num(s.bottom_edge(), 3), _num(s.right_edge(), 3),
             _num(s.top_edge(), 3), _num(s.font_size, 4), s.font_name]
            for s in page
        ]
        for page in spans
    ]
    return sized, records, substitute


def test_held_page_path_matches_reference(small_print: Path) -> None:
    from glosa.flash import extract_toc

    sized, _records, _substitute = _parse(small_print)
    assert len(sized) == 1 and len(sized[0]) == 1  # one tiny font, sized once over the document

    for flag in (True, False):
        result = extract_toc(small_print, use_embedded_toc=flag)
        assert result["structure"] == STRUCTURE
        assert result["toc_source"] == "detected"
        assert result["doc_title"] == "A Study of Small Print"
        assert result["has_abstract_or_references_section"] is True
        texts = [hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() for t in result["page_texts"]]
        assert texts == PAGE_TEXT_SHA256


def test_held_page_spans_match_reference(small_print: Path) -> None:
    _sized, records, substitute = _parse(small_print)
    if substitute not in SPANS_BY_SUBSTITUTE:
        pytest.skip(f"no reference spans recorded for Helvetica drawn with {substitute!r}")
    tiny, digest = SPANS_BY_SUBSTITUTE[substitute]
    assert [[r for r in page if r[5] < 3] for page in records] == tiny
    assert hashlib.sha256(json.dumps(records, ensure_ascii=True).encode()).hexdigest() == digest
