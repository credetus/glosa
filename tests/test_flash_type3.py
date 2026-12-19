"""Flash parity on the held-page path (tiny identity-matrix glyphs, sized document-wide).

No corpus PDF has glyphs below 1.5 pt with an identity matrix, so the
"hold the page open, size the font over the whole document, re-extract" path
is checked on a generated four-page PDF instead. The expected values were
recorded from the reference engine (pageindex 0.8.13, sequential, patched
config, see tests/golden/README.md) on exactly these bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PDF_SHA256 = "d4b425ddad1a9a37ae0e1519ed979a904080c3f9047f483c97b651b415351bee"
SPANS_SHA256 = "ff555fd66ae5312d9bf1c68ef92a6c7ee52d5c43fb9a23fffd109e1f0227a5fd"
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
TINY_SPANS = [
    [["tiny one point note on page one", 72.0, 560.0, 86.01, 561.364, 1.3644, "Helvetica"]],
    [["another tiny caption 1.2pt", 300.0, 400.0, 313.475, 401.364, 1.3644, "Helvetica"]],
    [],
    [["end note at point eight", 72.0, 300.0, 79.917, 301.364, 1.3644, "Helvetica"]],
]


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


def test_held_page_path_matches_reference(tmp_path: Path) -> None:
    import pypdfium2

    from glosa.flash import extract_toc
    from glosa.flash.parser_pdfium_charlevel import parse_charlevel_meta, pipeline

    data = small_print_pdf()
    assert hashlib.sha256(data).hexdigest() == PDF_SHA256
    path = tmp_path / "small_print.pdf"
    path.write_bytes(data)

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
        finally:
            pdf.close()
    finally:
        pipeline._type3_size_by_font = original
    assert len(sized) == 1 and len(sized[0]) == 1  # one tiny font, sized once over the document

    records = [
        [
            [s.text, _num(s.left_edge(), 3), _num(s.bottom_edge(), 3), _num(s.right_edge(), 3),
             _num(s.top_edge(), 3), _num(s.font_size, 4), s.font_name]
            for s in page
        ]
        for page in spans
    ]
    assert [[r for r in page if r[5] < 3] for page in records] == TINY_SPANS
    assert hashlib.sha256(json.dumps(records, ensure_ascii=True).encode()).hexdigest() == SPANS_SHA256

    for flag in (True, False):
        result = extract_toc(path, use_embedded_toc=flag)
        assert result["structure"] == STRUCTURE
        assert result["toc_source"] == "detected"
        assert result["doc_title"] == "A Study of Small Print"
        assert result["has_abstract_or_references_section"] is True
        texts = [hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() for t in result["page_texts"]]
        assert texts == PAGE_TEXT_SHA256
