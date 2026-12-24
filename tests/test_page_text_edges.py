"""Page texts of unusual fonts and pages: glyphs without text, hyphens, blank pages, failed reads."""

from __future__ import annotations

import json
from pathlib import Path

import pypdfium2
import pytest

from glosa import GlosaClient
from glosa.config import Limits
from glosa.errors import DocumentRejected
from glosa.pdf import PDFIUM_LOCK, PlainPages, open_pdf, plain_page_texts
from mock_llm import MockLLM, plausible_reply
from test_flash_security import build_pdf, document, normal_page, stream, text

SENTENCE = "Real readable sentence here."


def _font(mapping: dict[int, str]) -> dict[int, bytes]:
    """A two-byte font (objects 2000 to 2003) whose /ToUnicode maps glyph codes to ``mapping``."""
    chars = b"".join(
        b"<%04X> <%s>\n" % (code, value.encode("utf-16-be").hex().encode()) for code, value in mapping.items()
    )
    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def\n"
        b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"%d beginbfchar\n%sendbfchar\nendcmap end end\n" % (len(mapping), chars)
    )
    return {
        2000: b"<< /Type /Font /Subtype /Type0 /BaseFont /ArialMT /Encoding /Identity-H "
              b"/DescendantFonts [2001 0 R] /ToUnicode 2003 0 R >>",
        2001: b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ArialMT /CIDSystemInfo << /Registry (Adobe) "
              b"/Ordering (Identity) /Supplement 0 >> /FontDescriptor 2002 0 R /DW 600 >>",
        2002: b"<< /Type /FontDescriptor /FontName /ArialMT /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 "
              b"/Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>",
        2003: stream(cmap),
    }


def _pdf(path: Path, pages: list[bytes], mapping: dict[int, str]) -> Path:
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>"
           % (b" ".join(b"%d 0 R" % (10 + 2 * i) for i in range(len(pages))), len(pages)),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        4: stream(b"", b"/Type /XObject /Subtype /Form /BBox [0 0 10 10] "),
        5: stream(b"0 0 5 5 re f", b"/Type /XObject /Subtype /Form /BBox [0 0 10 10] "),
        **_font(mapping),
    }
    for i, content in enumerate(pages):
        objs[10 + 2 * i] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 2000 0 R >> "
            b"/XObject << /Empty 4 0 R /Drawn 5 0 R >> >> /Contents %d 0 R >>" % (11 + 2 * i)
        )
        objs[11 + 2 * i] = stream(content)
    path.write_bytes(build_pdf(objs))
    return path


def _glyphs(x: float, y: float, codes: list[int], size: int = 12) -> bytes:
    return b"BT /F2 %d Tf %d %d Td <%s> Tj ET\n" % (size, x, y, b"".join(b"%04X" % c for c in codes))


def _read(path: Path, **limits) -> PlainPages:
    caps = Limits.from_value(limits) if limits else Limits()
    with PDFIUM_LOCK:
        pdf = open_pdf(path, caps)
        try:
            return plain_page_texts(pdf, caps, source=path)
        finally:
            pdf.close()


def _client(srv: MockLLM, root: Path, **kwargs) -> GlosaClient:
    srv.default = plausible_reply
    return GlosaClient(index={"model": "m", "backend": srv.backend(), "storage_path": str(root)}, **kwargs)


@pytest.mark.parametrize("mode", ["flash", "standard"])
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize(("code", "mapping"), [(0, {1: "a"}), (3, {3: "\x03"}), (3, {3: "\x96"})])
def test_a_long_run_of_glyphs_without_text_does_not_fail_the_document(
    mock_llm, tmp_path, mode, side, code, mapping
) -> None:
    # pypdfium2 skips such glyphs at either end with one level of recursion each
    run = _glyphs(20, 760 if side == "before" else 300, [code] * 1100, 1)
    line = text(72, 300 if side == "before" else 770, SENTENCE)
    page = run + line if side == "before" else line + run
    path = _pdf(tmp_path / "a.pdf", [normal_page("1 Alpha"), page, normal_page("2 Beta")], mapping)
    client = _client(mock_llm, tmp_path / "lib")
    got = client.submit_document(path, mode=mode)
    assert SENTENCE in client.get_page_content(got["doc_id"], 2)[0]["text"]
    assert got["empty_pages"] == []


def test_a_glyph_that_maps_to_nul_is_not_a_hyphen(tmp_path) -> None:
    digits = {i: c for i, c in enumerate("0123456789", 10)} | {9: "\0"}
    row = text(72, 700, "Row ") + _glyphs(100, 700, [18, 10, 9, 14, 16, 9, 13, 15])
    broken = text(72, 600, "a well-") + text(72, 586, "known fact")
    pages = _read(_pdf(tmp_path / "a.pdf", [row, broken, row + broken, broken + _glyphs(72, 500, [9, 18])], digits))
    assert pages[0] == "Row 80\ufffd46\ufffd35"
    assert pages[1] == "a well-\nknown fact"
    assert pages[2] == "Row 80\ufffd46\ufffd35\na well-\nknown fact"
    assert pages[3] == "a well-\nknown fact\n\ufffd8"
    assert pages.notes == {}


def test_control_characters_are_unreadable_glyphs(tmp_path) -> None:
    pages = _read(_pdf(tmp_path / "a.pdf", [text(72, 700, "x") + _glyphs(100, 700, [2, 5, 31])], {1: "a"}))
    assert pages == ["x \ufffd\ufffd"]  # PDFium leaves U+0002 out


@pytest.mark.parametrize("mapping", [{1: "a"}, {5: "\0"}])
@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_a_document_without_readable_text_is_rejected(mock_llm, tmp_path, mode, mapping) -> None:
    page = b"".join(_glyphs(72, 700 - 20 * i, [5] * 40) for i in range(20))
    path = _pdf(tmp_path / "a.pdf", [page, page], mapping)
    pages = _read(path)
    assert pages == ["", ""] and pages.notes == {1: "failed", 2: "failed"}
    with pytest.raises(DocumentRejected, match="no text layer"):
        _client(mock_llm, tmp_path / "lib").submit_document(path, mode=mode)


def test_what_a_page_without_text_shows(tmp_path) -> None:
    unmapped = _glyphs(72, 700, [5] * 9) + text(200, 700, "   ") + _glyphs(300, 700, [5] * 9)
    pages = {
        "failed": [unmapped],
        "blank": [
            b"", text(72, 700, "   "), b"/Empty Do", b"1 1 1 rg 0 0 612 792 re f", b"0 0 612 792 re W n",
            b"1 g 0 0 612 792 re f /Empty Do",
        ],
        "image": [b"0 0 612 792 re f", b"1 1 1 rg 0 0 50 50 re B", b"/Drawn Do", b"0 0 m 9 9 l S"],
    }
    notes = [note for note, contents in pages.items() for _ in contents]
    got = _read(_pdf(tmp_path / "a.pdf", [c for contents in pages.values() for c in contents], {1: "a"}))
    assert [got.notes[i] for i in range(1, len(got) + 1)] == notes and set(got) == {""}


def test_a_page_blank_up_to_the_cap_was_cut(tmp_path) -> None:
    pages = _read(_pdf(tmp_path / "a.pdf", [text(72, 700, "   ") + text(72, 600, "late")], {1: "a"}), max_page_chars=1)
    assert pages == [""] and pages.notes == {1: "truncated"}


def test_an_unreadable_page_past_the_cap_is_unreadable_not_cut(tmp_path) -> None:
    page = _glyphs(20, 700, [9] * 60, 1)
    pages = _read(_pdf(tmp_path / "a.pdf", [text(72, 700, "Fine"), page], {1: "a", 9: "\0"}), max_page_chars=40)
    assert pages[1] == "" and pages.notes == {2: "failed"}


def test_a_page_whose_plain_read_fails_keeps_the_layout_text(mock_llm, tmp_path, monkeypatch, caplog) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(document([normal_page("1 Alpha"), normal_page("2 Beta"), normal_page("3 Gamma")]))
    with PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(path)
        total = sum(page.get_textpage().count_chars() for page in pdf)
        pdf.close()
    original, calls = pypdfium2.PdfTextPage.get_text_range, []

    def failing(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise pypdfium2.PdfiumError("cannot read")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pypdfium2.PdfTextPage, "get_text_range", failing)
    # the exact total: the page's characters are charged once
    client = _client(mock_llm, tmp_path / "lib", limits={"max_total_chars": total})
    got = client.submit_document(path)
    assert "2 Beta" in client.get_page_content(got["doc_id"], 2)[0]["text"]
    assert got["empty_pages"] == got["failed_pages"] == []
    assert "page 2: plain text failed (PdfiumError" in caplog.text
    assert "the layout's text is stored instead" in caplog.text
    json.dumps(got)
