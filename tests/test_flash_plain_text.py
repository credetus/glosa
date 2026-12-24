"""Flash mode stores each page's plain text and keeps the layout blocks' text for the outline."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from conftest import find_corpus_pdf
from glosa import GlosaClient
from glosa.config import DEFAULT_LIMITS
from glosa.errors import DocumentRejected
from mock_llm import plausible_reply
from test_flash_security import document, normal_page, text

ROWS = ["Production 806 460 353 284 1,989", "Imports 5 61 4 7 125", "Seed 25 14 16 3 58",
        "Exports 320 233 122 200 908", "Stocks 437 232 132 86 920"]


def table_page(title: str = "1. Wheat supply") -> bytes:
    parts = [text(72, 740, title, 18), text(72, 715, "Million bushels by class, for the marketing year.", 10)]
    for i, row in enumerate(ROWS):
        parts += [text(72 + 80 * k, 690 - 16 * i, cell, 10) for k, cell in enumerate(row.split())]
    return b"".join(parts)


@pytest.fixture
def make(mock_llm, tmp_path):
    mock_llm.default = plausible_reply

    def client(**limits):
        return GlosaClient(index={"model": "m", "storage_path": str(tmp_path / "lib"), "backend": mock_llm.backend()},
                           limits=limits or None)

    return client


def write(tmp_path: Path, pages: list[bytes], name: str = "a.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(document(pages))
    return path


def texts_of(client, doc_id):
    n = client.get_document(doc_id)["page_count"]
    return [p["text"] for p in client.get_page_content(doc_id, (1, n))]


def test_table_rows_stay_on_one_line(make, tmp_path) -> None:
    client = make()
    doc = client.submit_document(write(tmp_path, [table_page()]))["doc_id"]
    lines = texts_of(client, doc)[0].splitlines()
    assert [row for row in ROWS if row not in lines] == []


def test_a_page_whose_layout_is_too_complex_keeps_its_text(make, tmp_path, monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry, "MAX_LOOKUP_WORK", 200_000)
    dense = b"".join(b"BT /F1 0.25 Tf %.3f 400 Td (a) Tj ET\n" % (50 + i * 0.25) for i in range(2_000))
    client = make()
    doc = client.submit_document(write(tmp_path, [dense + text(72, 700, "Dense page heading"), normal_page()]))["doc_id"]
    assert "Dense page heading" in texts_of(client, doc)[0]


def test_pages_whose_layout_fails_keep_their_text_and_summary_input(make, tmp_path, monkeypatch) -> None:
    from glosa.flash import pages

    original = pages._cluster

    def failing(page, stats):
        if page.page_index in (1, 3):
            raise IndexError
        return original(page, stats)

    monkeypatch.setattr(pages, "_cluster", failing)
    client = make()
    doc = client.submit_document(write(tmp_path, [table_page(), normal_page(), table_page("3 Rye")]))["doc_id"]
    stored = texts_of(client, doc)
    assert ROWS[3] in stored[0] and ROWS[3] in stored[2] and "3 Rye" in stored[2]


def _no_layout(monkeypatch) -> None:
    from glosa.flash import pages

    def failing(page, stats):
        raise IndexError

    monkeypatch.setattr(pages, "_cluster", failing)


def test_a_short_document_without_layout_is_indexed_by_page(make, tmp_path, monkeypatch) -> None:
    _no_layout(monkeypatch)
    client = make()
    doc = client.submit_document(write(tmp_path, [table_page()] * 3))["doc_id"]
    assert client.get_document(doc)["toc_source"] == "pages"
    assert all(ROWS[0] in t for t in texts_of(client, doc))


def test_a_long_document_without_layout_is_not_called_a_scan(make, tmp_path, monkeypatch) -> None:
    _no_layout(monkeypatch)
    with pytest.raises(DocumentRejected) as err:
        make().submit_document(write(tmp_path, [table_page()] * 12))
    assert "standard" in str(err.value) and "scanned" not in str(err.value)


def test_drawing_object_cap_is_not_called_a_scan(make, tmp_path, monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry, "MAX_WALK_OBJECTS", 50)
    defaults = geometry._iter_text_objs.__defaults__
    monkeypatch.setattr(geometry._iter_text_objs, "__defaults__", (50,) + defaults[1:])
    page = b"".join(b"%d 10 m %d 20 l S\n" % (i, i) for i in range(100)) + table_page()
    client = make()
    doc = client.submit_document(write(tmp_path, [page]))["doc_id"]
    assert ROWS[0] in texts_of(client, doc)[0]


def test_one_parse_budget_per_submit(make, tmp_path, monkeypatch) -> None:
    from glosa.flash import _limits

    made = []
    original = _limits.ParseBudget.__init__

    def init(self, *args, **kwargs):
        made.append(1)
        original(self, *args, **kwargs)

    monkeypatch.setattr(_limits.ParseBudget, "__init__", init)
    make().submit_document(write(tmp_path, [normal_page()] * 2))
    assert len(made) == 1


def test_characters_are_charged_once(make, tmp_path) -> None:
    import pypdfium2

    path = write(tmp_path, [table_page(), normal_page()])
    pdf = pypdfium2.PdfDocument(str(path))
    total = sum(page.get_textpage().count_chars() for page in pdf)
    pdf.close()
    make(max_total_chars=total).submit_document(path)
    with pytest.raises(DocumentRejected, match="max_total_chars"):
        make(max_total_chars=total - 1).submit_document(path)


def test_outline_and_text_come_from_one_read_of_the_file(make, tmp_path, monkeypatch) -> None:
    """The file is opened once, so replacing it during the parse cannot mix two documents."""
    import glosa.flash.main as main

    path = write(tmp_path, [normal_page("1 First document")] * 2)
    other = write(tmp_path, [normal_page("1 Second document")] * 2, "b.pdf")
    original = main._detect

    def swap(*args, **kwargs):
        shutil.copyfile(other, path)
        return original(*args, **kwargs)

    monkeypatch.setattr(main, "_detect", swap)
    client = make()
    doc = client.submit_document(path)["doc_id"]
    assert all("First" in t and "Second" not in t for t in texts_of(client, doc))


@pytest.mark.parametrize("name", ["attention.pdf", "bert.pdf", "ecma404.pdf", "etsi303645.pdf"])
def test_same_pass_text_equals_plain_page_texts(name) -> None:
    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, open_pdf, plain_page_texts

    path = find_corpus_pdf(name)
    if path is None:
        pytest.skip(f"{name} is not available locally")
    with PDFIUM_LOCK:
        got = extract_toc(open_pdf(path), close_document=True, with_plain_texts=True)
        want = plain_page_texts(open_pdf(path), DEFAULT_LIMITS, source=path)
        without = extract_toc(open_pdf(path), close_document=True)
    assert got.pop("plain_texts") == want
    assert got == without


def test_held_type3_pages_keep_their_plain_text(tmp_path) -> None:
    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, open_pdf, plain_page_texts
    from test_flash_type3 import small_print_pdf

    path = tmp_path / "t3.pdf"
    path.write_bytes(small_print_pdf())
    with PDFIUM_LOCK:
        got = extract_toc(open_pdf(path), close_document=True, with_plain_texts=True)["plain_texts"]
        want = plain_page_texts(open_pdf(path), DEFAULT_LIMITS)
    assert got == want and any(want)


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_table_rows_and_line_end_hyphens_in_both_modes(make, tmp_path, mode) -> None:
    lines = ["The regional author-", "ities published a well-", "known report."]
    page = table_page() + b"".join(text(72, 560 - 12 * i, line, 10) for i, line in enumerate(lines))
    client = make()
    stored = texts_of(client, client.submit_document(write(tmp_path, [page]), mode=mode)["doc_id"])[0]
    assert [row for row in ROWS if row not in stored.splitlines()] == []
    assert "\ufffe" not in stored and "author-\nities" in stored and "well-\nknown" in stored


def test_summaries_read_the_plain_text(make, tmp_path, mock_llm) -> None:
    make().submit_document(write(tmp_path, [table_page()]))
    prompts = [r["json"]["messages"][0]["content"] for r in mock_llm.requests]
    assert any(all(row in prompt for row in ROWS) for prompt in prompts)


def test_a_time_limit_during_the_plain_read_is_raised(make, tmp_path, monkeypatch) -> None:
    from glosa.errors import GlosaError
    from glosa.pdf import PlainPages

    class TimeLimit(Exception):
        pass

    def expired(self, *args):
        raise TimeLimit

    monkeypatch.setattr(PlainPages, "read", expired)
    with pytest.raises(GlosaError) as err:
        make().submit_document(write(tmp_path, [normal_page()]))
    assert isinstance(err.value.__cause__, TimeLimit)


# --------------------------------------------------------------------------- landscape pages


def _chapters() -> bytes:
    from test_flash_security import document, text

    pages = []
    for i, name in enumerate(["Introduction", "Methods", "Data", "Results", "Discussion", "Conclusion"], 1):
        lines = [text(72, 690 - 14 * k, f"Line {k} about {name.lower()}, the words of a page.", 10) for k in range(30)]
        pages.append(text(72, 720, f"{i} {name}", 18) + b"".join(lines))
    return document(pages)


def _turned(path, rotation: int, out) -> None:
    """The same document as readers show it, with each page's content turned and a /Rotate to match."""
    import pypdfium2
    import pypdfium2.raw as c

    pdf = pypdfium2.PdfDocument(path)
    for page in pdf:
        x0, y0, x1, y1 = page.get_bbox()
        w, h = x1 - x0, y1 - y0
        turn, size = {
            90: ((0, 1, -1, 0, h + y0, -x0), (h, w)),
            180: ((-1, 0, 0, -1, x1, y1), (w, h)),
            270: ((0, -1, 1, 0, -y0, x1), (h, w)),
        }[rotation]
        assert c.FPDFPage_TransFormWithClip(page, c.FS_MATRIX(*turn), None)
        c.FPDFPage_SetMediaBox(page, 0, 0, *size)
        page.set_rotation(rotation)
        page.close()
    pdf.save(out)
    pdf.close()


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_turned_pages_give_the_same_outline_and_layout(tmp_path, rotation) -> None:
    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, open_pdf
    path, turned = tmp_path / "a.pdf", tmp_path / "b.pdf"
    path.write_bytes(_chapters())
    _turned(path, rotation, turned)
    with PDFIUM_LOCK:
        a, b = (extract_toc(open_pdf(p), close_document=True, with_plain_texts=True) for p in (path, turned))
    assert len(a["structure"]) >= 5
    assert b["structure"] == a["structure"] and b["page_texts"] == a["page_texts"]


def _spreads(rotation: int, *, shared: bool) -> bytes:
    """Three streams that each draw two chapters side by side, turned; every page shows one
    half. ``shared``: both pages of a stream name the same /Contents array."""
    from test_flash_security import build_pdf, stream, text

    matrix = {90: "0 1 -1 0 792 0", 180: "-1 0 0 -1 1224 792", 270: "0 -1 1 0 0 1224"}[rotation]
    halves = {
        90: ("0 0 792 612", "0 612 792 1224"),
        180: ("612 0 1224 792", "0 0 612 792"),
        270: ("0 612 792 1224", "0 0 792 612"),
    }[rotation]
    media = "0 0 1224 792" if rotation == 180 else "0 0 792 1224"
    chapters = [
        text(72, 720, f"{i} {name}", 18)
        + b"".join(text(72, 690 - 14 * k, f"Line {k} about {name.lower()}, the words of a page.", 10) for k in range(30))
        for i, name in enumerate(["Introduction", "Methods", "Data", "Results", "Discussion", "Conclusion"], 1)
    ]
    kids = " ".join(f"{10 + i} 0 R" for i in range(6))
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count 6 >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for i in range(6):
        k = i // 2
        contents = f"{200 + k} 0 R" if shared else f"[{100 + k} 0 R]"
        objs[10 + i] = (
            f"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /MediaBox [{media}] "
            f"/CropBox [{halves[i % 2]}] /Rotate {rotation} /Contents {contents} >>"
        ).encode()
    for k in range(3):
        drawn = b" Q q 1 0 0 1 612 0 cm ".join(chapters[2 * k : 2 * k + 2])
        objs[100 + k] = stream(f"q {matrix} cm q ".encode() + drawn + b" Q Q")
        objs[200 + k] = f"[{100 + k} 0 R]".encode()
    return build_pdf(objs)


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_turning_a_page_leaves_the_others_and_the_document_alone(rotation) -> None:
    import pypdfium2

    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, plain_page_texts

    def boxes(pdf) -> list[tuple]:
        found = []
        for page in pdf:
            found.append((page.get_rotation(), page.get_mediabox(), page.get_cropbox()))
            page.close()
        return found

    with PDFIUM_LOCK:
        results = [extract_toc(pypdfium2.PdfDocument(_chapters()), close_document=True)]  # upright
    for shared in (True, False):
        with PDFIUM_LOCK:
            pdf = pypdfium2.PdfDocument(_spreads(rotation, shared=shared))
            plain, drawn = list(plain_page_texts(pdf)), boxes(pdf)
            for _ in range(2):  # and a second look at an open document finds the same
                results.append(extract_toc(pdf, with_plain_texts=True))
                assert list(results[-1]["plain_texts"]) == plain == list(plain_page_texts(pdf))
                assert boxes(pdf) == drawn
            pdf.close()
    assert len(results[0]["structure"]) >= 5
    assert all(r["structure"] == results[0]["structure"] for r in results)
    assert all(r["page_texts"] == results[0]["page_texts"] for r in results)


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_a_page_that_cannot_be_turned_is_left_as_it_was(rotation) -> None:
    """A stray Q at the start of the content ends the turn before anything is drawn."""
    import pypdfium2

    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, plain_page_texts

    def look(pdf) -> list[tuple]:
        seen = []
        for page in pdf:
            bitmap = page.render(scale=0.5)
            seen.append((page.get_rotation(), page.get_mediabox(), bytes(bitmap.buffer)))
            bitmap.close()
            page.close()
        return seen

    data = _spreads(rotation, shared=False).replace(b"q ", b"Q ", 1)
    with PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(data)
        plain, drawn = list(plain_page_texts(pdf)), look(pdf)
        found = extract_toc(pdf, with_plain_texts=True)
        assert look(pdf) == drawn
        assert list(found["plain_texts"]) == plain == list(plain_page_texts(pdf))
        pdf.close()


def test_a_page_turned_on_its_side_is_read_as_drawn(tmp_path) -> None:
    """A /Rotate with text that is not turned to match: the text reads sideways, and the layout keeps it."""
    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, open_pdf
    path = tmp_path / "a.pdf"
    data = _chapters()
    with PDFIUM_LOCK:
        path.write_bytes(data)
        a = extract_toc(open_pdf(path), close_document=True)
        path.write_bytes(data.replace(b"/Type /Page ", b"/Type /Page /Rotate 90 "))
        b = extract_toc(open_pdf(path), close_document=True)
    assert b["structure"] == a["structure"] and b["page_texts"] == a["page_texts"]


def _replaced(replacement: str, content: bytes) -> bytes:
    """``content`` marked with a replacement text, as tagged PDFs do."""
    name = (b"\xfe\xff" + replacement.encode("utf-16-be")).hex().encode()
    return b"/Span <</ActualText<" + name + b">>> BDC " + content + b" EMC\n"


def _both_texts(data: bytes) -> tuple[list[str], dict]:
    """The plain text for standard mode, and what flash mode reads."""
    import pypdfium2

    from glosa.flash import extract_toc
    from glosa.pdf import PDFIUM_LOCK, plain_page_texts

    with PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(data)
        plain = list(plain_page_texts(pdf))
        flash = extract_toc(pdf, with_plain_texts=True)
        assert list(plain_page_texts(pdf)) == plain == list(flash["plain_texts"])
        pdf.close()
    return plain, flash


@pytest.mark.parametrize("blank", ["\t", "\t\x07", " ", "\u00a0", ""])
def test_a_paragraph_behind_a_blank_replacement_is_read(blank) -> None:
    lines = [f"Line {i} of a paragraph that is printed" for i in range(4)]
    page = (
        text(72, 700, "Article 59", 12)
        + _replaced(blank, text(72, 680, "(2)"))
        + _replaced(blank, b"".join(text(100, 680 - 14 * i, line) for i, line in enumerate(lines)))
        + text(72, 600, "The end.")
    )
    plain, flash = _both_texts(document([page, text(72, 700, "Another page")]))
    for found in (plain[0], flash["page_texts"][0]):
        assert all(line in found for line in ["Article 59", "(2)", *lines, "The end."])


@pytest.mark.parametrize(
    "replacement, drawn, wanted",
    [
        ("\t", ". . . . . . .", False),  # a row of dots before a page number
        (" ", "X", False),  # a space whose glyph has a meaningless code
        ("\u2022", "n", False),  # a bullet of a symbol font
        ("\u2022\u2022\u2022", "nnn", False),
        ("Wort", "ABCDEFGHIJ", False),  # a font whose codes mean nothing
        ("7", "ABCDEFGHIJ", False),
        ("\u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5", "ABCDEFGHIJ", False),  # Greek
        ("\u0410\u0411\u0411\u0410", "ABCDEFGHIJ", False),  # Cyrillic
        ("\u0628", "ABCDEFGHIJ", False),  # Arabic
        ("\u4e00", "ABCDEFGHIJ", False),
        ("\u2013", "a whole line of text", True),
        ("\u2022", "a whole line of text", True),
        (" ", "1.", True),
    ],
)
def test_only_a_blank_replacement_that_hides_text_is_ignored(replacement, drawn, wanted) -> None:
    page = text(72, 700, "Before") + _replaced(replacement, text(72, 680, drawn)) + text(72, 660, "After")
    plain, _ = _both_texts(document([page]))
    assert (drawn in plain[0]) is wanted
    assert "Before" in plain[0] and "After" in plain[0]
    if not wanted and replacement.strip():
        assert replacement in plain[0]


@pytest.mark.parametrize(
    "replacement, wanted",
    [
        (b"(\\t)", True),
        (b"()", True),
        (b"(\\245\\200)", True),  # PDFDocEncoding: a yen sign and a bullet
        (b"(\\225)", False),  # a Polish L
        (b"(\\357\\273\\277\\316\\224)", False),  # UTF-8: a Greek D
        (b"(\\357\\273\\277\\342\\200\\242)", True),  # UTF-8: a bullet
        (b"<fffe0900>", True),
        (b"<fffe9403>", False),
        (b"<feff001b0065006e001b0009>", True),  # a language code before the tab
        (b"<feff001b0065006e001b0041>", False),
    ],
)
def test_a_replacement_text_is_decoded_like_any_pdf_text(replacement, wanted) -> None:
    hidden = b"/Span <</ActualText " + replacement + b">> BDC " + text(72, 680, "a whole line") + b" EMC\n"
    plain, _ = _both_texts(document([text(72, 700, "Before") + hidden + text(72, 660, "After")]))
    assert ("a whole line" in plain[0]) is wanted


def test_replacements_on_one_page_are_judged_one_by_one() -> None:
    page = (
        _replaced("\t", text(72, 700, ". . . . ."))
        + _replaced("\t", text(72, 680, "Printed, and hidden"))
        + _replaced("\u2022", text(72, 660, "n"))
        + text(72, 640, "The end")
    )
    (plain,), _ = _both_texts(document([page]))
    assert "Printed, and hidden" in plain and "\u2022" in plain and ". ." not in plain


@pytest.mark.parametrize("inner", ["", "\t", " "])
def test_blank_replacements_inside_each_other_do_not_hide_text(inner) -> None:
    drawn = text(72, 700, "Printed, and hidden twice")
    page = _replaced("\t", _replaced(inner, drawn) + text(72, 680, "Hidden once")) + text(72, 660, "The end")
    plain, flash = _both_texts(document([page, text(72, 700, "Another page")]))
    for found in (plain[0], flash["page_texts"][0]):
        assert all(line in found for line in ["Printed, and hidden twice", "Hidden once", "The end"])


def test_the_one_digit_cells_of_a_hidden_table_row_are_read() -> None:
    cells = ["7", "12", "9", "105"]
    row = b"".join(_replaced(" ", text(72 + 60 * i, 680, cell)) for i, cell in enumerate(cells))
    (plain,), _ = _both_texts(document([text(72, 700, "Before") + row + text(72, 660, "After")]))
    assert plain.split() == ["Before", *cells, "After"]


@pytest.mark.parametrize("shift", [0, 1.5, 3])
def test_a_hidden_second_copy_of_the_text_stays_hidden(shift) -> None:
    """A shadow, or a layer drawn twice: one word per text object, as writers that kern do."""
    words = [(72 + 90 * i, 700 - 30 * j, f"word{i}{j}") for j in range(3) for i in range(4)]
    copy = b"".join(text(x + shift, y - shift, word, 20) for x, y, word in words)
    page = _replaced(" ", copy) + b"".join(text(x, y, word, 20) for x, y, word in words)
    (plain,), _ = _both_texts(document([page]))
    assert plain.split() == [word for _, _, word in words]


def test_a_symbol_drawn_from_pieces_keeps_its_replacement() -> None:
    """The font gives the pieces of a tall brace no meaning: PDFium returns their bare codes."""
    from test_flash_security import stream

    names = {ord(c): b"g%d" % i for i, c in enumerate("8>:<", 1)}
    font = (
        b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0]"
        b" /CharProcs << " + b" ".join(b"/%s 40 0 R" % n for n in names.values()) + b" >> /Encoding <<"
        b" /Type /Encoding /Differences [" + b" ".join(b"%d /%s" % item for item in names.items()) + b"] >>"
        b" /FirstChar 56 /LastChar 62 /Widths [600 600 600 600 600 600 600] /Resources << >> >>"
    )
    glyph = stream(b"600 0 0 0 600 700 d1 50 0 400 600 re f")
    brace = b"".join(text(100, 700 - 10 * i, piece, 10) for i, piece in enumerate("8>><>>:"))
    (plain,), _ = _both_texts(document([_replaced("{", brace)], extra={3: font, 40: glyph}))
    assert plain.strip() == "{"


def test_a_blank_replacement_inside_one_with_letters_is_left_alone() -> None:
    inner = _replaced(" ", text(72, 680, "Chapter")) + _replaced(" ", text(125, 680, "X"))
    page = text(72, 700, "Before") + _replaced("Chapter One Two", inner + text(140, 680, "One Two"))
    (plain,), _ = _both_texts(document([page]))
    assert plain.count("Chapter One Two") == 1


def test_marks_that_are_never_closed_do_not_hide_the_end_of_a_page() -> None:
    opened = _replaced("\t", b"").removesuffix(b" EMC\n")
    page = b"".join(opened + text(72, 700 - 14 * i, f"Paragraph {i}.") for i in range(40))
    (plain,), _ = _both_texts(document([page]))
    assert all(f"Paragraph {i}." in plain for i in range(40))


def test_a_page_with_too_many_nested_replacements_is_left_alone(monkeypatch) -> None:
    from glosa.flash.parser_pdfium_charlevel import hidden_text

    page = b"".join(_replaced(" ", _replaced(" ", text(72, 700 - 14 * i, f"Hidden line {i}"))) for i in range(20))
    monkeypatch.setattr(hidden_text, "_MAX_COVERS", 40)
    assert "Hidden line 19" in _both_texts(document([page]))[0][0]
    monkeypatch.setattr(hidden_text, "_MAX_COVERS", 39)
    assert "Hidden" not in _both_texts(document([page]))[0][0]


def test_a_page_with_too_much_replacement_text_is_left_alone(monkeypatch) -> None:
    """Many marks can share one long text, and PDFium decodes it again for each of them."""
    from glosa.flash.parser_pdfium_charlevel import hidden_text

    page = b"".join(_replaced(" " * 50, text(72, 700 - 14 * i, f"Hidden line {i}")) for i in range(20))
    size = 2 + 2 * 50  # the byte order mark and 50 spaces
    monkeypatch.setattr(hidden_text, "_MAX_REPLACEMENT_BYTES", 20 * size)
    assert "Hidden line 19" in _both_texts(document([page]))[0][0]
    monkeypatch.setattr(hidden_text, "_MAX_REPLACEMENT_BYTES", 20 * size - 1)
    assert "Hidden" not in _both_texts(document([page]))[0][0]


def test_the_time_limit_is_checked_at_every_replacement() -> None:
    import pypdfium2

    from glosa.flash._limits import ParseBudget, ParseBudgetExceeded
    from glosa.flash.parser_pdfium_charlevel.hidden_text import load_text_page

    pdf = pypdfium2.PdfDocument(document([_replaced(" ", text(72, 700, "Hidden line"))]))
    page = pdf[0]
    with pytest.raises(ParseBudgetExceeded):
        load_text_page(pdf, 0, page, ParseBudget(1000, -1))
    page.close()
    pdf.close()
