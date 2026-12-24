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
