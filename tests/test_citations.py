"""Tests for glosa.citations: parsing, resolving and rendering citation tags."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from glosa.citations import (
    ANCHOR_PREFIX,
    LINK_STYLES,
    get_citations,
    parse_citations,
    resolve_citations,
)
from glosa.errors import InvalidInputError
from glosa.store import DocStore


def cites(text: str) -> list[tuple[str, int]]:
    return [(c["doc"], c["page"]) for c in parse_citations(text)]


# --------------------------------------------------------------------------- parse


def test_parse_basic_order_and_dedupe() -> None:
    text = (
        'A <cite doc="b.pdf" page="2"/> B <cite doc="a.pdf" page="1"/> '
        'C <cite doc="b.pdf" page="2"/> D <cite doc="b.pdf" page="3"/>'
    )
    assert parse_citations(text) == [
        {"doc": "b.pdf", "page": 2},
        {"doc": "a.pdf", "page": 1},
        {"doc": "b.pdf", "page": 3},
    ]


def test_parse_no_tags() -> None:
    assert parse_citations("") == []
    assert parse_citations("plain text with <b>html</b> and a < b > c") == []


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ("7", 7),
        ("007", 7),
        (" 7 ", 7),
        ("3-5", 3),  # a range: the first page counts
        ("3–5", 3),  # en dash
        ("3, 5", 3),  # a list: the first page counts
        ("3,5", 3),
        ("p. 12", 12),
        ("p.12", 12),
        ("pp. 4-6", 4),
        ("page 9", 9),
        ("Pages 9-10", 9),
        ("pg 2", 2),
        ("#4", 4),
        ("4 (table 2)", 4),
    ],
)
def test_parse_page_values(page: str, expected: int) -> None:
    assert cites(f'<cite doc="x.pdf" page="{page}"/>') == [("x.pdf", expected)]


@pytest.mark.parametrize("page", ["0", "-1", "", "abc", "one", "1234567890", "١٢", "１", "p.", "²"])
def test_parse_rejects_bad_pages(page: str) -> None:
    assert parse_citations(f'<cite doc="x.pdf" page="{page}"/>') == []


def test_parse_requires_doc_and_page() -> None:
    assert parse_citations('<cite page="3"/>') == []
    assert parse_citations('<cite doc="" page="3"/>') == []
    assert parse_citations('<cite doc="   " page="3"/>') == []
    assert parse_citations('<cite doc="x.pdf"/>') == []
    assert parse_citations("<cite>The Iliad</cite>") == []  # HTML <cite>, not a citation


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("<cite doc='single.pdf' page='3'/>", ("single.pdf", 3)),
        ('<cite doc = "spaced.pdf"  page = "3" />', ("spaced.pdf", 3)),
        ("<cite doc=bare.pdf page=3/>", ("bare.pdf", 3)),
        ("<cite doc=bare.pdf page=3>", ("bare.pdf", 3)),
        ('<CITE DOC="upper.pdf" PAGE="3"/>', ("upper.pdf", 3)),
        ('<cite page="3" doc="reordered.pdf"/>', ("reordered.pdf", 3)),
        ("<cite doc=\u201ccurly.pdf\u201d page=\u201c3\u201d/>", ("curly.pdf", 3)),
        ('<cite doc="O\'Reilly Notes.pdf" page="3"/>', ("O'Reilly Notes.pdf", 3)),
        ("<cite doc='Say \"hi\".pdf' page='3'/>", ('Say "hi".pdf', 3)),
        ('<cite doc="  padded.pdf  " page="3"/>', ("padded.pdf", 3)),
        ('<cite\ndoc="multi.pdf"\npage="3"\n/>', ("multi.pdf", 3)),
        ('<cite doc="x.pdf" page="3" block="b1" box="0,0,1,1"/>', ("x.pdf", 3)),
        ('<cite document="alias.pdf" pages="3-4"/>', ("alias.pdf", 3)),
        ('<cite doc="first.pdf" doc="second.pdf" page="3"/>', ("first.pdf", 3)),
        ('<cite doc="a/b/path.pdf" page="3">', ("a/b/path.pdf", 3)),
        ('<cite data-doc="no.pdf" doc="yes.pdf" page="3"/>', ("yes.pdf", 3)),
    ],
)
def test_parse_weird_quoting(tag: str, expected: tuple[str, int]) -> None:
    assert cites(f"claim {tag} more") == [expected]


@pytest.mark.parametrize(
    "name",
    [
        "東京レポート 2024.pdf",
        "Résumé — final.pdf",
        "📄 notes 🚀.pdf",
        "تقرير سنوي.pdf",
        "דוח שנתי.pdf",
        "Ünïcödé\u0301.pdf",
    ],
)
def test_parse_unicode_names(name: str) -> None:
    assert cites(f'Text<cite doc="{name}" page="12"/>.') == [(name, 12)]


def test_parse_ignores_malformed_tags() -> None:
    assert parse_citations('<cite doc="a.pdf" page="1"') == []  # never closed
    assert parse_citations('<citex doc="a.pdf" page="1"/>') == []
    assert parse_citations('<cite-x doc="a.pdf" page="1"/>') == []
    assert parse_citations("<doc=a.pdf;page=3>") == []  # the legacy managed-chat form is dropped
    assert parse_citations("[a.pdf, p. 3]") == []  # markdown references are prose
    assert parse_citations('<cite doc="a>b.pdf" page="1"/>') == []


def test_parse_rejects_non_text() -> None:
    for bad in (None, b"<cite/>", 3, ["x"]):
        with pytest.raises(InvalidInputError):
            parse_citations(bad)  # type: ignore[arg-type]


def test_parse_is_linear_on_hostile_input() -> None:
    attacks = [
        "<cite " + " " * 300_000,
        "<cite " * 60_000,
        '<cite doc="' * 60_000,
        "<cite doc=" + "a" * 300_000,
        '<cite doc="x" page="1">' + "y" * 300_000,
        '<cite doc="x" page="1">' * 20_000,
        "<cite a" + "=" * 300_000 + ">",
        "<cite " + "a " * 150_000 + ">",
        "<cite " + "a='" * 100_000 + ">",
    ]
    for text in attacks:
        start = time.perf_counter()
        parse_citations(text)
        resolve_citations(text)
        assert time.perf_counter() - start < 1.0, text[:30]


# --------------------------------------------------------------------------- get_citations


def test_get_citations_without_resolver() -> None:
    assert get_citations('x <cite doc="a.pdf" page="1"/>') == [
        {"doc": "a.pdf", "page": 1, "doc_id": None}
    ]
    assert get_citations("") == []


def test_get_citations_resolver_called_once_per_name() -> None:
    calls: list[str] = []

    def resolve(name: str) -> str | None:
        calls.append(name)
        return {"a.pdf": "gl-a", "b.pdf": "gl-b"}.get(name)

    text = (
        '<cite doc="a.pdf" page="1"/><cite doc="a.pdf" page="2"/>'
        '<cite doc="b.pdf" page="1"/><cite doc="zzz.pdf" page="1"/>'
        '<cite doc="zzz.pdf" page="2"/>'
    )
    out = get_citations(text, resolve=resolve)
    assert [(c["doc"], c["page"], c["doc_id"]) for c in out] == [
        ("a.pdf", 1, "gl-a"),
        ("a.pdf", 2, "gl-a"),
        ("b.pdf", 1, "gl-b"),
        ("zzz.pdf", 1, None),
        ("zzz.pdf", 2, None),
    ]
    assert calls == ["a.pdf", "b.pdf", "zzz.pdf"]


def test_get_citations_fallback_candidates() -> None:
    names = {"AT&T Report.pdf": "gl-att", "Q3.pdf": "gl-q3", "notes.pdf": "gl-notes"}
    calls: list[str] = []

    def resolve(name: str) -> str | None:
        calls.append(name)
        return names.get(name)

    text = (
        '<cite doc="AT&amp;T Report.pdf" page="1"/>'  # HTML-escaped by the model
        '<cite doc="`Q3.pdf`" page="2"/>'  # stray backticks
        "<cite doc=&quot;Q3.pdf&quot; page=3/>"  # escaped quotes, unquoted value
        '<cite doc="Research/2024/notes.pdf" page="4"/>'  # a path: matches by file name
        '<cite doc="C:\\docs\\notes.pdf" page="5"/>'
    )
    out = get_citations(text, resolve=resolve)
    assert [c["doc_id"] for c in out] == ["gl-att", "gl-q3", "gl-q3", "gl-notes", "gl-notes"]
    assert out[0]["doc"] == "AT&amp;T Report.pdf"  # the name as written is kept
    assert calls[:2] == ["AT&amp;T Report.pdf", "AT&T Report.pdf"]  # literal first


def test_get_citations_literal_name_wins_over_unescape() -> None:
    names = {"R&copy.pdf": "gl-literal", "R\u00a9.pdf": "gl-unescaped"}
    out = get_citations('<cite doc="R&copy.pdf" page="1"/>', resolve=names.get)
    assert out[0]["doc_id"] == "gl-literal"


def test_get_citations_resolver_errors_propagate() -> None:
    def resolve(name: str) -> str | None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        get_citations('<cite doc="a.pdf" page="1"/>', resolve=resolve)


def test_get_citations_with_store(tmp_path: Path) -> None:
    store = DocStore(tmp_path / "s")
    doc_id, _ = store.add_document(
        name="東京 Report.pdf",
        pages=["a"],
        tree=[],
        description=None,
        mode="flash",
        toc_source=None,
        metadata=None,
    )
    out = get_citations('x<cite doc="東京 Report.pdf" page="1"/>', resolve=store.find_id_by_name)
    assert out == [{"doc": "東京 Report.pdf", "page": 1, "doc_id": doc_id}]


# --------------------------------------------------------------------------- resolve_citations


def test_resolve_markdown_links() -> None:
    ids = {"a.pdf": "gl-a"}
    text = (
        'Alpha<cite doc="a.pdf" page="1"/>, beta<cite doc="b.pdf" page="2"/> and '
        'alpha again<cite doc="a.pdf" page="1"/>.'
    )
    new, citations = resolve_citations(text, resolve=ids.get)
    assert new == (
        "Alpha[[1]](#glosa-citation-01), beta[[2]](#glosa-citation-02) and "
        "alpha again[[1]](#glosa-citation-01)."
    )
    assert citations == [
        {"anchor": "glosa-citation-01", "index": 1, "doc": "a.pdf", "page": 1, "doc_id": "gl-a"},
        {"anchor": "glosa-citation-02", "index": 2, "doc": "b.pdf", "page": 2, "doc_id": None},
    ]
    assert ANCHOR_PREFIX == "glosa-citation-"


def test_resolve_keeps_inner_text_and_unrecognized_tags() -> None:
    text = (
        'A<cite doc="a.pdf" page="3">see table</cite> B<cite page="x"/> '
        'C<cite doc="a.pdf" page="0"/> <cite>Book Title</cite>'
    )
    new, citations = resolve_citations(text)
    assert new == (
        'A[[1]](#glosa-citation-01)see table B<cite page="x"/> '
        'C<cite doc="a.pdf" page="0"/> <cite>Book Title</cite>'
    )
    assert len(citations) == 1


def test_resolve_self_closing_does_not_swallow_text() -> None:
    text = 'A<cite doc="a.pdf" page="1"/> keep this </cite> end'
    new, _ = resolve_citations(text)
    assert new == "A[[1]](#glosa-citation-01) keep this </cite> end"


def test_resolve_open_tag_without_close() -> None:
    new, citations = resolve_citations('A<cite doc="a.pdf" page="1"> rest')
    assert new == "A[[1]](#glosa-citation-01) rest"
    assert citations[0]["doc"] == "a.pdf"


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("markdown", "x[[1]](#glosa-citation-01) y[[1]](#glosa-citation-01)inner"),
        ("plain", "x[1] y[1]inner"),
        ("strip", "x yinner"),
    ],
)
def test_resolve_styles(style: str, expected: str) -> None:
    text = 'x<cite doc="a.pdf" page="1"/> y<cite doc="a.pdf" page="1">inner</cite>'
    new, citations = resolve_citations(text, style=style)
    assert new == expected
    assert citations[0]["anchor"] == "glosa-citation-01"
    assert style in LINK_STYLES


def test_resolve_bad_arguments() -> None:
    with pytest.raises(InvalidInputError):
        resolve_citations("x", style="html")
    with pytest.raises(InvalidInputError):
        resolve_citations(None)  # type: ignore[arg-type]


def test_resolve_without_citations_returns_text_unchanged() -> None:
    text = "No citations here. <b>bold</b>"
    assert resolve_citations(text) == (text, [])


def test_resolve_many_citations_numbering() -> None:
    text = "".join(f'c{i}<cite doc="d.pdf" page="{i}"/>' for i in range(1, 121))
    new, citations = resolve_citations(text)
    assert len(citations) == 120
    assert citations[8]["anchor"] == "glosa-citation-09"
    assert citations[99]["anchor"] == "glosa-citation-100"
    assert "c100[[100]](#glosa-citation-100)c101" in new
    assert "<cite" not in new


def test_resolve_unicode_and_mixed_case() -> None:
    names: dict[str, Any] = {"東京.pdf": "gl-tokyo"}
    text = '東京について<CITE DOC="東京.pdf" PAGE="p. 2">表1</CITE>。'
    new, citations = resolve_citations(text, resolve=names.get)
    assert new == "東京について[[1]](#glosa-citation-01)表1。"
    assert citations[0]["doc_id"] == "gl-tokyo" and citations[0]["page"] == 2


def test_hostile_page_value_is_constant_time():
    import time

    from glosa.citations import parse_citations

    answer = '<cite doc="a.pdf" page="' + " " * 400_000 + 'x"/> <cite doc="a.pdf" page="  p. 7"/>'
    start = time.perf_counter()
    found = parse_citations(answer)
    assert time.perf_counter() - start < 1.0
    assert [(c["doc"], c["page"]) for c in found] == [("a.pdf", 7)]
