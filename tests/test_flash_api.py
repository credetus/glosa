"""glosa.flash entry points: lazy import, data loading, document ownership, tree post-processing."""

from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import find_corpus_pdf
from glosa.flash import FLAT_TREE_MAX_NODES, flash_rejection_reason, prepare_structure


def _run_python(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_import_is_lazy() -> None:
    loaded = _run_python(
        "import sys, glosa, glosa.flash\n"
        "mods = [m for m in sys.modules if m.startswith(('pypdfium2', 'glosa.flash.main', 'glosa.flash.model',"
        " 'glosa.flash.parser_pdfium_charlevel', 'glosa.flash.data', 'httpx', 'sqlite3'))]\n"
        "print(sorted(mods))"
    )
    assert loaded == "[]"
    assert _run_python("import sys, glosa; print('glosa.flash' in sys.modules)") == "False"


def test_engine_import_reads_no_data() -> None:
    out = _run_python(
        "import glosa.flash.main, glosa.flash.embedded_toc\n"
        "from glosa.flash import data, _lazy\n"
        "from glosa.flash.heading_detection.keyword_tables import SECTION_KEYWORDS_TRIE\n"
        "from glosa.flash.classification.keyword_tables import BOILERPLATE_TRIE\n"
        "print(len(data._CACHE), SECTION_KEYWORDS_TRIE.built, BOILERPLATE_TRIE.built,"
        " any(t.built for t in _lazy._SHARED.values()))"
    )
    assert out == "0 False False False"


def test_tables_load_once() -> None:
    from glosa.flash import data
    from glosa.flash.heading_detection.keyword_tables import REFERENCES_SET, REFERENCES_TRIE
    from glosa.flash.tokens.tries import PhraseSet

    # The raw keyword lists are parsed for a build and not kept.
    first = data.dictionaries()
    assert data.dictionaries() is not first and data.dictionaries() == first
    assert "references" in first and first["references"]
    assert data.dictionary("references") == first["references"]
    assert data.dictionary("no-such-list") == []
    # Each table is built once and then reused.
    table = REFERENCES_TRIE.get()
    assert isinstance(table, PhraseSet) and REFERENCES_TRIE.get() is table and REFERENCES_TRIE.built
    assert "references" in REFERENCES_SET
    assert data.script_buckets() is data.script_buckets() and len(data.script_buckets()) == 4096
    assert data.normalized_unicodes() is data.normalized_unicodes() and data.normalized_unicodes()


def test_blank_document_is_left_open() -> None:
    import pypdfium2

    from glosa.flash import extract_toc

    pdf = pypdfium2.PdfDocument.new()
    try:
        for _ in range(3):
            pdf.new_page(612, 792).close()
        result = extract_toc(pdf)
        assert result == {
            "structure": [],
            "page_texts": ["", "", ""],
            "toc_source": "detected",
            "doc_title": None,
            "has_abstract_or_references_section": False,
        }
        assert len(pdf) == 3  # still open and usable
        page = pdf[0]
        page.close()
    finally:
        pdf.close()
    structure, source = prepare_structure(result)
    assert (structure, source) == ([], "unreadable")
    assert "no text layer" in flash_rejection_reason(structure, source)


def test_path_input_and_bookmark_cap() -> None:
    path = find_corpus_pdf("attention.pdf")
    if path is None:
        pytest.skip("attention.pdf is not available locally")
    import pypdfium2

    from glosa.flash import extract_toc
    from glosa.flash.embedded_toc import read_bookmarks

    result = extract_toc(path, use_embedded_toc=True)
    assert result["toc_source"] == "bookmarks"
    assert len(result["page_texts"]) == 15
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        entries = read_bookmarks(pdf)
        assert len(entries) == 22 and entries[0]["page"] >= 1
        assert len(read_bookmarks(pdf, max_entries=5)) == 5
        assert len(pdf) == 15
    finally:
        pdf.close()


def test_page_limit_rejects() -> None:
    import pypdfium2

    from glosa.config import Limits
    from glosa.errors import DocumentRejected
    from glosa.flash import extract_toc

    pdf = pypdfium2.PdfDocument.new()
    try:
        for _ in range(3):
            pdf.new_page(100, 100).close()
        with pytest.raises(DocumentRejected):
            extract_toc(pdf, limits=Limits(max_pages=2))
    finally:
        pdf.close()


def test_prepare_structure_pages_fallback() -> None:
    structure, source = prepare_structure({"structure": [], "page_texts": ["a", "", "b"], "toc_source": "detected"})
    assert source == "pages"
    assert structure == [
        {"title": "Page 1", "node_id": "0000", "start_index": 1, "end_index": 1},
        {"title": "Page 2", "node_id": "0001", "start_index": 2, "end_index": 2},
        {"title": "Page 3", "node_id": "0002", "start_index": 3, "end_index": 3},
    ]
    assert flash_rejection_reason(structure, source) is None
    many, source = prepare_structure({"structure": [], "page_texts": ["x"] * (FLAT_TREE_MAX_NODES + 1)})
    assert source == "pages"
    reason = flash_rejection_reason(many, source)
    assert reason is not None and "mode='standard'" in reason
    assert "PageIndex" not in reason


def test_prepare_structure_preface_and_intro() -> None:
    texts = ["Cover", "Foreword text", "Introduction\nbody", "more", "Background\nbody"]
    result = {
        "structure": [
            {"title": "Introduction", "node_id": "0000", "start_index": 3, "end_index": 5, "nodes": [
                {"title": "Background", "node_id": "0001", "start_index": 5, "end_index": 5},
            ]},
        ],
        "page_texts": texts,
        "toc_source": "detected",
    }
    structure, source = prepare_structure(result)
    assert source == "detected"
    assert structure[0] == {"title": "Preface", "start_index": 1, "end_index": 2, "node_id": "0000"}
    intro = structure[1]["nodes"][0]
    assert intro["title"] == "Introduction (intro)"
    assert (intro["start_index"], intro["end_index"]) == (3, 4)
    assert [n["node_id"] for n in (structure[1], intro, structure[1]["nodes"][1])] == ["0001", "0002", "0003"]


def test_rejection_reasons() -> None:
    assert "could not extract" in flash_rejection_reason([], "detected")
    assert flash_rejection_reason([{"title": "A"}], "bookmarks") is None
