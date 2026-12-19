"""Flash parity: glosa.flash.extract_toc against the committed goldens.

Each golden in tests/golden/ was produced by the reference engine (pageindex
0.8.13, sequential, PyPDF2 repair layer off, PDFium view box; see
tests/golden/README.md). For every corpus PDF that is present locally, both
with and without embedded bookmarks, the structure, toc_source, doc_title,
abstract/references flag, per-page view box and every page text (by sha256)
must match exactly. A missing PDF skips its cases.

The one exception is ``structure`` where a file in tests/golden/deviations/
records glosa's deliberate difference (headings matched against every
bookmark on their page; see tests/golden/README.md and
scripts/record_deviations.py). That structure is expected instead, and it
must still differ from the reference's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import find_corpus_pdf

GOLDEN = Path(__file__).resolve().parent / "golden"
DEVIATIONS = GOLDEN / "deviations"
FLAGS = ("toc", "notoc")


def _names() -> list[str]:
    path = GOLDEN / "corpus.json"
    if not path.is_file():
        return []
    corpus = json.loads(path.read_text(encoding="utf-8"))
    return [doc["name"] for doc in corpus["documents"]]


CASES = [
    (name, flag)
    for name in _names()
    for flag in FLAGS
    if (GOLDEN / f"{Path(name).stem}.{flag}.json").is_file()
]

_RESULTS: dict[tuple[str, bool], dict[str, Any]] = {}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _run(pdf_path: Path, use_embedded_toc: bool) -> dict[str, Any]:
    key = (str(pdf_path), use_embedded_toc)
    if key not in _RESULTS:
        import pypdfium2

        from glosa.flash import extract_toc
        from glosa.flash.parser_pdfium_charlevel.char_extract import _page_view_rect
        from glosa.flash.parser_pdfium_charlevel.pipeline import _page_bbox

        pdf = pypdfium2.PdfDocument(str(pdf_path))
        try:
            result = extract_toc(pdf, use_embedded_toc=use_embedded_toc)
            boxes = []
            for index in range(len(pdf)):
                page = pdf[index]
                try:
                    box = _page_bbox(page)
                    boxes.append(list(_page_view_rect(page, box, box)))
                finally:
                    page.close()
            result["_view_boxes"] = boxes
        finally:
            pdf.close()
        _RESULTS.clear()  # keep one result alive at a time
        _RESULTS[key] = result
    return _RESULTS[key]


@pytest.mark.golden
@pytest.mark.parametrize(("name", "flag"), CASES, ids=[f"{Path(n).stem}-{f}" for n, f in CASES])
def test_flash_matches_golden(name: str, flag: str) -> None:
    golden = json.loads((GOLDEN / f"{Path(name).stem}.{flag}.json").read_text(encoding="utf-8"))
    pdf_path = find_corpus_pdf(name)
    if pdf_path is None:
        pytest.skip(f"{name} is not available locally")
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != golden["pdf_sha256"]:
        pytest.skip(f"{name} does not match the pinned sha256")

    result = _run(pdf_path, golden["use_embedded_toc"])

    assert set(result) - {"_view_boxes"} == {
        "structure", "page_texts", "toc_source", "doc_title", "has_abstract_or_references_section",
    }
    assert len(result["page_texts"]) == golden["page_count"]
    assert result["_view_boxes"] == golden["page_view_boxes"]
    got_sha = [_sha(text) for text in result["page_texts"]]
    bad_pages = [i + 1 for i, (a, b) in enumerate(zip(got_sha, golden["page_text_sha256"])) if a != b]
    assert not bad_pages, f"page texts differ on pages {bad_pages[:20]}"
    assert [len(text) for text in result["page_texts"]] == golden["page_text_len"]
    assert result["doc_title"] == golden["doc_title"]
    assert result["toc_source"] == golden["toc_source"]
    assert result["has_abstract_or_references_section"] == golden["has_abstract_or_references_section"]
    expected = golden["structure"]
    deviation_path = DEVIATIONS / f"{Path(name).stem}.{flag}.json"
    if deviation_path.is_file():
        deviation = json.loads(deviation_path.read_text(encoding="utf-8"))
        assert deviation["pdf_sha256"] == golden["pdf_sha256"]
        assert deviation["structure"] != golden["structure"], (
            "the deviation no longer differs from the reference: run scripts/record_deviations.py"
        )
        expected = deviation["structure"]
    assert result["structure"] == expected
