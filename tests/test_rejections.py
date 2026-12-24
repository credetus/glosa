"""DocumentRejected.reason: every raise site names one, and real files give the right one."""

from __future__ import annotations

import ast
import pickle
from pathlib import Path

import pytest

import glosa
from glosa import DocumentRejected, GlosaClient
from glosa.errors import REJECTION_REASONS
from mock_llm import MockLLM, plausible_reply

SRC = Path(glosa.__file__).parent


def _pdf(path: Path, pages: list[bytes]) -> Path:
    kids = b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(len(pages)))
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Count %d/Kids[%s]>>" % (len(pages), kids),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    for i, content in enumerate(pages):
        objects += [
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>"
            % (5 + 2 * i),
            b"<</Length %d>>stream\n%s\nendstream" % (len(content), content),
        ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    path.write_bytes(
        out + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    )
    return path


TEXT = b"BT /F1 12 Tf 72 700 Td (A line of text) Tj ET\n"


@pytest.fixture
def make(mock_llm: MockLLM, store_dir: Path):
    mock_llm.default = plausible_reply
    return lambda **limits: GlosaClient(
        index={"model": "m", "backend": mock_llm.backend(), "storage_path": str(store_dir)},
        limits=limits,
    )


def test_every_raise_site_names_a_known_reason() -> None:
    literals: set[str] = set()
    for file in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "DocumentRejected":
                given = [k.value for k in node.keywords if k.arg == "reason"]
                assert given, f"{file.name}:{node.lineno} has no reason"
                literals |= {
                    c.value
                    for c in ast.walk(given[0])
                    if isinstance(c, ast.Constant) and c.value != "unreadable"
                }
    assert literals <= REJECTION_REASONS


def test_reason_survives_pickling() -> None:
    exc = pickle.loads(pickle.dumps(DocumentRejected("m", reason="no_text")))
    assert (exc.reason, exc.code, exc.status_code, str(exc)) == (
        "no_text",
        "DOCUMENT_REJECTED",
        422,
        "m",
    )
    assert DocumentRejected("m").reason is None


@pytest.mark.parametrize("mode", ["flash", "standard"])
@pytest.mark.parametrize(
    ("content", "limits", "reason"),
    [
        (b"", {}, "not_pdf"),
        (b"hello", {}, "not_pdf"),
        (b"%PDF-1.4\nbroken", {}, "damaged"),
        ([b""], {}, "no_text"),
        ([TEXT] * 3, {"max_pages": 2}, "too_large"),
        ([TEXT] * 3, {"max_file_bytes": 100}, "too_large"),
        ([TEXT] * 3, {"max_total_chars": 20}, "too_large"),
    ],
)
def test_reasons(make, tmp_path: Path, mode: str, content, limits: dict, reason: str) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(content) if isinstance(content, bytes) else _pdf(path, content)
    with pytest.raises(DocumentRejected) as info:
        make(**limits).submit_document(path, mode=mode)
    assert info.value.reason == reason


def test_no_structure_is_the_reason_standard_mode_can_solve(make, tmp_path: Path) -> None:
    path = _pdf(tmp_path / "a.pdf", [TEXT] * 11)
    with pytest.raises(DocumentRejected) as info:
        make().submit_document(path)
    assert info.value.reason == "no_structure"
    assert make().submit_document(path, mode="standard")["doc_id"]


def test_the_deadline_is_looked_at_inside_a_page_of_overlapping_texts() -> None:
    from glosa.flash._limits import ParseBudgetExceeded
    from glosa.flash.parser_pdfium_charlevel.geometry import ObjIndex

    index = ObjIndex([{"l": 0, "r": 10, "b": 0, "t": 10}] * 50_000)
    looks = []

    def check() -> None:
        looks.append(1)
        if len(looks) == 3:
            raise ParseBudgetExceeded("late")

    index.check = check
    with pytest.raises(ParseBudgetExceeded):
        for _ in range(1000):
            index.candidates(5)


def test_page_past_the_object_limit_keeps_its_text(make, tmp_path: Path, monkeypatch, caplog) -> None:
    from glosa.flash.parser_pdfium_charlevel import geometry

    monkeypatch.setattr(geometry._iter_text_objs, "__defaults__", (50, None, None, True))
    path = _pdf(tmp_path / "a.pdf", [TEXT, b"0 0 m 1 1 l S\n" * 60 + TEXT])
    client = make()
    doc = client.submit_document(path)["doc_id"]
    assert ["A line of text" in p["text"] for p in client.get_page_content(doc, "1-2")] == [
        True,
        True,
    ]
    assert "page 2" in caplog.text and "more than 50 " in caplog.text
    alone = _pdf(tmp_path / "b.pdf", [b"0 0 m 1 1 l S\n" * 60 + TEXT])
    assert (
        "A line of text"
        in client.get_page_content(client.submit_document(alone)["doc_id"], 1)[0]["text"]
    )
