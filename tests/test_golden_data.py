"""Consistency checks for the committed flash parity goldens (tests/golden/).

These validate the data itself: schema, tree invariants, that no page text is
stored, that the summary matches the files, and (when the corpus PDFs are
present locally) that the PDFs match their pins and that glosa's own pypdfium2
reproduces the patched view boxes. One optional test re-runs the reference
interpreter on a small PDF and requires a byte-identical golden. The
deliberate deviations (tests/golden/deviations/) are checked the same way.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from conftest import find_corpus_pdf

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
if not (GOLDEN / "corpus.json").is_file() or not (ROOT / "scripts" / "make_golden.py").is_file():
    # The sdist ships neither tests/golden/ nor scripts/.
    pytest.skip("golden data or scripts not available", allow_module_level=True)
FLAGS = ("toc", "notoc")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
TOC_SOURCES = {"detected", "bookmarks", "hybrid"}
GOLDEN_KEYS = [
    "name",
    "pdf_sha256",
    "config",
    "reference",
    "call",
    "pypdfium2",
    "pdfium",
    "use_embedded_toc",
    "page_count",
    "toc_source",
    "doc_title",
    "has_abstract_or_references_section",
    "pages_parsed_with_pypdf2",
    "structure",
    "page_text_sha256",
    "page_text_len",
    "page_view_boxes",
]
DEVIATIONS = GOLDEN / "deviations"
DEVIATION_KEYS = ["name", "pdf_sha256", "use_embedded_toc", "reason", "structure"]


def _load_script(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_glosa_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mg = _load_script("make_golden")
rd = _load_script("record_deviations")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


CORPUS = _read(GOLDEN / "corpus.json")["documents"]
NAMES = [d["name"] for d in CORPUS]


def _stem(name: str) -> str:
    return name[:-4]


def _golden(name: str, flag: str, config: str = "patched") -> dict[str, Any]:
    base = GOLDEN if config == "patched" else GOLDEN / "stock"
    return _read(base / f"{_stem(name)}.{flag}.json")


def _walk(nodes: list[dict[str, Any]], parent: dict[str, Any] | None = None, depth: int = 0):
    for node in nodes:
        yield node, parent, depth
        yield from _walk(node.get("nodes") or [], node, depth + 1)


# --------------------------------------------------------------------------- #
# corpus.json
# --------------------------------------------------------------------------- #


def test_corpus_schema():
    assert len(NAMES) == len(set(NAMES)) >= 8
    kinds = set()
    for doc in CORPUS:
        kinds.add(doc["source"])
        assert doc["name"].endswith(".pdf") and "/" not in doc["name"] and "\\" not in doc["name"]
        assert HEX64.match(doc["sha256"])
        assert isinstance(doc["pages"], int) and doc["pages"] > 0
        assert isinstance(doc["bookmarks"], int) and doc["bookmarks"] >= 0
        assert doc["description"]
        if doc["source"] == "local":  # found by name; no local path is ever committed
            assert "path" not in doc and "url" not in doc
        else:
            assert doc["url"].startswith("https://")
            assert (doc["source"] == "archive") == ("archive_member" in doc)
    assert kinds == {"download", "archive", "local"}


def test_corpus_covers_the_required_kinds():
    by = {d["name"]: d for d in CORPUS}
    for required in ("attention.pdf", "bitcoin.pdf", "deepseek-r1.pdf", "deepseek-v3.pdf"):
        assert required in by
    assert any(d["bookmarks"] == 0 for d in CORPUS)  # printed TOC, no bookmarks
    assert any(d["page_size"][0] < 600 and d["page_size"][1] > 800 for d in CORPUS)  # A4
    a4_inherited = [d for d in CORPUS if d["mediabox_inherited"] and d["page_size"][1] > 800]
    assert a4_inherited, "need an A4 document whose MediaBox is inherited from the page tree"


def test_corpus_json_matches_fetch_script_pins():
    fc = _load_script("fetch_corpus")
    pins = {s.name: s.sha256 for s in fc.SOURCES}
    assert {d["name"]: d["sha256"] for d in CORPUS} == pins


# --------------------------------------------------------------------------- #
# Golden files
# --------------------------------------------------------------------------- #


def test_golden_file_set_is_exact():
    expected = {f"{_stem(n)}.{f}.json" for n in NAMES for f in FLAGS}
    found = {p.name for p in GOLDEN.glob("*.json")} - {"corpus.json"}
    assert found == expected
    stock_found = {p.name for p in (GOLDEN / "stock").glob("*.json")} - {"summary.json"}
    assert stock_found == expected


@pytest.mark.parametrize("config", ["patched", "stock"])
@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("name", NAMES)
def test_golden_schema(name, flag, config):
    g = _golden(name, flag, config)
    doc = next(d for d in CORPUS if d["name"] == name)
    assert list(g) == GOLDEN_KEYS
    assert g["name"] == name and g["pdf_sha256"] == doc["sha256"] and g["config"] == config
    assert g["reference"] == "pageindex 0.8.13"
    assert g["use_embedded_toc"] is (flag == "toc")
    n = g["page_count"]
    assert n == doc["pages"]
    assert len(g["page_text_sha256"]) == len(g["page_text_len"]) == len(g["page_view_boxes"]) == n
    assert all(HEX64.match(h) for h in g["page_text_sha256"])
    assert all(isinstance(k, int) and k >= 0 for k in g["page_text_len"])
    for x0, y0, x1, y1 in g["page_view_boxes"]:
        assert x1 - x0 > 0 and y1 - y0 > 0
    assert g["toc_source"] in TOC_SOURCES
    if flag == "notoc":
        assert g["toc_source"] == "detected"
    assert g["doc_title"] is None or isinstance(g["doc_title"], str)
    assert isinstance(g["has_abstract_or_references_section"], bool)
    if config == "patched":
        assert g["pages_parsed_with_pypdf2"] == 0
    else:
        assert g["pages_parsed_with_pypdf2"] == n  # stock really used PyPDF2 on every page


@pytest.mark.parametrize("config", ["patched", "stock"])
@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("name", NAMES)
def test_structure_invariants(name, flag, config):
    g = _golden(name, flag, config)
    _check_structure(g["structure"], g["page_count"])


def _check_structure(structure: list[dict[str, Any]], n: int) -> None:
    ids = []
    for node, parent, depth in _walk(structure):
        assert set(node) <= {"title", "node_id", "start_index", "end_index", "nodes"}
        assert isinstance(node["title"], str) and 0 < len(node["title"]) <= 300
        s, e = node["start_index"], node["end_index"]
        assert isinstance(s, int) and isinstance(e, int) and 1 <= s <= e <= n
        if parent is not None:  # a parent covers its subtree
            assert parent["start_index"] <= s and e <= parent["end_index"]
        if "nodes" in node:
            assert node["nodes"], "children lists are omitted rather than empty"
        assert depth < 16
        ids.append(node["node_id"])
    assert ids == [f"{i:04d}" for i in range(len(ids))]  # preorder ids


@pytest.mark.parametrize("name", NAMES)
def test_without_bookmarks_toc_equals_notoc(name):
    doc = next(d for d in CORPUS if d["name"] == name)
    for config in ("patched", "stock"):
        toc, notoc = _golden(name, "toc", config), _golden(name, "notoc", config)
        # Everything before the bookmark stage is identical.
        assert toc["page_text_sha256"] == notoc["page_text_sha256"]
        assert toc["doc_title"] == notoc["doc_title"]
        if doc["bookmarks"] == 0:
            assert toc["toc_source"] == "detected"
            assert toc["structure"] == notoc["structure"]


def test_deviations_are_bookmark_structures_only():
    """A deviation replaces only the structure of a bookmarked document's ``toc`` golden."""
    paths = sorted(DEVIATIONS.glob("*.json"))
    assert paths, "tests/golden/deviations/ is empty"
    for path in paths:
        deviation = _read(path)
        assert list(deviation) == DEVIATION_KEYS, path.name
        assert deviation["name"] in NAMES and path.name == f"{_stem(deviation['name'])}.toc.json"
        golden = _golden(deviation["name"], "toc")
        assert golden["toc_source"] in {"bookmarks", "hybrid"}, path.name
        assert deviation["pdf_sha256"] == golden["pdf_sha256"]
        assert deviation["use_embedded_toc"] is True
        assert deviation["reason"] == rd.REASON
        assert deviation["structure"] != golden["structure"], f"{path.name} no longer deviates"
        _check_structure(deviation["structure"], golden["page_count"])


def test_goldens_store_no_page_text():
    for path in [*GOLDEN.glob("*.json"), *(GOLDEN / "stock").glob("*.json"), *DEVIATIONS.glob("*.json")]:
        raw = path.read_text(encoding="utf-8")
        assert '"page_texts"' not in raw

        def strings(obj: Any):
            if isinstance(obj, str):
                yield obj
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    yield k
                    yield from strings(v)
            elif isinstance(obj, list):
                for v in obj:
                    yield from strings(v)

        longest = max((len(s) for s in strings(json.loads(raw))), default=0)
        assert longest <= 400, f"{path.name} holds a {longest}-char string"


def test_summary_matches_the_golden_files():
    summary = _read(GOLDEN / "stock" / "summary.json")
    assert [e["name"] for e in summary["documents"]] == NAMES
    for entry in summary["documents"]:
        for flag in FLAGS:
            expect = mg.summarize_pair(
                _golden(entry["name"], flag), _golden(entry["name"], flag, "stock")
            )
            assert entry[flag] == expect


def test_readme_documents_every_corpus_file_and_the_patch():
    readme = (GOLDEN / "README.md").read_text(encoding="utf-8")
    for name in NAMES:
        assert name in readme
    for needle in (
        "pipeline._pypdf2",
        "pipeline._page_view_rect",
        "FPDF_GetPageBoundingBox",
        "f32_shortest",
        "make_golden.py",
        "fetch_corpus.py",
        "deviations/",
        "record_deviations.py",
    ):
        assert needle in readme


def test_golden_json_is_canonical():
    """Files are exactly what make_golden.dump_json writes (stable bytes for diffs)."""
    for path in [*GOLDEN.glob("*.json"), *(GOLDEN / "stock").glob("*.json"), *DEVIATIONS.glob("*.json")]:
        if path.name == "corpus.json":
            continue
        raw = path.read_bytes()
        assert b"\r\n" not in raw and raw.endswith(b"\n")
        text = json.dumps(json.loads(raw), ensure_ascii=False, indent=1) + "\n"
        assert raw == text.encode("utf-8"), path.name


# --------------------------------------------------------------------------- #
# Against the local corpus (skipped when the PDFs are absent)
# --------------------------------------------------------------------------- #


def _pdf_or_skip(name: str) -> Path:
    path = find_corpus_pdf(name)
    if path is None:
        pytest.skip(f"{name} not available locally (run scripts/fetch_corpus.py)")
    return path


@pytest.mark.golden
@pytest.mark.parametrize("name", NAMES)
def test_local_pdf_matches_pin(name):
    path = _pdf_or_skip(name)
    doc = next(d for d in CORPUS if d["name"] == name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == doc["sha256"]


@pytest.mark.golden
@pytest.mark.parametrize("name", NAMES)
def test_patched_view_boxes_match_glosa_pdfium(name):
    """The patched view box is f32_shortest(page.get_bbox()) on every page."""
    pdfium = pytest.importorskip("pypdfium2")
    path = _pdf_or_skip(name)
    g = _golden(name, "toc")
    pdf = pdfium.PdfDocument(str(path))
    try:
        assert len(pdf) == g["page_count"]
        for i, expected in enumerate(g["page_view_boxes"]):
            page = pdf[i]
            try:
                box = [mg.f32_shortest(float(v)) for v in page.get_bbox()]
            finally:
                page.close()
            assert box == expected, f"page {i + 1}"
    finally:
        pdf.close()


@pytest.mark.golden
def test_reference_reproduces_a_golden_byte_for_byte(tmp_path):
    """Re-run the reference (patched, workers=1) on bitcoin.pdf; needs GLOSA_REF_PYTHON."""
    ref_python = mg.default_ref_python()
    if ref_python is None or not ref_python.is_file():
        pytest.skip(f"reference interpreter not available (set {mg.REF_PYTHON_ENV})")
    path = _pdf_or_skip("bitcoin.pdf")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    if mg.dotenv_ancestor(cwd) is not None:
        pytest.skip("a .env exists above the temp dir")
    runner = mg.Runner(ref_python, cwd, tmp_path, timeout=120)
    doc = next(d for d in CORPUS if d["name"] == "bitcoin.pdf")
    for flag in FLAGS:
        raw = runner.run(path, "patched", toc=flag)
        out = tmp_path / f"bitcoin.{flag}.json"
        mg.dump_json(out, mg.golden_record(doc, raw))
        assert out.read_bytes() == (GOLDEN / f"bitcoin.{flag}.json").read_bytes()
