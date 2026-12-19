"""Unit tests for scripts/fetch_corpus.py and scripts/make_golden.py (offline)."""

from __future__ import annotations

import http.server
import importlib.util
import io
import json
import math
import random
import struct
import sys
import tarfile
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "make_golden.py").is_file():  # e.g. an sdist (scripts/ not shipped)
    pytest.skip("scripts/ is not available", allow_module_level=True)


def _load_script(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_glosa_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


fc = _load_script("fetch_corpus")
mg = _load_script("make_golden")
rd = _load_script("record_deviations")

PDF_BYTES = b"%PDF-1.4\n% tiny test body\n%%EOF\n"


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


# --------------------------------------------------------------------------- #
# A local HTTP server
# --------------------------------------------------------------------------- #


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        routes = self.server.routes  # type: ignore[attr-defined]
        self.server.hits.append(self.path)  # type: ignore[attr-defined]
        status, headers, body = routes.get(self.path, (404, {}, b"not found"))
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        if "Content-Length" not in headers and status != 200:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[Any]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.routes = {}  # type: ignore[attr-defined]
    srv.hits = []  # type: ignore[attr-defined]
    srv.base = f"http://127.0.0.1:{srv.server_address[1]}"  # type: ignore[attr-defined]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def opener() -> urllib.request.OpenerDirector:
    # No environment proxies for the loopback server.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), fc._SafeRedirects())


def _src(server: Any, path: str, **kw: Any) -> Any:
    return fc.Source(kw.pop("name", "doc.pdf"), "test document", url=server.base + path, **kw)


# --------------------------------------------------------------------------- #
# fetch_corpus: downloads
# --------------------------------------------------------------------------- #


def test_download_installs_pdf_atomically(server, opener, tmp_path):
    server.routes["/a.pdf"] = (200, {}, PDF_BYTES)
    dest = tmp_path / "a.pdf"
    sha = fc.fetch_download(_src(server, "/a.pdf"), dest, opener=opener)
    assert dest.read_bytes() == PDF_BYTES
    assert sha == fc.sha256_file(dest)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pdf"]  # no .part left behind


def test_download_rejects_non_pdf(server, opener, tmp_path):
    server.routes["/x"] = (200, {}, b"<html>challenge</html>")
    with pytest.raises(fc.FetchError, match="%PDF-"):
        fc.fetch_download(_src(server, "/x"), tmp_path / "x.pdf", opener=opener)
    assert list(tmp_path.iterdir()) == []


def test_download_rejects_empty_body(server, opener, tmp_path):
    server.routes["/e"] = (200, {}, b"")
    with pytest.raises(fc.FetchError, match="%PDF-"):
        fc.fetch_download(_src(server, "/e"), tmp_path / "e.pdf", opener=opener)


def test_download_size_cap_while_streaming(server, opener, tmp_path):
    # No Content-Length (HTTP/1.0, connection close): the cap is enforced on the stream.
    server.routes["/big"] = (200, {}, PDF_BYTES + b"x" * 5000)
    with pytest.raises(fc.FetchError, match="cap"):
        fc.fetch_download(_src(server, "/big"), tmp_path / "big.pdf", max_bytes=1000, opener=opener)
    assert list(tmp_path.iterdir()) == []


def test_download_size_cap_from_content_length(server, opener, tmp_path):
    server.routes["/cl"] = (200, {"Content-Length": "999999"}, PDF_BYTES)
    with pytest.raises(fc.FetchError, match="Content-Length"):
        fc.fetch_download(_src(server, "/cl"), tmp_path / "cl.pdf", max_bytes=1000, opener=opener)


def test_download_http_error(server, opener, tmp_path):
    with pytest.raises(fc.FetchError, match="HTTP 404"):
        fc.fetch_download(_src(server, "/missing"), tmp_path / "m.pdf", opener=opener)


@pytest.mark.parametrize("target", ["file:///etc/passwd", "ftp://127.0.0.1/a.pdf", "data:,x"])
def test_download_refuses_non_http_redirect(server, opener, tmp_path, target):
    server.routes["/r"] = (302, {"Location": target}, b"")
    with pytest.raises(fc.FetchError, match="redirect"):
        fc.fetch_download(_src(server, "/r"), tmp_path / "r.pdf", opener=opener)
    assert list(tmp_path.iterdir()) == []


def test_download_follows_http_redirect(server, opener, tmp_path):
    server.routes["/old"] = (301, {"Location": "/new.pdf"}, b"")
    server.routes["/new.pdf"] = (200, {}, PDF_BYTES)
    fc.fetch_download(_src(server, "/old"), tmp_path / "n.pdf", opener=opener)
    assert (tmp_path / "n.pdf").read_bytes() == PDF_BYTES


def test_download_redirect_loop_is_bounded(server, opener, tmp_path):
    server.routes["/loop"] = (302, {"Location": "/loop"}, b"")
    with pytest.raises(fc.FetchError):
        fc.fetch_download(_src(server, "/loop"), tmp_path / "l.pdf", opener=opener)
    assert len(server.hits) <= fc.MAX_REDIRECTS + 2


def test_pin_mismatch_keeps_existing_file(server, opener, tmp_path):
    dest = tmp_path / "p.pdf"
    dest.write_bytes(PDF_BYTES)
    server.routes["/p.pdf"] = (200, {}, b"%PDF-1.7 different bytes")
    src = _src(server, "/p.pdf", sha256=fc.sha256_file(dest))
    with pytest.raises(fc.FetchError, match="sha256 mismatch"):
        fc.fetch_download(src, dest, opener=opener)
    assert dest.read_bytes() == PDF_BYTES
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.pdf"]


@pytest.mark.parametrize(
    "url", ["ftp://example.org/a.pdf", "file:///C:/a.pdf", "a.pdf", "https:///nohost"]
)
def test_check_url_rejects(url):
    with pytest.raises(fc.FetchError):
        fc.check_url(url)


def test_timeout_is_reported_as_fetch_error(opener, tmp_path):
    # A listening socket that never answers.
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    try:
        src = fc.Source("t.pdf", "x", url=f"http://127.0.0.1:{sock.getsockname()[1]}/t.pdf")
        with pytest.raises(fc.FetchError, match="network error"):
            fc.fetch_download(src, tmp_path / "t.pdf", timeout=0.3, opener=opener)
    finally:
        sock.close()


# --------------------------------------------------------------------------- #
# fetch_corpus: archive members
# --------------------------------------------------------------------------- #


def _tar_xz(members: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tf.addfile(info)
    return buf.getvalue()


def test_archive_member_is_installed(server, opener, tmp_path):
    blob = _tar_xz({"doc/a/readme.txt": b"hi", "doc/a/manual.pdf": PDF_BYTES})
    server.routes["/pkg.tar.xz"] = (200, {}, blob)
    src = _src(
        server,
        "/pkg.tar.xz",
        member="doc/a/manual.pdf",
        archive_sha256=__import__("hashlib").sha256(blob).hexdigest(),
    )
    dest = tmp_path / "manual.pdf"
    fc.fetch_archive_member(src, dest, opener=opener)
    assert dest.read_bytes() == PDF_BYTES
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manual.pdf"]


def test_archive_pin_mismatch(server, opener, tmp_path):
    server.routes["/pkg.tar.xz"] = (200, {}, _tar_xz({"m.pdf": PDF_BYTES}))
    src = _src(server, "/pkg.tar.xz", member="m.pdf", archive_sha256="0" * 64)
    with pytest.raises(fc.FetchError, match="archive sha256"):
        fc.fetch_archive_member(src, tmp_path / "m.pdf", opener=opener)
    assert list(tmp_path.iterdir()) == []


def test_archive_member_rules(tmp_path):
    archive = tmp_path / "a.tar.xz"
    archive.write_bytes(
        _tar_xz({"ok.pdf": PDF_BYTES, "../evil.pdf": PDF_BYTES}, links={"link.pdf": "/etc/passwd"})
    )
    out = io.BytesIO()
    size, _sha, head = fc.extract_member(archive, "ok.pdf", out)
    assert (size, head, out.getvalue()) == (len(PDF_BYTES), b"%PDF-", PDF_BYTES)
    with pytest.raises(fc.FetchError, match="no member"):
        fc.extract_member(archive, "nope.pdf", io.BytesIO())
    with pytest.raises(fc.FetchError, match="not a regular file"):
        fc.extract_member(archive, "link.pdf", io.BytesIO())
    with pytest.raises(fc.FetchError, match="over the cap"):
        fc.extract_member(archive, "ok.pdf", io.BytesIO(), max_bytes=10)
    # A hostile member name is only ever read into the given stream.
    fc.extract_member(archive, "../evil.pdf", io.BytesIO())
    assert not (tmp_path.parent / "evil.pdf").exists()


def test_corrupt_archive(tmp_path):
    archive = tmp_path / "bad.tar.xz"
    archive.write_bytes(b"\xfd7zXZ\x00 truncated garbage")
    with pytest.raises(fc.FetchError, match="bad archive"):
        fc.extract_member(archive, "x.pdf", io.BytesIO())


# --------------------------------------------------------------------------- #
# fetch_corpus: corpus.json bookkeeping
# --------------------------------------------------------------------------- #


def _real_pdf(path: Path, sizes=((595.0, 842.0), (612.0, 792.0))) -> bytes:
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    for w, h in sizes:
        pdf.new_page(w, h)
    pdf.save(str(path))
    pdf.close()
    return path.read_bytes()


def test_run_writes_corpus_json_and_keeps_failed_entries(server, opener, tmp_path, monkeypatch):
    data = _real_pdf(tmp_path / "src.pdf")
    server.routes["/good.pdf"] = (200, {}, data)
    corpus_dir, corpus_json = tmp_path / "corpus", tmp_path / "golden" / "corpus.json"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "local.pdf").write_bytes(data)
    monkeypatch.setenv(fc.CORPUS_DIRS_ENV, str(elsewhere))
    sources = [
        fc.Source("good.pdf", "downloaded", url=server.base + "/good.pdf"),
        fc.Source("gone.pdf", "always fails", url=server.base + "/gone.pdf"),
        fc.Source("local.pdf", "not downloaded", local=True),
    ]
    logs: list[str] = []
    failures = fc.run(
        sources, corpus_dir=corpus_dir, corpus_json=corpus_json, log=logs.append, opener=opener
    )
    assert [n for n, _ in failures] == ["gone.pdf"]
    doc = json.loads(corpus_json.read_text(encoding="utf-8"))
    by_name = {d["name"]: d for d in doc["documents"]}
    assert set(by_name) == {"good.pdf", "local.pdf"}
    good = by_name["good.pdf"]
    assert good["source"] == "download" and good["url"].endswith("/good.pdf")
    assert good["pages"] == 2 and good["bookmarks"] == 0
    assert good["page_size"] == [595.0, 842.0] and good["mediabox_inherited"] is False
    assert by_name["local.pdf"]["source"] == "local"
    assert "path" not in by_name["local.pdf"] and "url" not in by_name["local.pdf"]
    assert str(tmp_path) not in corpus_json.read_text(encoding="utf-8")  # no local paths
    assert not (corpus_dir / "local.pdf").exists()  # local sources are never copied

    # Second run: the good file is verified in place, not downloaded again; a
    # source that now fails keeps its previous entry.
    server.hits.clear()
    sources[0] = fc.Source("good.pdf", "downloaded", url=server.base + "/now-404.pdf")
    failures = fc.run(
        sources, corpus_dir=corpus_dir, corpus_json=corpus_json, log=logs.append, opener=opener
    )
    assert [n for n, _ in failures] == ["gone.pdf"]
    assert "/now-404.pdf" not in server.hits
    second = {
        d["name"]: d for d in json.loads(corpus_json.read_text(encoding="utf-8"))["documents"]
    }
    assert second["good.pdf"]["sha256"] == good["sha256"]
    (corpus_dir / "good.pdf").unlink()
    failures = fc.run(
        sources, corpus_dir=corpus_dir, corpus_json=corpus_json, log=logs.append, opener=opener
    )
    assert {n for n, _ in failures} == {"good.pdf", "gone.pdf"}
    assert "/now-404.pdf" in server.hits
    kept = {d["name"]: d for d in json.loads(corpus_json.read_text(encoding="utf-8"))["documents"]}
    assert kept["good.pdf"] == second["good.pdf"]
    assert [
        d["name"] for d in json.loads(corpus_json.read_text(encoding="utf-8"))["documents"]
    ] == ["good.pdf", "local.pdf"]


def test_offline_run_verifies_pins(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "a.pdf").write_bytes(PDF_BYTES)
    ok = fc.Source(
        "a.pdf",
        "x",
        url="https://example.invalid/a.pdf",
        sha256=fc.sha256_file(corpus_dir / "a.pdf"),
    )
    bad = fc.Source("a.pdf", "x", url="https://example.invalid/a.pdf", sha256="1" * 64)
    assert (
        fc.fetch_one(ok, corpus_dir=corpus_dir, offline=True, log=lambda _m: None)[1] == ok.sha256
    )
    with pytest.raises(fc.FetchError, match="mismatch"):
        fc.fetch_one(bad, corpus_dir=corpus_dir, offline=True, log=lambda _m: None)


def test_every_source_is_pinned_and_well_formed():
    names = [s.name for s in fc.SOURCES]
    assert len(names) == len(set(names))
    for s in fc.SOURCES:
        assert s.name.endswith(".pdf") and "/" not in s.name and "\\" not in s.name
        assert s.sha256 and len(s.sha256) == 64
        assert (s.url is None) == s.local  # downloaded, or local and found by name
        if s.url:
            fc.check_url(s.url)
            assert s.url.startswith("https://")
        if s.member:
            assert s.archive_sha256 and len(s.archive_sha256) == 64


# --------------------------------------------------------------------------- #
# make_golden: helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (f32(841.89), 841.89),
        (f32(595.276), 595.276),
        (f32(595.28), 595.28),
        (f32(842.04), 842.04),
        (612.0, 612.0),
        (0.0, 0.0),
        (f32(-12.5), -12.5),
        (f32(0.1), 0.1),
    ],
)
def test_f32_shortest_recovers_written_decimals(value, expected):
    assert mg.f32_shortest(value) == expected


def test_f32_shortest_round_trips_random_float32():
    rng = random.Random(1234)
    for _ in range(3000):
        v = f32(rng.uniform(-5000, 5000) * 10 ** rng.randint(-6, 6))
        s = mg.f32_shortest(v)
        assert f32(s) == v
        assert len(repr(s).replace("-", "")) <= len(repr(v).replace("-", ""))


def test_f32_shortest_edge_values():
    flt_max = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
    assert f32(mg.f32_shortest(flt_max)) == flt_max
    assert math.isinf(mg.f32_shortest(math.inf))
    assert math.isnan(mg.f32_shortest(math.nan))


def test_pdfjs_view_semantics():
    a4 = (0.0, 0.0, 595.28, 841.89)
    assert mg.pdfjs_view(a4, None) == a4  # no CropBox: the MediaBox
    assert mg.pdfjs_view(None, None) == mg.LETTER  # no MediaBox: US Letter
    assert mg.pdfjs_view((595.28, 841.89, 0, 0), None) == a4  # normalized corners
    assert mg.pdfjs_view(a4, (10, 20, 500, 900)) == (10, 20, 500, 841.89)  # clamped
    assert mg.pdfjs_view(a4, (700, 900, 800, 1000)) == a4  # empty intersection
    assert mg.pdfjs_view(a4, (5, 5, 5, 100)) == a4  # degenerate CropBox ignored


class _FakePage:
    def __init__(self, bbox: Any) -> None:
        self._bbox = bbox

    def get_bbox(self) -> Any:
        if isinstance(self._bbox, Exception):
            raise self._bbox
        return self._bbox


def test_patched_view_rect_passes_snapped_bbox_as_both_boxes():
    calls: list[tuple] = []

    def orig(page: Any, med: Any = None, crop: Any = None) -> Any:
        calls.append((med, crop))
        return "result"

    patched = mg.make_view_rect_from_bbox(orig)
    page = _FakePage((0.0, 0.0, f32(595.276), f32(841.89)))
    assert patched(page, "ignored", "ignored") == "result"
    assert calls == [((0.0, 0.0, 595.276, 841.89), (0.0, 0.0, 595.276, 841.89))]
    calls.clear()
    patched(_FakePage(RuntimeError("pdfium")))
    assert calls == [(None, None)]  # the reference's own fallback chain takes over
    calls.clear()
    mg.make_view_rect_stock_emulation(orig)(_FakePage((0.0, 0.0, 612.0, 792.0)))
    assert calls == [((0.0, 0.0, 612.0, 792.0), None)]


def test_text_sha256():
    assert mg.text_sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert mg.text_sha256("é") == __import__("hashlib").sha256("é".encode()).hexdigest()
    assert len(mg.text_sha256("lone \ud800 surrogate")) == 64  # never raises


def _tree() -> list[dict]:
    return [
        {
            "title": "A",
            "node_id": "0000",
            "start_index": 1,
            "end_index": 4,
            "nodes": [
                {"title": "A.1", "node_id": "0001", "start_index": 1, "end_index": 2},
                {"title": "A.2", "node_id": "0002", "start_index": 3, "end_index": 4},
            ],
        },
        {"title": "B", "node_id": "0003", "start_index": 5, "end_index": 6},
    ]


def test_flatten_preorder_and_depth_cap():
    assert mg.flatten(_tree()) == [
        (0, "A", 1, 4),
        (1, "A.1", 1, 2),
        (1, "A.2", 3, 4),
        (0, "B", 5, 6),
    ]
    deep: dict = {"title": "0", "start_index": 1, "end_index": 1}
    node = deep
    for i in range(1, 200):
        child = {"title": str(i), "start_index": 1, "end_index": 1}
        node["nodes"] = [child]
        node = child
    assert len(mg.flatten([deep], max_depth=64)) == 65


def test_compare_structures_classifies_differences():
    base = _tree()
    assert mg.compare_structures(base, _tree()) == {
        "same": 4,
        "pages": 0,
        "title": 0,
        "only_a": 0,
        "only_b": 0,
    }
    other = _tree()
    other[1]["end_index"] = 7  # page change
    other[0]["nodes"][1]["title"] = "A.two"  # title change
    other.append({"title": "C", "start_index": 7, "end_index": 7})  # extra node
    d = mg.compare_structures(base, other)
    assert d == {"same": 2, "pages": 1, "title": 1, "only_a": 0, "only_b": 1}


def _raw(config: str, texts: list[str], structure: list[dict] | None = None) -> dict:
    return {
        "config": config,
        "use_embedded_toc": True,
        "structure": structure or _tree(),
        "toc_source": "detected",
        "doc_title": "T",
        "has_abstract_or_references_section": False,
        "page_texts": texts,
        "view_boxes": [[0.0, 0.0, 612.0, 792.0]] * len(texts),
        "counters": {"pages_with_pypdf2": 0, "pages_without_pypdf2": len(texts)},
        "env": {"reference": "pageindex 0.8.13", "pypdfium2": "5.15.2", "pdfium": "x"},
    }


def test_golden_record_has_hashes_not_text():
    doc = {"name": "x.pdf", "sha256": "f" * 64}
    rec = mg.golden_record(doc, _raw("patched", ["secret page one", "", "three"]))
    assert "page_texts" not in rec
    assert "secret page one" not in json.dumps(rec)
    assert rec["page_count"] == 3
    assert rec["page_text_len"] == [15, 0, 5]
    assert rec["page_text_sha256"][1] == mg.text_sha256("")
    assert list(rec)[:3] == ["name", "pdf_sha256", "config"]


def test_summarize_pair_counts():
    doc = {"name": "x.pdf", "sha256": "f" * 64}
    a = mg.golden_record(doc, _raw("patched", ["p1", "p2-\x02", "p3"]))
    b = mg.golden_record(doc, _raw("stock", ["p1", "p2--", "p3"]))
    s = mg.summarize_pair(a, b)
    assert s["identical_structure"] and s["page_texts_differ"] == 1 and s["view_boxes_differ"] == 0
    assert s["a"] == {"nodes": 4, "depth": 2, "toc_source": "detected"}


def test_dump_json_is_deterministic(tmp_path):
    obj = {"b": [1, 2.5, None], "a": "é\x02", "c": {"z": True}}
    mg.dump_json(tmp_path / "one.json", obj)
    mg.dump_json(
        tmp_path / "two.json", json.loads((tmp_path / "one.json").read_text(encoding="utf-8"))
    )
    raw = (tmp_path / "one.json").read_bytes()
    assert raw == (tmp_path / "two.json").read_bytes()
    assert raw.endswith(b"}\n") and b"\r\n" not in raw and "é".encode() in raw


def test_compare_trees(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "stock").mkdir(parents=True)
        (d / "x.toc.json").write_text("{}\n")
        (d / "stock" / "x.toc.json").write_text("{}\n")
        (d / "corpus.json").write_text(d.name)  # never compared
    assert mg.compare_trees(a, b) == []
    (b / "stock" / "x.toc.json").write_text('{"changed": 1}\n')
    (b / "y.toc.json").write_text("{}\n")
    assert mg.compare_trees(a, b) == ["y.toc.json", "stock/x.toc.json"]
    assert mg.compare_trees(a, b, names=["x.pdf"]) == ["stock/x.toc.json"]


def test_load_corpus_skips_missing_and_mismatched(tmp_path, monkeypatch):
    monkeypatch.setattr(mg, "CORPUS_DIR", tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "loc.pdf").write_bytes(PDF_BYTES)  # a local doc, found via GLOSA_CORPUS_DIRS
    monkeypatch.setenv(mg.CORPUS_DIRS_ENV, str(elsewhere))
    (tmp_path / "ok.pdf").write_bytes(PDF_BYTES)
    (tmp_path / "bad.pdf").write_bytes(PDF_BYTES)
    sha = fc.sha256_file(tmp_path / "ok.pdf")
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "documents": [
                    {"name": "ok.pdf", "source": "download", "sha256": sha},
                    {"name": "bad.pdf", "source": "download", "sha256": "0" * 64},
                    {"name": "gone.pdf", "source": "download", "sha256": sha},
                    {"name": "loc.pdf", "source": "local", "sha256": sha},
                    {"name": "nowhere.pdf", "source": "local", "sha256": sha},
                ]
            }
        )
    )
    logs: list[str] = []
    picked = mg.load_corpus(corpus, None, logs.append)
    assert [d["name"] for d, _ in picked] == ["ok.pdf", "loc.pdf"]
    assert picked[1][1] == elsewhere / "loc.pdf"
    assert len(logs) == 3  # bad.pdf, gone.pdf, nowhere.pdf
    assert [d["name"] for d, _ in mg.load_corpus(corpus, {"loc.pdf"}, logs.append)] == ["loc.pdf"]


def test_missing_local_source_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.delenv(fc.CORPUS_DIRS_ENV, raising=False)
    src = fc.Source("x.pdf", "not downloaded", local=True)
    with pytest.raises(fc.FetchError, match=fc.CORPUS_DIRS_ENV):
        fc.fetch_one(src, corpus_dir=tmp_path, log=lambda _: None)
    (tmp_path / "x.pdf").write_bytes(PDF_BYTES)  # .cache/corpus/ itself is searched too
    assert fc.fetch_one(src, corpus_dir=tmp_path, log=lambda _: None)[0] == tmp_path / "x.pdf"


def test_default_ref_python_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(mg.REF_PYTHON_ENV, str(tmp_path / "python.exe"))
    assert mg.default_ref_python() == tmp_path / "python.exe"
    monkeypatch.delenv(mg.REF_PYTHON_ENV)
    has_pageindex = importlib.util.find_spec("pageindex") is not None
    assert mg.default_ref_python() == (Path(sys.executable) if has_pageindex else None)


def test_dotenv_ancestor_is_an_existence_check(tmp_path):
    inner = tmp_path / "a" / "b"
    inner.mkdir(parents=True)
    assert mg.dotenv_ancestor(inner) is None or tmp_path not in mg.dotenv_ancestor(inner).parents
    (tmp_path / "a" / ".env").write_text("NOT_READ=1")
    assert mg.dotenv_ancestor(inner) == tmp_path / "a" / ".env"


def test_scrubbed_env_drops_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-pass")
    monkeypatch.setenv("SOME_TOKEN", "t")
    env = mg.scrubbed_env()
    assert "OPENAI_API_KEY" not in env and "SOME_TOKEN" not in env
    assert all(
        k.upper() in mg.ENV_ALLOW
        for k in env
        if k not in ("PYTHONIOENCODING", "LITELLM_LOCAL_MODEL_COST_MAP")
    )


def test_worker_refuses_to_run_inside_the_project(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT / "tests")
    with pytest.raises(SystemExit, match="inside"):
        mg.main(
            [
                "--worker",
                "--mode",
                "patched",
                "--pdf",
                "x.pdf",
                "--result",
                str(tmp_path / "r.json"),
            ]
        )


def test_orchestrator_refuses_cwd_inside_the_project():
    with pytest.raises(SystemExit, match="inside"):
        mg.main(["--ref-python", sys.executable, "--cwd", str(ROOT / "scripts")])


def test_reference_stub_needs_pageindex(monkeypatch):
    if importlib.util.find_spec("pageindex") is not None:
        pytest.skip("pageindex is installed in this interpreter")
    with pytest.raises(SystemExit, match="not installed"):
        mg._install_reference_stub()
    assert "pageindex" not in sys.modules


# --------------------------------------------------------------------------- #
# PDFium behaviour the patched view box relies on (glosa's own pypdfium2)
# --------------------------------------------------------------------------- #


def _minimal_pdf(pages_dict_extra: bytes, page_dict_extra: bytes) -> bytes:
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1" + pages_dict_extra + b" >>",
        b"<< /Type /Page /Parent 2 0 R" + page_dict_extra + b" /Resources << >> /Contents 4 0 R >>",
        b"<< /Length 0 >>\nstream\n\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


@pytest.mark.parametrize(
    ("pages_extra", "page_extra", "expected", "own_media"),
    [
        # MediaBox only on the /Pages node (XeLaTeX/dvipdfmx style): the
        # non-inheriting getter sees nothing, get_bbox inherits it.
        (b" /MediaBox [0 0 595.28 841.89]", b"", (0.0, 0.0, 595.28, 841.89), False),
        # Inherited MediaBox and CropBox: the CropBox clamped to the MediaBox.
        (
            b" /MediaBox [0 0 595.28 841.89] /CropBox [10 20 500 900]",
            b"",
            (10.0, 20.0, 500.0, 841.89),
            False,
        ),
        # Page-level MediaBox with odd decimals and reversed corners.
        (b"", b" /MediaBox [595.32 842.04 0 0]", (0.0, 0.0, 595.32, 842.04), True),
        # No MediaBox anywhere: PDFium's US-Letter default.
        (b"", b"", (0.0, 0.0, 612.0, 792.0), False),
    ],
)
def test_pdfium_bbox_inherits_page_boxes(tmp_path, pages_extra, page_extra, expected, own_media):
    pdfium = pytest.importorskip("pypdfium2")
    path = tmp_path / "boxes.pdf"
    path.write_bytes(_minimal_pdf(pages_extra, page_extra))
    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[0]
        try:
            assert (page.get_mediabox(fallback_ok=False) is not None) is own_media
            assert tuple(mg.f32_shortest(v) for v in page.get_bbox()) == expected
        finally:
            page.close()
    finally:
        pdf.close()


# --------------------------------------------------------------------------- record_deviations


def test_record_deviations_writes_removes_and_refuses(tmp_path):
    leaf = {"title": "A", "node_id": "0000", "start_index": 1, "end_index": 1}
    golden = {
        "toc_source": "bookmarks",
        "doc_title": "T",
        "has_abstract_or_references_section": False,
        "page_text_sha256": [rd._sha("page one")],
        "structure": [leaf],
    }
    mg.dump_json(tmp_path / "x.toc.json", golden)
    doc = {"name": "x.pdf", "sha256": "0" * 64}

    def extract(structure, **override):
        result = {
            "toc_source": "bookmarks",
            "doc_title": "T",
            "has_abstract_or_references_section": False,
            "page_texts": ["page one"],
            "structure": structure,
        }
        return lambda path: {**result, **override}

    other = [dict(leaf, title="B")]
    target = tmp_path / "deviations" / "x.toc.json"
    assert rd.record_one(doc, Path("x.pdf"), tmp_path, extract(other)) == "deviation recorded"
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert list(saved) == ["name", "pdf_sha256", "use_embedded_toc", "reason", "structure"]
    assert saved["structure"] == other and saved["reason"] == rd.REASON
    # a document that matches the reference again loses its deviation
    assert rd.record_one(doc, Path("x.pdf"), tmp_path, extract([leaf])) == (
        "matches the reference: deviation removed"
    )
    assert not target.exists()
    # anything but the structure differing is a parity break, never recorded
    for override in ({"doc_title": "U"}, {"page_texts": ["page 1"]}, {"toc_source": "hybrid"}):
        with pytest.raises(SystemExit, match="not a deliberate deviation"):
            rd.record_one(doc, Path("x.pdf"), tmp_path, extract(other, **override))
        assert not target.exists()
    # a document without bookmarks is never touched
    mg.dump_json(tmp_path / "x.toc.json", dict(golden, toc_source="detected"))
    assert rd.record_one(doc, Path("x.pdf"), tmp_path, extract(other)) == "no bookmarks: nothing to record"
