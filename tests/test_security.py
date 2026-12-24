"""Security properties of the public client.

* Importing glosa, constructing a client and reading the library do no
  network I/O, never change os.environ and never open a ``.env`` file.
* Secrets (API key, header values, URL query) never reach repr, errors or logs;
  neither do request bodies or document text.
* Only http(s) base URLs; redirects are not followed; reserved request keys
  cannot be overridden through ``extra_body``.
* Metadata, PDFs and document ids from callers are validated and bounded, and
  a bad input fails before any model call.
* Document management tools are off unless asked for.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from conftest import find_corpus_pdf
from glosa import GlosaClient
from glosa.errors import (
    ConfigError,
    DocumentRejected,
    GlosaError,
    InvalidInputError,
    LLMError,
    NotFoundError,
)
from mock_llm import MockLLM, chat_response, plausible_reply

SECRET_KEY = "sk-live-TOPSECRET-0123456789"
SECRET_HEADER = "hdr-TOPSECRET-value"
SECRET_QUERY = "q-TOPSECRET-token"
SECRETS = (SECRET_KEY, SECRET_HEADER, SECRET_QUERY, "TOPSECRET")
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def srv() -> Any:
    server = MockLLM().start()
    try:
        yield server
    finally:
        server.stop()


def _client(srv: MockLLM, root: Path, **index: Any) -> GlosaClient:
    backend = {
        "base_url": f"{srv.base_url}?api-version={SECRET_QUERY}",
        "api_key": SECRET_KEY,
        "headers": {"x-api-token": SECRET_HEADER},
    }
    return GlosaClient(
        index={"model": "m", "backend": backend, "storage_path": str(root), **index},
    )


def _bitcoin() -> Path:
    path = find_corpus_pdf("bitcoin.pdf")
    if path is None:
        pytest.skip("bitcoin.pdf is not available locally")
    return path


# --------------------------------------------------------------------------- quiet import


_QUIET = r"""
import os, socket, sys, json

opened = []
def audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        name = os.path.basename(os.fsdecode(args[0]))
        if name == ".env" or name.startswith(".env."):
            opened.append(name)
    if event == "socket.connect" or event == "socket.getaddrinfo":
        raise RuntimeError("network access attempted: " + event)
sys.addaudithook(audit)

before = dict(os.environ)
import glosa
client = glosa.GlosaClient(index={"model": "m", "storage_path": "lib",
                                  "backend": {"base_url": "http://192.0.2.1:9/v1", "api_key": "k"}})
listing = client.list_documents()
missing = None
try:
    client.get_document("gl-" + "0" * 32)
except glosa.NotFoundError:
    missing = "not found"
repr(client)
client.close()
print(json.dumps({
    "env_same": dict(os.environ) == before,
    "opened": opened,
    "listing": listing,
    "missing": missing,
    "db_created": os.path.exists(os.path.join("lib", "glosa.db")),
}))
"""


def test_import_and_reads_are_quiet(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=should-never-be-read\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("X=1\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.run(
        [sys.executable, "-c", _QUIET],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["env_same"] is True
    assert out["opened"] == []
    assert out["listing"] == {"documents": [], "total": 0, "limit": 50, "offset": 0}
    assert out["missing"] == "not found"
    assert out["db_created"] is False


# --------------------------------------------------------------------------- secrets


def test_secrets_never_in_repr(tmp_path: Path) -> None:
    c = GlosaClient(
        index={
            "model": "m",
            "storage_path": str(tmp_path),
            "backend": {
                "base_url": f"https://example.invalid/v1?key={SECRET_QUERY}",
                "api_key": SECRET_KEY,
                "headers": {"x-api-token": SECRET_HEADER},
            },
        },
        chat={"backend": {"api_key": SECRET_KEY + "-chat"}},
    )
    texts = [repr(c), str(c), repr(c.index_config), repr(c.chat_config), repr(c.index_config.backend)]
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


def test_secrets_and_bodies_never_in_errors_or_logs(
    srv: MockLLM, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pdf = _bitcoin()
    echo = f"Incorrect API key provided: {SECRET_KEY}; header {SECRET_HEADER}; url {SECRET_QUERY}"
    srv.default = {"status": 401, "json": {"error": {"message": echo}}}
    c = _client(srv, tmp_path)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(LLMError) as info:
        c.submit_document(pdf)
    err = info.value
    assert str(err).startswith("Failed to submit document:")
    assert err.status_code == 401 and err.fatal
    assert isinstance(err.usage, dict)
    # The request really carried the secrets...
    sent = srv.requests[0]
    assert sent["headers"]["authorization"] == f"Bearer {SECRET_KEY}"
    assert sent["headers"]["x-api-token"] == SECRET_HEADER
    assert SECRET_QUERY in sent["path"]
    body = sent["json"]["messages"][-1]["content"]
    samples = [body[i : i + 40] for i in range(0, len(body) - 40, 300)]
    assert len(samples) > 3
    # ...but no error text, cause chain or log record repeats them.
    chain: list[BaseException] = []
    exc: BaseException | None = err
    while exc is not None and len(chain) < 10:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    texts = [str(e) for e in chain] + [repr(e) for e in chain]
    records = [r.getMessage() for r in caplog.records]
    texts += [m for r, m in zip(caplog.records, records) if r.name.startswith("glosa")]
    # httpx's own INFO line ("HTTP Request: POST <url>") shows the URL, query
    # included, so only the key and header values are checked there.
    for message in records:
        assert SECRET_KEY not in message and SECRET_HEADER not in message
    for text in texts:
        for secret in SECRETS:
            assert secret not in text, text
        for sample in samples:
            assert sample not in text, text
    assert c.list_documents()["total"] == 0  # nothing stored


def test_chat_errors_hide_secrets(srv: MockLLM, tmp_path: Path) -> None:
    srv.default = {"status": 403, "json": {"error": {"message": f"key {SECRET_KEY} is blocked"}}}
    c = _client(srv, tmp_path)
    with pytest.raises(LLMError) as info:
        c.chat("A question with private words: hunter2")
    text = str(info.value) + repr(info.value)
    assert "hunter2" not in text
    for secret in SECRETS:
        assert secret not in text


# --------------------------------------------------------------------------- transport


@pytest.mark.parametrize(
    "url",
    ["ftp://example.com/v1", "file:///etc/passwd", "javascript:alert(1)", "localhost:8000/v1",
     "http://user:pw@example.com/v1", "https:///v1"],
)
def test_bad_base_urls_are_rejected(url: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        GlosaClient(index={"model": "m", "backend": {"base_url": url}, "storage_path": str(tmp_path)})
    with pytest.raises(ConfigError):
        GlosaClient(chat={"backend": {"base_url": url}}, index={"storage_path": str(tmp_path)})


def test_redirects_are_not_followed(srv: MockLLM, tmp_path: Path) -> None:
    srv.enqueue({"status": 307, "headers": {"location": "http://192.0.2.1:9/steal"}, "json": {}})
    c = GlosaClient(index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path)})
    with pytest.raises(LLMError, match="redirect"):
        c.chat("x")
    assert len(srv.requests) == 1


@pytest.mark.parametrize("key", ["messages", "model", "stream", "tools", "tool_choice"])
def test_reserved_extra_body_keys_are_rejected(srv: MockLLM, tmp_path: Path, key: str) -> None:
    c = GlosaClient(index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path)})
    with pytest.raises((ConfigError, InvalidInputError)):
        c.chat("x", extra_body={key: "override"})
    with pytest.raises(ConfigError):
        GlosaClient(index={"model": "m", "backend": {**srv.backend(), "extra_body": {key: 1}}})
    assert srv.requests == []


# --------------------------------------------------------------------------- metadata


def _deep(levels: int) -> dict:
    value: dict = {}
    for _ in range(levels - 1):
        value = {"k": value}
    return value


@pytest.mark.parametrize(
    "metadata",
    [
        {"blob": "x" * 70_000},
        {"items": list(range(30_000))},
        _deep(17),
        {"k": [[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]},
        {"bad": float("nan")},
        {"bad": float("inf")},
        {1: "int key"},
        {("t",): "tuple key"},
        {"set": {1, 2}},
        {"bytes": b"x"},
        {"obj": object()},
        ["not", "a", "dict"],
        "string",
    ],
    ids=["size", "count", "depth", "list-depth", "nan", "inf", "int-key", "tuple-key", "set", "bytes",
         "object", "list", "str"],
)
def test_bad_metadata_is_refused_before_any_call(srv: MockLLM, tmp_path: Path, metadata: Any) -> None:
    pdf = _bitcoin()
    c = _client(srv, tmp_path)
    with pytest.raises(InvalidInputError):
        c.submit_document(pdf, metadata=metadata)
    assert srv.requests == []


def test_cyclic_metadata_is_refused(srv: MockLLM, tmp_path: Path) -> None:
    pdf = _bitcoin()
    cyclic: dict = {"a": []}
    cyclic["a"].append(cyclic)
    with pytest.raises(InvalidInputError):
        _client(srv, tmp_path).submit_document(pdf, metadata=cyclic)
    assert srv.requests == []


def test_metadata_limits_are_configurable(srv: MockLLM, tmp_path: Path) -> None:
    from glosa.config import Limits
    from glosa.indexer import validate_metadata

    small = Limits.from_value({"max_metadata_bytes": 64, "max_metadata_depth": 2})
    assert validate_metadata({"a": {"b": 1}}, small) == {"a": {"b": 1}}
    with pytest.raises(InvalidInputError):
        validate_metadata({"a": {"b": {"c": 1}}}, small)
    with pytest.raises(InvalidInputError):
        validate_metadata({"a": "é" * 40}, small)  # 80 UTF-8 bytes
    copy = validate_metadata({"t": (1, 2), "ok": True, "n": None}, small)
    assert copy == {"t": [1, 2], "ok": True, "n": None}


# --------------------------------------------------------------------------- PDFs


def _pdf_bytes(objects: list[bytes], trailer: bytes) -> bytes:
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n" + trailer + b"\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def _encrypted_pdf() -> bytes:
    """A one-page PDF with the Standard security handler and a user password."""
    o = bytes(range(32)).hex().encode()
    u = bytes(range(32, 64)).hex().encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        b"<< /Filter /Standard /V 1 /R 2 /O <" + o + b"> /U <" + u + b"> /P -4 >>",
    ]
    trailer = b"<< /Size 5 /Root 1 0 R /Encrypt 4 0 R /ID [<00112233445566778899aabbccddeeff> <00112233445566778899aabbccddeeff>] >>"
    return _pdf_bytes(objects, trailer)


def _blank_pdf(path: Path, pages: int) -> Path:
    import pypdfium2

    pdf = pypdfium2.PdfDocument.new()
    try:
        for _ in range(pages):
            pdf.new_page(612, 792).close()
        pdf.save(str(path))
    finally:
        pdf.close()
    return path


def test_wrong_magic_is_rejected(srv: MockLLM, tmp_path: Path) -> None:
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"<html><body>not a pdf</body></html>")
    with pytest.raises(DocumentRejected, match="not a PDF"):
        _client(srv, tmp_path / "lib").submit_document(fake)
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(DocumentRejected, match="empty"):
        _client(srv, tmp_path / "lib").submit_document(empty)
    assert srv.requests == []


def test_garbage_after_magic_is_rejected(srv: MockLLM, tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 40)
    with pytest.raises(DocumentRejected):
        _client(srv, tmp_path / "lib").submit_document(broken)
    assert srv.requests == []


def _zero_page_pdf() -> bytes:
    body = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
    )
    xref = len(body)
    return body + (
        b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n"
        b"trailer<</Size 3/Root 1 0 R>>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"
    )


def test_pdf_without_pages_is_rejected_clearly(srv: MockLLM, tmp_path: Path) -> None:
    zero = tmp_path / "zero.pdf"
    zero.write_bytes(_zero_page_pdf())
    for mode in ("flash", "standard"):
        with pytest.raises(DocumentRejected, match="has no pages") as ei:
            _client(srv, tmp_path / "lib").submit_document(zero, mode=mode)
        assert "Success" not in str(ei.value)
    assert srv.requests == []


def test_pdf_without_pages_after_failed_opens(srv: MockLLM, tmp_path: Path) -> None:
    """PDFium sets no error for a PDF without pages: an earlier failure's code must not leak.

    On Linux and macOS ``FPDF_GetLastError()`` keeps the last failure's code,
    so reading it here once reported a damaged PDF or a password.
    """
    from glosa.flash import extract_toc

    zero = tmp_path / "zero.pdf"
    zero.write_bytes(_zero_page_pdf())
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 40)
    locked = tmp_path / "locked.pdf"
    locked.write_bytes(_encrypted_pdf())
    client = _client(srv, tmp_path / "lib")
    for before, reason in ((broken, "could not be opened"), (locked, "password")):
        with pytest.raises(DocumentRejected, match=reason):
            client.submit_document(before)
        for mode in ("flash", "standard"):
            with pytest.raises(DocumentRejected, match="has no pages"):
                client.submit_document(zero, mode=mode)
        with pytest.raises(DocumentRejected, match=reason):
            extract_toc(before)  # the flash API opens a path itself
        with pytest.raises(DocumentRejected, match="has no pages"):
            extract_toc(zero)
    assert srv.requests == []


def test_encrypted_pdf_is_rejected(srv: MockLLM, tmp_path: Path) -> None:
    locked = tmp_path / "locked.pdf"
    locked.write_bytes(_encrypted_pdf())
    for mode in ("flash", "standard"):
        with pytest.raises(DocumentRejected, match="password"):
            _client(srv, tmp_path / "lib").submit_document(locked, mode=mode)
    assert srv.requests == []


def test_size_and_page_limits(srv: MockLLM, tmp_path: Path) -> None:
    pdf = _bitcoin()
    small = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path / "a")},
        limits={"max_file_bytes": 1024},
    )
    with pytest.raises(DocumentRejected, match="limit"):
        small.submit_document(pdf)
    few = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path / "b")},
        limits={"max_pages": 5},
    )
    with pytest.raises(DocumentRejected, match="pages"):
        few.submit_document(pdf)
    with pytest.raises(DocumentRejected, match="pages"):
        few.submit_document(_blank_pdf(tmp_path / "many.pdf", 6), mode="standard")
    assert srv.requests == []


def test_pdf_without_text_is_refused_before_any_call(srv: MockLLM, tmp_path: Path) -> None:
    blank = _blank_pdf(tmp_path / "scan.pdf", 3)
    for mode in ("flash", "standard"):
        with pytest.raises(DocumentRejected, match="text"):
            _client(srv, tmp_path / "lib").submit_document(blank, mode=mode)
    assert srv.requests == []


def test_bad_paths(srv: MockLLM, tmp_path: Path) -> None:
    c = _client(srv, tmp_path / "lib")
    with pytest.raises(NotFoundError):
        c.submit_document(tmp_path / "missing.pdf")
    (tmp_path / "folder.pdf").mkdir()
    with pytest.raises(InvalidInputError):
        c.submit_document(tmp_path / "folder.pdf")
    text = tmp_path / "notes.txt"
    text.write_bytes(b"%PDF-1.4 but the wrong extension")
    with pytest.raises(InvalidInputError, match=r"\.pdf"):
        c.submit_document(text)
    for bad in (None, 42, b"bytes.pdf", "", "a\x00b.pdf"):
        with pytest.raises(InvalidInputError):
            c.submit_document(bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        c.submit_document(_bitcoin(), mode="turbo")
    assert srv.requests == []


def test_non_ascii_path(srv: MockLLM, tmp_path: Path) -> None:
    source = _bitcoin()
    target = tmp_path / "ДОК 文档 é.pdf"
    target.write_bytes(source.read_bytes())
    srv.default = plausible_reply
    c = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path / "lib"), "optimize": "off"}
    )
    result = c.submit_document(target)
    assert result["name"] == "ДОК 文档 é.pdf"
    assert c.get_page_content(result["doc_id"], 1)[0]["text"].startswith("Bitcoin")


# --------------------------------------------------------------------------- ids and tools


BAD_IDS = [
    "../../etc/passwd",
    "gl-" + "g" * 32,
    "gl-" + "0" * 31,
    "gl-" + "0" * 32 + "\n",
    "GL-" + "0" * 32,
    "gl-" + "0" * 32 + "' OR 1=1 --",
    "x" * 100_000,
    "",
    None,
    123,
    ["gl-" + "0" * 32],
]


@pytest.mark.parametrize("bad", BAD_IDS, ids=range(len(BAD_IDS)))
def test_malicious_doc_ids_are_rejected(srv: MockLLM, tmp_path: Path, bad: Any) -> None:
    c = GlosaClient(index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path)})
    for call in (
        lambda: c.get_document(bad),
        lambda: c.delete_document(bad),
        lambda: c.get_tree(bad),
        lambda: c.get_outline(bad),
        lambda: c.get_page_content(bad, "1"),
    ):
        with pytest.raises(InvalidInputError) as info:
            call()
        if isinstance(bad, str) and len(bad) > 200:
            assert len(str(info.value)) < 500  # long input is not echoed
    if not isinstance(bad, list):
        with pytest.raises(InvalidInputError):
            c.chat("x", doc_id=bad if bad is not None else [None])
    assert srv.requests == []


def test_management_tools_are_off_by_default(srv: MockLLM, tmp_path: Path) -> None:
    srv.default = plausible_reply
    c = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path), "optimize": "off"}
    )
    doc_id = c.submit_document(_bitcoin())["doc_id"]
    assert "remove_document" not in [t["function"]["name"] for t in c.as_openai_tools()]
    assert "remove_document" not in [f.__name__ for f in c.agent_tools()]
    srv.reset()
    srv.enqueue(
        chat_response("", tool_calls=[{"name": "remove_document", "arguments": {"doc_names": ["bitcoin.pdf"]}}]),
        chat_response("I cannot delete documents."),
    )
    assert c.chat("Delete bitcoin.pdf") == "I cannot delete documents."
    assert "remove_document" not in [t["function"]["name"] for t in srv.requests[0]["json"]["tools"]]
    envelope = json.loads(srv.requests[1]["json"]["messages"][-1]["content"])
    assert envelope["errorCode"] == "INVALID_INPUT"
    assert c.get_document(doc_id)["name"] == "bitcoin.pdf"
    refused = json.loads(c.call_tool("remove_document", {"doc_names": ["bitcoin.pdf"]}))
    assert refused["errorCode"] == "INVALID_INPUT"
    assert c.get_document(doc_id)["name"] == "bitcoin.pdf"
    # Opt-in works, and stays inside the scope.
    other = json.loads(
        c.call_tool("remove_document", {"doc_names": ["bitcoin.pdf"]}, doc_id="gl-" + "5" * 32, include_management=True)
    )
    assert other["results"] == [{"doc_name": "bitcoin.pdf", "status": "not_found"}]
    assert c.get_document(doc_id)["name"] == "bitcoin.pdf"
    done = json.loads(c.call_tool("remove_document", {"doc_names": ["bitcoin.pdf"]}, include_management=True))
    assert done["results"][0]["status"] != "not_found"
    with pytest.raises(NotFoundError):
        c.get_document(doc_id)


def test_tool_output_is_bounded(srv: MockLLM, tmp_path: Path) -> None:
    srv.default = plausible_reply
    c = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path), "optimize": "off"},
        chat={"tool_char_budget": 2000},
    )
    c.submit_document(_bitcoin())
    out = c.call_tool("get_page_content", {"doc_name": "bitcoin.pdf", "pages": "1-9"})
    assert len(out) < 2000 + 1500
    junk = c.call_tool("get_page_content", "{" * 100_000)
    assert json.loads(junk)["errorCode"] == "INVALID_INPUT"


def test_titles_are_cleaned() -> None:
    from glosa.flash.api import UNTITLED, clean_titles

    structure = [
        {
            "title": "\x1b[31mRed\x1b[0m \u202eevil\u202c  title\n",
            "start_index": 1,
            "end_index": 3,
            "nodes": [
                {"title": "\x1b[31mRed\x1b[0m \u202eevil\u202c  title\n (intro)", "start_index": 1, "end_index": 1},
                {"title": "A" * 5000, "start_index": 2, "end_index": 3},
                {"title": "\x00\x01  ", "start_index": 3, "end_index": 3},
            ],
        }
    ]
    clean_titles(structure, 100)
    top = structure[0]
    assert "\x1b" not in top["title"] and "\u202e" not in top["title"] and "\n" not in top["title"]
    assert top["nodes"][0]["title"] == top["title"] + " (intro)"
    assert len(top["nodes"][1]["title"]) <= 100
    assert top["nodes"][2]["title"] == UNTITLED


def test_glosa_error_family() -> None:
    assert issubclass(DocumentRejected, GlosaError) and issubclass(LLMError, GlosaError)
    assert DocumentRejected("x").status_code == 422
    assert isinstance(NotFoundError("x"), LookupError)


def test_no_pageindex_branding_in_prompts() -> None:
    from glosa import client, tools

    text = "\n".join(
        [client.CHAT_HEADER, tools.AGENT_INSTRUCTIONS, tools.citation_prompt(), tools.citation_prompt("markdown")]
        + [json.dumps(spec) for spec in tools.tool_specs(True)]
    )
    assert "pageindex" not in text.lower()
    assert textwrap.dedent(text)


# --------------------------------------------------------------------------- parse budgets


def _shared_stream_pdf(path: Path, content: bytes, pages: int) -> Path:
    """``pages`` pages that all draw ONE Flate-compressed content stream (a few KB, any number of glyphs)."""
    import zlib

    data = zlib.compress(content, 9)
    first_page = 5
    kids = b" ".join(b"%d 0 R" % (first_page + i) for i in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, pages),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream",
    ]
    objects += [
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
        b" /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>"
    ] * pages
    path.write_bytes(_pdf_bytes(objects, b"<< /Size %d /Root 1 0 R >>" % (len(objects) + 1)))
    return path


def _text_lines(lines: int = 30) -> bytes:
    """An ordinary page: ``lines`` lines of body text (about 60 characters each)."""
    return b"".join(
        b"BT /F1 10 Tf 72 %d Td (Body text line %d of an ordinary page, nothing more.) Tj ET\n"
        % (720 - 14 * i, i)
        for i in range(lines)
    )


def _one_line(glyphs: int) -> bytes:
    """One baseline of ``glyphs`` glyphs, 10,000 per text-show operator."""
    return b"BT /F1 1 Tf 10 400 Td " + (b"(" + b"A" * 10_000 + b") Tj ") * (glyphs // 10_000) + b"ET"


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_total_char_budget_rejects_before_any_call(srv: MockLLM, tmp_path: Path, mode: str) -> None:
    pdf = _shared_stream_pdf(tmp_path / "shared.pdf", _text_lines(), 400)
    client = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path / "lib")},
        limits={"max_total_chars": 50_000},
    )
    with pytest.raises(DocumentRejected, match=r"more than 50000 characters \(max_total_chars\)"):
        client.submit_document(pdf, mode=mode)
    assert srv.requests == []


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_parse_deadline_rejects_before_any_call(srv: MockLLM, tmp_path: Path, mode: str) -> None:
    import time

    # 400 pages x 500,000 glyphs on one line, in under 70 KB: a minute or more
    # of parsing in either mode without the deadline.
    pdf = _shared_stream_pdf(tmp_path / "slow.pdf", _one_line(500_000), 400)
    assert pdf.stat().st_size < 70_000
    client = GlosaClient(
        index={"model": "m", "backend": srv.backend(), "storage_path": str(tmp_path / "lib")},
        limits={"max_parse_seconds": 1},
    )
    start = time.perf_counter()
    with pytest.raises(DocumentRejected, match=r"longer than max_parse_seconds \(1 s\)"):
        client.submit_document(pdf, mode=mode)
    assert time.perf_counter() - start < 10
    assert srv.requests == []


def test_plain_page_texts_charges_a_long_page_before_reading_it(tmp_path: Path, monkeypatch) -> None:
    import pypdfium2

    from glosa.config import Limits
    from glosa.pdf import PDFIUM_LOCK, open_pdf, plain_page_texts

    reads: list[int] = []
    original = pypdfium2.PdfTextPage.get_text_range
    monkeypatch.setattr(
        pypdfium2.PdfTextPage, "get_text_range", lambda self, *a, **k: reads.append(1) or original(self, *a, **k)
    )
    path = _shared_stream_pdf(tmp_path / "long.pdf", _one_line(200_000), 1)
    with PDFIUM_LOCK:
        pdf = open_pdf(path)
        try:
            with pytest.raises(DocumentRejected, match="max_total_chars"):
                plain_page_texts(pdf, Limits(max_total_chars=50_000))
            assert reads == []  # the page's 100,000 characters are charged before any is read
            texts = plain_page_texts(pdf, Limits(max_total_chars=100_000))
        finally:
            pdf.close()
    assert len(texts[0]) == 100_000


def test_plain_page_texts_checks_the_deadline_once_a_page_is_loaded(tmp_path: Path, monkeypatch) -> None:
    import pypdfium2

    from glosa.config import Limits
    from glosa.flash import _limits
    from glosa.pdf import PDFIUM_LOCK, open_pdf, plain_page_texts

    now = [0.0]
    monkeypatch.setattr(_limits, "monotonic", lambda: now[0])
    original_load = pypdfium2.PdfPage.get_textpage
    reads: list[int] = []
    original_read = pypdfium2.PdfTextPage.get_text_range

    def slow_load(self: Any) -> Any:
        now[0] += 3_600.0  # PDFium "takes" an hour to load the page
        return original_load(self)

    monkeypatch.setattr(pypdfium2.PdfPage, "get_textpage", slow_load)
    monkeypatch.setattr(
        pypdfium2.PdfTextPage, "get_text_range", lambda self, *a, **k: reads.append(1) or original_read(self, *a, **k)
    )
    path = _shared_stream_pdf(tmp_path / "page.pdf", _text_lines(), 3)
    with PDFIUM_LOCK:
        pdf = open_pdf(path)
        try:
            with pytest.raises(DocumentRejected, match=r"longer than max_parse_seconds \(900 s\)"):
                plain_page_texts(pdf, Limits(max_parse_seconds=900))
        finally:
            pdf.close()
    assert reads == []


def test_default_budgets_accept_the_corpus_in_standard_mode() -> None:
    from glosa.config import DEFAULT_LIMITS
    from glosa.pdf import PDFIUM_LOCK, open_pdf, plain_page_texts

    manifest = Path(__file__).resolve().parent / "golden" / "corpus.json"
    if not manifest.is_file():  # an sdist: tests/golden/ is not shipped
        pytest.skip("golden data not available")
    names = [doc["name"] for doc in json.loads(manifest.read_text(encoding="utf-8"))["documents"]]
    paths = [p for p in map(find_corpus_pdf, names) if p is not None]
    if not paths:
        pytest.skip("no corpus PDF is available locally")
    for path in paths:
        with PDFIUM_LOCK:
            pdf = open_pdf(path, DEFAULT_LIMITS)
            try:
                texts = plain_page_texts(pdf, DEFAULT_LIMITS)
            finally:
                pdf.close()
        assert sum(map(len, texts)) > 0, path.name


# --------------------------------------------------------------------------- standard-mode re-open


def _numbered_pages_pdf(path: Path, pages: int) -> Path:
    """``pages`` pages, page i showing "Page i marker"."""
    kids = b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, pages),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i in range(pages):
        content = b"BT /F1 12 Tf 72 700 Td (Page %d marker) Tj ET" % (i + 1)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            b" /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (5 + 2 * i)
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    path.write_bytes(_pdf_bytes(objects, b"<< /Size %d /Root 1 0 R >>" % (len(objects) + 1)))
    return path


def _track_reopens(monkeypatch) -> list[Any]:
    import glosa.pdf as pdf_module

    copies: list[Any] = []
    original = pdf_module._reopen

    def tracked(*args: Any) -> Any:
        copies.append(original(*args))
        return copies[-1]

    monkeypatch.setattr(pdf_module, "_reopen", tracked)
    return copies


def test_plain_page_texts_reads_long_documents_from_fresh_copies(tmp_path: Path, monkeypatch) -> None:
    import io

    import pypdfium2

    from glosa.pdf import PDFIUM_LOCK, REOPEN_PAGES, open_pdf, plain_page_texts

    n = 2 * REOPEN_PAGES + 6
    path = _numbered_pages_pdf(tmp_path / "long.pdf", n)
    expected = [f"Page {i} marker" for i in range(1, n + 1)]
    copies = _track_reopens(monkeypatch)
    with PDFIUM_LOCK:
        pdf = open_pdf(path)
        try:
            texts = plain_page_texts(pdf, source=path)
            assert len(pdf) == n and pdf[0] is not None  # the caller's document stays open and usable
        finally:
            pdf.close()
        assert [t.strip() for t in texts] == expected
        assert len(copies) == 3 and all(copy.raw is None for copy in copies)  # one per run, all closed

        copies.clear()
        data = path.read_bytes()
        from_bytes = pypdfium2.PdfDocument(data)
        try:
            assert [t.strip() for t in plain_page_texts(from_bytes, source=data)] == expected
        finally:
            from_bytes.close()
        assert len(copies) == 3

        copies.clear()
        from_stream = pypdfium2.PdfDocument(io.BytesIO(path.read_bytes()))  # no source: read as is
        try:
            assert [t.strip() for t in plain_page_texts(from_stream)] == expected
        finally:
            from_stream.close()
        assert copies == []

        short = open_pdf(_numbered_pages_pdf(tmp_path / "short.pdf", REOPEN_PAGES))
        try:
            assert len(plain_page_texts(short, source=tmp_path / "short.pdf")) == REOPEN_PAGES
        finally:
            short.close()
        assert copies == []


def test_plain_page_texts_rejects_a_file_replaced_while_it_is_read(tmp_path: Path, monkeypatch) -> None:
    import glosa.pdf as pdf_module
    from glosa.pdf import PDFIUM_LOCK, REOPEN_PAGES, open_pdf, plain_page_texts

    n = 2 * REOPEN_PAGES + 6
    path = _numbered_pages_pdf(tmp_path / "doc.pdf", n)
    other = _numbered_pages_pdf(tmp_path / "other.pdf", n - 1)
    opens: list[Any] = []
    original = pdf_module.open_pdf

    def swapping_open(source: Any, limits: Any = None) -> Any:
        # The second re-open finds a different file at the same path.
        opens.append(source)
        return original(other if len(opens) >= 2 else source, limits)

    with PDFIUM_LOCK:
        pdf = open_pdf(path)
        monkeypatch.setattr(pdf_module, "open_pdf", swapping_open)
        copies = _track_reopens(monkeypatch)
        try:
            with pytest.raises(DocumentRejected, match="the PDF changed while it was being read"):
                plain_page_texts(pdf, source=path)
        finally:
            pdf.close()
    assert len(opens) == 2
    assert all(copy.raw is None for copy in copies)
