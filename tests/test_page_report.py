"""Pages stored without text, or cut, are named: by submit_document, get_document and the page tool."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import zlib
from base64 import a85encode
from pathlib import Path

import pytest

from glosa import GlosaClient, GlosaError, __version__, pdf
from glosa.store import APPLICATION_ID, DB_FILENAME, INFO_KEYS, DocStore, new_doc_id
from mock_llm import MockLLM, plausible_reply
from test_flash_security import document, normal_page, stream, text

DOC_KEYS = {"id", "name", "description", "created_at", "page_count", "mode", "toc_source", "metadata"}
PAGE_LISTS = ("empty_pages", "failed_pages", "image_pages", "truncated_pages")
IMAGE = {400: stream(b"\x80" * 4096, b"/Type /XObject /Subtype /Image /Width 64 /Height 64 "
                                     b"/ColorSpace /DeviceGray /BitsPerComponent 8 ")}


def _client(srv: MockLLM, root: Path, **kwargs) -> GlosaClient:
    srv.default = plausible_reply
    return GlosaClient(index={"model": "m", "backend": srv.backend(), "storage_path": str(root)}, **kwargs)


def _pdf(tmp_path: Path, streams: list[bytes], name: str = "a.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(document([b""] * len(streams), raw_streams=streams, xobjects={b"Im0": 400}, extra=IMAGE))
    return path


def _lists(record: dict) -> dict:
    return {key: record[key] for key in PAGE_LISTS}


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_every_kind_of_page_without_text_is_named(mock_llm, tmp_path, caplog, mode) -> None:
    path = _pdf(tmp_path, [
        stream(normal_page("1 Alpha")),
        stream(b"q 612 0 0 792 0 0 cm /Im0 Do Q"),             # 2: a scanned page
        stream(b""),                                           # 3: blank
        stream(b"0 0 m 300 300 l S"),                          # 4: a drawing
        stream(text(72, 700, "   ")),                          # 5: blank, as Word writes it
        stream(b"x\x9c" + b"\x00garbage" * 50, b"/Filter /FlateDecode "),  # 6: damaged; PDFium does not say so
        stream(normal_page("7 Omega") + b"".join(text(72, 300 - i, "more " * 40, 1) for i in range(40))),
    ])
    client = _client(mock_llm, tmp_path / "lib", limits={"max_page_chars": 3000})
    with caplog.at_level(logging.WARNING, logger="glosa"):
        got = client.submit_document(path, mode=mode)
    assert _lists(got) == {"empty_pages": [2, 3, 4, 5, 6], "failed_pages": [], "image_pages": [2, 4],
                           "truncated_pages": [7]}
    assert got["damaged_streams"] == 1 and "the PDF is damaged (1 of its streams)" in caplog.text
    assert got["indexed_by"] == __version__
    assert "of 7 pages, 5 have no text (0 unreadable, 2 with pictures only) and 1 were cut" in caplog.text
    doc = client.get_document(got["doc_id"])
    assert set(doc) == DOC_KEYS | set(INFO_KEYS) and _lists(doc) == _lists(got)
    assert {key: doc[key] for key in INFO_KEYS} == {key: got[key] for key in INFO_KEYS}
    assert set(client.list_documents()["documents"][0]) == DOC_KEYS  # listings stay small
    json.dumps(got), json.dumps(doc)

    entries = json.loads(client.call_tool("get_page_content", {"doc_name": "a.pdf", "pages": "1-3,7"}))["content"]
    assert "note" not in entries[0]
    assert "no text" in entries[1]["note"] and "pictures" in entries[1]["note"]
    assert entries[2]["note"] == "No text was found on this page."
    assert "Its end is missing" in entries[3]["note"]


def test_the_tool_says_a_page_was_cut_even_when_it_cuts_it_again(tmp_path) -> None:
    from glosa.tools import ToolRunner

    store = DocStore(tmp_path / "lib")
    report = {"empty_pages": [], "failed_pages": [], "image_pages": [], "truncated_pages": [1]}
    store.add_document(name="a.pdf", pages=["word " * 20_000], tree=[], description=None, mode="flash",
                       toc_source=None, metadata=None, info=report)
    for budget in (95_000, 2_000):
        reply = ToolRunner(store, char_budget=budget).call("get_page_content", {"doc_name": "a.pdf", "pages": "1"})
        entry, = json.loads(reply)["content"]
        assert entry["truncated"] is True and "Its end is missing" in entry["note"]
        assert len(json.dumps([entry], ensure_ascii=False)) <= budget


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_an_unreadable_page_is_failed_not_blank(mock_llm, tmp_path, mode) -> None:
    data = document([normal_page("1 A"), normal_page("2 B"), normal_page("3 C")])
    path = tmp_path / "a.pdf"
    path.write_bytes(data.replace(b"12 0 obj", b"xx 0 xxx"))  # the second page object
    client = _client(mock_llm, tmp_path / "lib")
    got = client.submit_document(path, mode=mode)
    assert _lists(got) == {"empty_pages": [2], "failed_pages": [2], "image_pages": [], "truncated_pages": []}
    entry, = json.loads(client.call_tool("get_page_content", {"doc_name": "a.pdf", "pages": "2"}))["content"]
    assert entry["text"] == "" and "could not be read" in entry["note"]


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_a_healthy_document_has_empty_lists_and_no_warning(mock_llm, tmp_path, caplog, mode) -> None:
    client = _client(mock_llm, tmp_path / "lib")
    with caplog.at_level(logging.WARNING, logger="glosa"):
        got = client.submit_document(_pdf(tmp_path, [stream(normal_page("1 A")), stream(normal_page("2 B"))]), mode=mode)
    assert _lists(got) == dict.fromkeys(PAGE_LISTS, []) and not caplog.records
    assert got["damaged_streams"] == 0
    assert "note" not in json.loads(client.call_tool("get_document", {"doc_name": "a.pdf"}))


def test_a_page_whose_layout_fails_keeps_its_text(mock_llm, tmp_path, monkeypatch) -> None:
    from glosa.flash import pages

    original = pages._page_view

    def failing(index, spans, meta):
        if index == 1 and spans:
            raise ZeroDivisionError
        return original(index, spans, meta)

    monkeypatch.setattr(pages, "_page_view", failing)
    client = _client(mock_llm, tmp_path / "lib")
    got = client.submit_document(_pdf(tmp_path, [stream(normal_page(t)) for t in ("1 A", "2 B", "3 C")]))
    assert _lists(got) == dict.fromkeys(PAGE_LISTS, [])
    assert "This is body line 29" in client.get_page_content(got["doc_id"], 2)[0]["text"]
    prompts = json.dumps([r["json"] for r in mock_llm.requests])
    assert "2 B" in prompts  # the summaries see it too


def _library_0_2_0(root: Path, pages: list[str]) -> str:
    """A library exactly as glosa 0.2.0 creates it (its schema, written out)."""
    root.mkdir()
    doc_id = new_doc_id()
    with sqlite3.connect(root / DB_FILENAME) as conn:
        conn.executescript(f"""
            PRAGMA auto_vacuum = INCREMENTAL;
            CREATE TABLE documents (id TEXT PRIMARY KEY
                CHECK (id GLOB 'gl-*' AND length(id) = 35 AND substr(id, 4) NOT GLOB '*[^0-9a-f]*'),
                name TEXT NOT NULL UNIQUE, description TEXT, created_at TEXT NOT NULL,
                page_count INTEGER NOT NULL CHECK (page_count >= 0), mode TEXT NOT NULL, toc_source TEXT, metadata TEXT);
            CREATE INDEX documents_created_at ON documents (created_at DESC, id);
            CREATE TABLE pages (doc_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
                page INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY (doc_id, page)) WITHOUT ROWID;
            CREATE TABLE trees (doc_id TEXT PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE, tree TEXT NOT NULL);
            PRAGMA application_id = {APPLICATION_ID};
            PRAGMA user_version = 1;
        """)
        conn.execute("INSERT INTO documents VALUES (?, 'old.pdf', NULL, '2026-12-18T00:00:00.000Z', ?, 'flash', NULL, NULL)",
                     (doc_id, len(pages)))
        conn.executemany("INSERT INTO pages VALUES (?, ?, ?)", [(doc_id, i, t) for i, t in enumerate(pages, 1)])
        conn.execute("INSERT INTO trees VALUES (?, '[]')", (doc_id,))
    conn.close()
    return doc_id


def test_a_0_2_0_library_opens_and_gets_the_new_column(tmp_path) -> None:
    doc_id = _library_0_2_0(tmp_path / "lib", ["one", "", " \n\t\xa0", "four"])
    store = DocStore(tmp_path / "lib")
    doc = store.get_document(doc_id)
    assert doc is not None and set(doc) == DOC_KEYS | set(INFO_KEYS)
    # Blank pages are read off the stored texts; why, and which pages were cut, was never recorded.
    assert _lists(doc) == {"empty_pages": [2, 3], "failed_pages": None, "image_pages": None, "truncated_pages": None}
    report = {"empty_pages": [1], "failed_pages": [1], "image_pages": [], "truncated_pages": [2]}
    new, _ = store.add_document(name="new.pdf", pages=["", "x"], tree=[], description=None, mode="flash",
                                toc_source=None, metadata=None, info=report)
    assert _lists(store.get_document(new)) == report
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1  # glosa 0.2.0 can still open it
    conn.close()


def _has_info(store: DocStore) -> bool:
    with sqlite3.connect(store.db_path) as conn:
        found = conn.execute("SELECT 1 FROM pragma_table_info('documents') WHERE name = 'info'").fetchone()
    conn.close()
    return found is not None


def test_reading_a_0_2_0_library_changes_nothing(tmp_path) -> None:
    """So a read-only one opens, and reading does not wait for whoever writes to it."""
    doc_id = _library_0_2_0(tmp_path / "lib", ["one", ""])
    writer = sqlite3.connect(tmp_path / "lib" / DB_FILENAME, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        store = DocStore(tmp_path / "lib", lock_timeout=0.2)
        assert store.get_document(doc_id)["empty_pages"] == [2]
        assert store.list_documents()[1] == 1 and store.get_pages(doc_id, [1])
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert not _has_info(store)
    with pytest.raises(GlosaError):  # a document that is not stored leaves it alone, too
        store.add_document(name="a.pdf", pages=iter([None]), tree=[], description=None, mode="flash",
                           toc_source=None, metadata=None, info=None)
    assert not _has_info(store) and store.get_document(doc_id)["empty_pages"] == [2]
    store.add_document(name="a.pdf", pages=["x"], tree=[], description=None, mode="flash",
                       toc_source=None, metadata=None, info=None)
    assert _has_info(store) and store.get_document(doc_id)["empty_pages"] == [2]


def test_an_older_backup_put_back_while_the_store_is_open(tmp_path) -> None:
    new = dict(pages=["x"], tree=[], description=None, mode="flash", toc_source=None, metadata=None)
    store = DocStore(tmp_path / "lib")
    store.get_document(store.add_document(name="a.pdf", info={"failed_pages": [1]}, **new)[0])
    old = _library_0_2_0(tmp_path / "backup", ["one"])
    for suffix in ("-wal", "-shm"):
        (tmp_path / "lib" / (DB_FILENAME + suffix)).unlink(missing_ok=True)
    (tmp_path / "lib" / DB_FILENAME).write_bytes((tmp_path / "backup" / DB_FILENAME).read_bytes())
    added, _ = store.add_document(name="b.pdf", info={"failed_pages": [1]}, **new)
    assert store.get_document(added)["failed_pages"] == [1] and store.get_document(old)


def test_two_openers_may_migrate_at_once(tmp_path) -> None:
    doc_id = _library_0_2_0(tmp_path / "lib", ["one", ""])
    results, barrier = [], threading.Barrier(8)

    def read() -> None:
        store = DocStore(tmp_path / "lib")
        barrier.wait()
        results.append(store.get_document(doc_id)["empty_pages"])

    threads = [threading.Thread(target=read) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == [[2]] * 8


# --------------------------------------------------------------------------- damage

FLATE = b"/Filter /FlateDecode "
ASCII85 = b"/Filter [/ASCII85Decode /FlateDecode] "


def _long_page(word: str) -> bytes:
    return b"".join(text(72, 760 - 9 * i, f"{word} line {i} " + "abcdefgh"[i % 8] * (i % 30), 8) for i in range(75))


def _hurt(data: bytes) -> bytes:
    middle = len(data) // 2
    return data[:middle] + bytes(b ^ 0x5A for b in data[middle : middle + 24]) + data[middle + 24 :]


@pytest.mark.parametrize("mode", ["flash", "standard"])
def test_text_lost_from_the_middle_of_a_page_is_reported(mock_llm, tmp_path, caplog, mode) -> None:
    good, bad = zlib.compress(_long_page("good")), _hurt(zlib.compress(_long_page("bad")))
    path = _pdf(tmp_path, [stream(good, FLATE), stream(bad, FLATE), stream(good, FLATE)])
    client = _client(mock_llm, tmp_path / "lib")
    with caplog.at_level(logging.WARNING, logger="glosa"):
        got = client.submit_document(path, mode=mode)
    second = client.get_page_content(got["doc_id"], 2)[0]["text"]
    assert "bad line 0" in second and "bad line 74" not in second  # PDFium says nothing about it
    assert got["damaged_streams"] == 1 and got["empty_pages"] == []
    assert "the PDF is damaged (1 of its streams)" in caplog.text
    reply = json.loads(client.call_tool("get_document", {"doc_name": "a.pdf"}))
    assert "The PDF file is damaged" in reply["note"]


def _damage(tmp_path: Path, *streams: bytes) -> int | None:
    return pdf.damaged_streams(_pdf(tmp_path, list(streams)))


def test_streams_that_lose_nothing_are_not_damaged(tmp_path) -> None:
    raw = _long_page("x") * 3
    whole = zlib.compress(raw)
    flushed = zlib.compressobj()
    flushed_only = flushed.compress(raw) + flushed.flush(zlib.Z_SYNC_FLUSH)
    wrong_sum = whole[:-4] + b"\1\2\3\4"
    for streams in (
        [stream(whole, FLATE)],
        [stream(whole + b"\r\n", FLATE)],  # /Length counts the line end
        [stream(whole[:-4], FLATE)],  # no checksum
        [stream(flushed_only, FLATE)],  # never closed
        [stream(wrong_sum, FLATE)] * 3,  # a writer that never gets the checksum right
        [stream(b"", FLATE), stream(b"\x80" * 99, b"/Filter /DCTDecode "), stream(raw)],
        [stream(_hurt(whole), FLATE + b"/Subtype /Image ")],  # no text to lose
        [stream(a85encode(whole) + b"~>", ASCII85)],
        [stream(a85encode(whole, wrapcol=77) + b"\n~>\n", ASCII85)],
        [stream(whole, FLATE + b"/Note (" + b"x" * 5000 + b") ")],
        [stream(text(72, 700, "1 0 obj << /Filter /FlateDecode >>") + b"(stream\n no data endstream) Tj")],
    ):
        assert _damage(tmp_path, *streams) == 0


def test_damaged_streams_are_counted(tmp_path, monkeypatch) -> None:
    whole = zlib.compress(_long_page("x") * 3)
    good = stream(whole, FLATE)
    assert _damage(tmp_path, good, stream(whole[: len(whole) // 2], FLATE), good) == 1  # cut short
    assert _damage(tmp_path, good, stream(b"\xff" + whole[1:], FLATE), good) == 1  # not zlib
    assert _damage(tmp_path, good, stream(whole[:-4] + b"\1\2\3\4", FLATE), good) == 1  # garbled
    cut = whole[: len(whole) // 2]
    for hidden in (
        stream(a85encode(cut) + b"~>", ASCII85),
        stream(cut, b"/Filter /#46lateDecode "),
        stream(cut, FLATE + b"/Note (" + b"x" * 5000 + b") "),
        stream(cut, FLATE).replace(b"stream\n", b"stream \r\n", 1),
        stream(cut, FLATE).replace(b">>", b">> % a note >>\n% and another\n", 1),
    ):
        assert _damage(tmp_path, good, hidden, good) == 1
    for size in (64, 97, 4096):  # wherever the blocks end
        monkeypatch.setattr(pdf, "_BLOCK", size)
        assert _damage(tmp_path, good, stream(_hurt(whole), FLATE), good, stream(_hurt(whole), FLATE)) == 2


def test_streams_the_damage_check_cannot_read_make_the_result_unknown(tmp_path) -> None:
    whole = zlib.compress(_long_page("x") * 3)
    good, cut = stream(whole, FLATE), stream(whole[: len(whole) // 2], FLATE)
    for other in (b"/Filter /LZWDecode ", b"/Filter 50 0 R ", b"/Filter [/ASCIIHexDecode /FlateDecode] "):
        assert _damage(tmp_path, good, stream(b"\x80" * 99, other)) is None
        assert _damage(tmp_path, good, stream(b"\x80" * 99, other), cut) == 1


def test_the_damage_check_gives_up_in_time(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pdf, "DAMAGE_CHECK_SECONDS", -1.0)
    assert _damage(tmp_path, stream(zlib.compress(b"x" * 100), FLATE)) is None
    assert pdf.damaged_streams(tmp_path / "gone.pdf") is None


def test_the_damage_check_is_not_held_up_by_comments(tmp_path) -> None:
    """Many ">>%" on one line, then many lines of "%", in front of the word stream."""
    path = _pdf(tmp_path, [stream(zlib.compress(b"x" * 100), FLATE)])
    path.write_bytes(path.read_bytes() + b">>%" * 16_000 + b"\n" + b"%\n" * 24_000 + b">>\nstream\n")
    started = time.monotonic()
    pdf.damaged_streams(path)
    assert time.monotonic() - started < 2.5
