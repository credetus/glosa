"""Tests for glosa.store, the SQLite document store."""

from __future__ import annotations

import json
import multiprocessing
import os
import queue as queue_mod
import re
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from glosa import store as store_mod
from glosa.errors import ConfigError, GlosaError, InvalidInputError
from glosa.store import (
    APPLICATION_ID,
    DOC_ID_RE,
    INFO_KEYS,
    MAX_LIST_LIMIT,
    DocStore,
    new_doc_id,
    validate_doc_id,
)

ISO_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")

TREE: list[dict[str, Any]] = [
    {
        "title": "Intro",
        "node_id": "0000",
        "start_index": 1,
        "end_index": 3,
        "summary": "Opening.",
        "nodes": [
            {
                "title": "Details",
                "node_id": "0001",
                "start_index": 2,
                "end_index": 3,
                "summary": "More.",
            }
        ],
    }
]


def add(store: DocStore, name: str = "doc.pdf", pages: Any = ("one", "two", "three"), **kw: Any):
    args: dict[str, Any] = {
        "name": name,
        "pages": pages,
        "tree": TREE,
        "description": "A document.",
        "mode": "flash",
        "toc_source": "detected",
        "metadata": None,
    }
    args.update(kw)
    return store.add_document(**args)


@contextmanager
def raw(store: DocStore) -> Iterator[sqlite3.Connection]:
    """A direct connection to the store's database (closed afterwards, for Windows cleanup)."""
    conn = sqlite3.connect(store.db_path)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Deterministic, strictly increasing created_at values (or a fixed one via state['fixed'])."""
    state: dict[str, Any] = {"n": 0, "fixed": None}
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def fake() -> str:
        if state["fixed"]:
            return state["fixed"]
        state["n"] += 1
        t = base + timedelta(seconds=state["n"])
        return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    monkeypatch.setattr(store_mod, "_utc_now_iso", fake)
    return state


# --------------------------------------------------------------------------- ids

BAD_IDS: list[Any] = [
    "gl-' OR 1=1 --",
    "\x00",
    "gl-" + "0" * 31 + "\x00",
    "../x",
    "..\\x",
    "gl-" + "A" * 32,
    "gl-" + "g" * 32,
    "gl-" + "0" * 32 + "\n",
    "gl-" + "0" * 33,
    "pi-" + "0" * 32,
    " gl-" + "0" * 31,
    "",
    123,
    None,
    1.5,
    b"gl-" + b"0" * 32,
    ["gl-" + "0" * 32],
]


def test_new_doc_id_format() -> None:
    ids = {new_doc_id() for _ in range(200)}
    assert len(ids) == 200
    for doc_id in ids:
        assert DOC_ID_RE.fullmatch(doc_id)
        assert validate_doc_id(doc_id) == doc_id


@pytest.mark.parametrize("bad", BAD_IDS, ids=repr)
def test_validate_doc_id_rejects(bad: Any) -> None:
    with pytest.raises(InvalidInputError) as ei:
        validate_doc_id(bad)
    assert ei.value.status_code == 400
    assert isinstance(ei.value, ValueError)


def test_validate_doc_id_str_subclass() -> None:
    class Sneaky(str):
        def __len__(self) -> int:
            return 35

        def __eq__(self, other: object) -> bool:
            return True

        __hash__ = str.__hash__

    with pytest.raises(InvalidInputError):
        validate_doc_id(Sneaky("x"))
    good = validate_doc_id(Sneaky("gl-" + "a" * 32))
    assert type(good) is str and good == "gl-" + "a" * 32


_ID_METHODS = {
    "get_document": lambda s, i: s.get_document(i),
    "delete_document": lambda s, i: s.delete_document(i),
    "get_tree": lambda s, i: s.get_tree(i),
    "page_count": lambda s, i: s.page_count(i),
    "get_pages": lambda s, i: s.get_pages(i, [1]),
    "iter_page_range": lambda s, i: s.iter_page_range(i, 1, 2),
    "list_documents": lambda s, i: s.list_documents(ids=[i]),
    "find_id_by_name": lambda s, i: s.find_id_by_name("doc.pdf", ids=[i]),
    "names_like": lambda s, i: s.names_like(ids=[i]),
}


@pytest.mark.parametrize("method", sorted(_ID_METHODS))
def test_store_methods_reject_malicious_ids(store_dir: Path, method: str) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    call = _ID_METHODS[method]
    for bad in BAD_IDS:
        with pytest.raises(InvalidInputError):
            call(s, bad)
    # Nothing was touched.
    assert s.list_documents()[1] == 1
    assert s.get_document(doc_id) is not None
    assert s.get_pages(doc_id, [1, 2, 3]) == [(1, "one"), (2, "two"), (3, "three")]


# --------------------------------------------------------------------------- construction


def test_init_does_no_io_and_reads_create_nothing(tmp_path: Path) -> None:
    root = tmp_path / "a" / "b"
    s = DocStore(root)
    assert not (tmp_path / "a").exists()
    missing = new_doc_id()
    assert s.list_documents() == ([], 0)
    assert s.list_documents(ids=[missing]) == ([], 0)
    assert s.get_document(missing) is None
    assert s.get_tree(missing) is None
    assert s.page_count(missing) is None
    assert s.get_pages(missing, [1]) == []
    assert list(s.iter_page_range(missing, 1, 3)) == []
    assert s.name_available("doc.pdf") is True
    assert s.find_id_by_name("doc.pdf") is None
    assert s.names_like() == []
    assert s.delete_document(missing) is False
    assert not (tmp_path / "a").exists()

    add(s)
    assert (root / "glosa.db").is_file()
    assert Path(s.db_path) == root / "glosa.db"
    assert Path(s.root) == root


@pytest.mark.parametrize("bad", [None, b"bytes/path", "", "   ", "a\x00b", 5])
def test_root_validation(bad: Any) -> None:
    with pytest.raises(ConfigError):
        DocStore(bad)


@pytest.mark.parametrize("bad", [-1, True, "5", float("nan"), 10_000])
def test_lock_timeout_validation(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ConfigError):
        DocStore(tmp_path, lock_timeout=bad)


def test_root_is_expanded_and_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore("~/glosa-test-store-never-created")
    assert s.root == os.path.abspath(os.path.expanduser("~/glosa-test-store-never-created"))
    monkeypatch.chdir(tmp_path)
    rel = DocStore("rel")
    monkeypatch.chdir(tmp_path.parent)
    assert rel.root == str(tmp_path / "rel")  # frozen at construction
    assert "DocStore(root=" in repr(rel)


def test_import_glosa_does_not_load_sqlite() -> None:
    code = (
        "import sys, glosa\n"
        "bad = [m for m in ('sqlite3', 'glosa.store') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "import glosa.store\n"
        "assert 'sqlite3' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# --------------------------------------------------------------------------- CRUD


def test_crud_round_trip(store_dir: Path) -> None:
    s = DocStore(store_dir)
    meta = {"k": [1, 2.5, None, True], "nested": {"a": "b"}}
    doc_id, name = add(s, metadata=meta)
    assert DOC_ID_RE.fullmatch(doc_id)
    assert name == "doc.pdf"

    doc = s.get_document(doc_id)
    assert doc is not None
    assert set(doc) == {
        "id",
        "name",
        "description",
        "created_at",
        "page_count",
        "mode",
        "toc_source",
        "metadata",
        *INFO_KEYS,
    }
    assert doc["id"] == doc_id
    assert doc["name"] == "doc.pdf"
    assert doc["description"] == "A document."
    assert ISO_RE.fullmatch(doc["created_at"])
    assert doc["page_count"] == 3
    assert doc["mode"] == "flash"
    assert doc["toc_source"] == "detected"
    assert doc["metadata"] == meta

    assert s.get_tree(doc_id) == TREE
    assert s.get_pages(doc_id, [3, 1, 1, 99, 0, -4]) == [(1, "one"), (3, "three")]
    assert list(s.iter_page_range(doc_id, 2, 3)) == [(2, "two"), (3, "three")]
    assert s.page_count(doc_id) == 3
    assert s.name_available("doc.pdf") is False
    assert s.name_available("other.pdf") is True
    assert s.find_id_by_name("doc.pdf") == doc_id
    assert s.find_id_by_name("nope.pdf") is None
    assert s.names_like() == ["doc.pdf"]
    docs, total = s.list_documents()
    assert total == 1 and docs == [{k: v for k, v in doc.items() if k not in INFO_KEYS}]

    assert s.delete_document(doc_id) is True
    assert s.get_document(doc_id) is None
    assert s.get_tree(doc_id) is None
    assert s.page_count(doc_id) is None
    assert s.get_pages(doc_id, [1]) == []
    assert list(s.iter_page_range(doc_id, 1, 3)) == []
    assert s.delete_document(doc_id) is False
    assert s.name_available("doc.pdf") is True
    assert s.list_documents() == ([], 0)


def test_optional_fields_zero_pages_and_modes(store_dir: Path) -> None:
    s = DocStore(store_dir)
    a, _ = add(
        s, name="a.md", pages=[], tree=[], description=None, toc_source=None, mode="markdown"
    )
    doc = s.get_document(a)
    assert doc is not None
    assert doc["page_count"] == 0
    assert doc["description"] is None and doc["toc_source"] is None and doc["metadata"] is None
    assert doc["mode"] == "markdown"
    assert s.get_tree(a) == []
    assert s.get_pages(a, [1]) == []
    b, _ = add(s, name="b.pdf", mode="standard", metadata={})
    doc_b = s.get_document(b)
    assert doc_b is not None and doc_b["mode"] == "standard" and doc_b["metadata"] == {}


def test_pages_from_any_iterable(store_dir: Path) -> None:
    s = DocStore(store_dir)
    a, _ = add(s, name="tuple.pdf", pages=("x", "y"))
    b, _ = add(s, name="gen.pdf", pages=(f"g{i}" for i in range(1, 6)))
    c, _ = add(s, name="map.pdf", pages=map(str.upper, ["a", "b"]))
    assert s.page_count(a) == 2 and s.page_count(b) == 5 and s.page_count(c) == 2
    assert s.get_pages(b, range(1, 6)) == [(i, f"g{i}") for i in range(1, 6)]
    assert s.get_pages(c, [1, 2]) == [(1, "A"), (2, "B")]


def _circular() -> dict[str, Any]:
    d: dict[str, Any] = {}
    d["self"] = d
    return d


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ""},
        {"name": "   "},
        {"name": 5},
        {"name": None},
        {"name": b"x.pdf"},
        {"mode": "bogus"},
        {"mode": None},
        {"mode": ["flash"]},
        {"description": 5},
        {"toc_source": b"x"},
        {"tree": {"title": "x"}},
        {"tree": None},
        {"tree": [{"title": {1, 2}}]},
        {"metadata": [1, 2]},
        {"metadata": "x"},
        {"metadata": {"x": float("nan")}},
        {"metadata": {"x": float("inf")}},
        {"metadata": {"x": {1, 2}}},
        {"metadata": {(1, 2): "tuple key"}},
        {"metadata": _circular()},
        {"pages": "abc"},
        {"pages": b"abc"},
        {"pages": 5},
        {"pages": None},
    ],
    ids=lambda o: f"{next(iter(o))}={next(iter(o.values()))!r}"[:60],
)
def test_add_document_validation(store_dir: Path, overrides: dict[str, Any]) -> None:
    s = DocStore(store_dir)
    with pytest.raises(InvalidInputError):
        add(s, **overrides)
    assert not store_dir.exists()  # rejected before any I/O


def test_bad_page_item_and_failing_iterable_roll_back(store_dir: Path) -> None:
    s = DocStore(store_dir)
    keep, _ = add(s, name="keep.pdf")

    with pytest.raises(InvalidInputError, match="page 2"):
        add(s, name="bad.pdf", pages=["ok", 5, "x"])

    def boom() -> Iterator[str]:
        yield "a"
        yield "b"
        raise RuntimeError("extraction failed")

    with pytest.raises(RuntimeError, match="extraction failed"):
        add(s, name="bad.pdf", pages=boom())

    assert s.name_available("bad.pdf")
    assert s.list_documents()[1] == 1
    with raw(s) as c:
        assert c.execute("SELECT count(*) FROM pages").fetchone()[0] == 3
        assert c.execute("SELECT count(*) FROM trees").fetchone()[0] == 1
        assert c.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
    # The store still works after the rollbacks.
    _, name = add(s, name="bad.pdf")
    assert name == "bad.pdf"
    assert s.get_document(keep) is not None


def test_delete_cascades_pages_and_tree(store_dir: Path) -> None:
    s = DocStore(store_dir)
    a, _ = add(s, name="a.pdf", pages=["1", "2", "3"])
    b, _ = add(s, name="b.pdf", pages=["x"])
    assert s.delete_document(a) is True
    with raw(s) as c:
        assert c.execute("SELECT count(*) FROM pages WHERE doc_id = ?", (a,)).fetchone()[0] == 0
        assert c.execute("SELECT count(*) FROM trees WHERE doc_id = ?", (a,)).fetchone()[0] == 0
        assert c.execute("SELECT count(*) FROM pages WHERE doc_id = ?", (b,)).fetchone()[0] == 1
        assert c.execute("SELECT count(*) FROM trees WHERE doc_id = ?", (b,)).fetchone()[0] == 1
    assert s.get_pages(b, [1]) == [(1, "x")]


class _NoScript:
    """Connection proxy whose executescript fails (the post-delete vacuum)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def executescript(self, sql: str) -> None:
        raise sqlite3.OperationalError("database is locked")


def test_delete_survives_a_failed_vacuum(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    doc, _ = add(s)
    original_open = DocStore._open
    monkeypatch.setattr(DocStore, "_open", lambda self: _NoScript(original_open(self)))
    assert s.delete_document(doc) is True  # committed before the best-effort vacuum
    assert s.get_document(doc) is None
    assert s.get_pages(doc, [1]) == []


def test_vacuum_does_not_wait_for_another_writer(
    store_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = DocStore(store_dir)
    doc, _ = add(s, pages=[f"p{i} " * 400 for i in range(200)])
    monkeypatch.setattr(DocStore, "_reclaim_space", lambda self: None)
    assert s.delete_document(doc)
    monkeypatch.undo()
    with raw(s) as c:
        free = c.execute("PRAGMA freelist_count").fetchone()[0]
    assert free > 0

    with raw(s) as blocker:
        blocker.isolation_level = None
        blocker.execute("BEGIN IMMEDIATE")  # another writer holds the lock
        try:
            t0 = time.monotonic()
            s._reclaim_space()  # skipped at once, not after the 5 s busy timeout
            assert time.monotonic() - t0 < 2
        finally:
            blocker.execute("ROLLBACK")
    with raw(s) as c:
        assert c.execute("PRAGMA freelist_count").fetchone()[0] == free

    with s.session():  # the lock is free again: this one runs, on the pinned connection
        s._reclaim_space()
        conn = s._pin().conn
        assert conn is not None and not _is_closed(conn)
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000  # restored
    with raw(s) as c:
        assert c.execute("PRAGMA freelist_count").fetchone()[0] == 0


# --------------------------------------------------------------------------- listing


def test_list_newest_first_and_paging(store_dir: Path, clock: dict[str, Any]) -> None:
    s = DocStore(store_dir)
    ids = [add(s, name=f"d{i}.pdf")[0] for i in range(7)]
    newest = ids[::-1]

    docs, total = s.list_documents(limit=3)
    assert total == 7 and [d["id"] for d in docs] == newest[:3]
    docs, total = s.list_documents(limit=3, offset=3)
    assert total == 7 and [d["id"] for d in docs] == newest[3:6]
    docs, total = s.list_documents(limit=3, offset=6)
    assert total == 7 and [d["id"] for d in docs] == newest[6:]
    assert s.list_documents(limit=3, offset=7) == ([], 7)
    assert s.list_documents(offset=10**12) == ([], 7)
    docs, _ = s.list_documents(limit=MAX_LIST_LIMIT)
    assert [d["id"] for d in docs] == newest
    assert [d["created_at"] for d in docs] == sorted((d["created_at"] for d in docs), reverse=True)
    assert s.names_like() == [f"d{i}.pdf" for i in range(6, -1, -1)]
    assert s.names_like(limit=2) == ["d6.pdf", "d5.pdf"]


def test_list_ties_are_ordered_by_id(store_dir: Path, clock: dict[str, Any]) -> None:
    s = DocStore(store_dir)
    old = add(s, name="old.pdf")[0]
    clock["fixed"] = "2027-01-01T00:00:00.000Z"
    same = [add(s, name=f"same{i}.pdf")[0] for i in range(6)]
    docs, total = s.list_documents()
    assert total == 7
    assert [d["id"] for d in docs] == sorted(same) + [old]
    docs, total = s.list_documents(ids=[old, *same])
    assert [d["id"] for d in docs] == sorted(same) + [old]


class _Index:
    def __init__(self, v: int) -> None:
        self.v = v

    def __index__(self) -> int:
        return self.v


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": MAX_LIST_LIMIT + 1},
        {"limit": True},
        {"limit": 1.5},
        {"limit": "5"},
        {"limit": None},
        {"offset": -1},
        {"offset": True},
        {"offset": 1.0},
        {"offset": 2**63},
        {"name": 5},
        {"ids": 5},
        {"ids": b"gl-" + b"0" * 32},
        {"ids": [None]},
    ],
    ids=repr,
)
def test_list_documents_validation(store_dir: Path, kwargs: dict[str, Any]) -> None:
    s = DocStore(store_dir)
    add(s)
    with pytest.raises(InvalidInputError):
        s.list_documents(**kwargs)


def test_list_documents_accepts_index_types(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    docs, total = s.list_documents(limit=_Index(1), offset=_Index(0))
    assert total == 1 and len(docs) == 1
    with pytest.raises(InvalidInputError):
        s.names_like(limit=0)
    with pytest.raises(InvalidInputError):
        s.names_like(limit=MAX_LIST_LIMIT + 1)


def test_name_filter_is_exact(store_dir: Path) -> None:
    s = DocStore(store_dir)
    a, _ = add(s, name="a.pdf")
    add(s, name="b.pdf")
    a1, n = add(s, name="a.pdf")
    assert n == "a_1.pdf"
    docs, total = s.list_documents(name="a.pdf")
    assert total == 1 and [d["id"] for d in docs] == [a]
    docs, total = s.list_documents(name="a_1.pdf")
    assert total == 1 and [d["id"] for d in docs] == [a1]
    assert s.list_documents(name="A.PDF") == ([], 0)
    assert s.list_documents(name="a") == ([], 0)
    assert s.list_documents(name="zzz.pdf", limit=1) == ([], 0)
    assert s.list_documents(name="a.pdf", offset=1) == ([], 1)


def test_ids_scope(store_dir: Path, clock: dict[str, Any]) -> None:
    s = DocStore(store_dir)
    ids = [add(s, name=f"s{i}.pdf")[0] for i in range(6)]
    scope = [ids[1], ids[3], ids[5]]

    docs, total = s.list_documents(ids=scope)
    assert total == 3 and [d["id"] for d in docs] == [ids[5], ids[3], ids[1]]
    docs, total = s.list_documents(ids=scope, limit=2, offset=1)
    assert total == 3 and [d["id"] for d in docs] == [ids[3], ids[1]]
    docs, total = s.list_documents(ids=scope, name="s3.pdf")
    assert total == 1 and [d["id"] for d in docs] == [ids[3]]
    assert s.list_documents(ids=scope, name="s0.pdf") == ([], 0)
    assert s.list_documents(ids=[]) == ([], 0)
    assert s.list_documents(ids=scope, offset=3) == ([], 3)
    docs, total = s.list_documents(ids=ids[2])  # a lone id string is a one-id scope
    assert total == 1 and docs[0]["id"] == ids[2]
    assert s.list_documents(ids=[ids[1], ids[1], ids[1]])[1] == 1
    assert s.list_documents(ids=(i for i in scope))[1] == 3

    # Large scopes are chunked (> 500 ids per IN list) and still ordered and paged globally.
    big = [new_doc_id() for _ in range(1200)]
    big[100:100] = [ids[1]]
    big[700:700] = [ids[5]]
    big.append(ids[3])
    docs, total = s.list_documents(ids=big)
    assert total == 3 and [d["id"] for d in docs] == [ids[5], ids[3], ids[1]]
    docs, total = s.list_documents(ids=big, limit=1, offset=2)
    assert total == 3 and [d["id"] for d in docs] == [ids[1]]

    assert s.find_id_by_name("s3.pdf", ids=scope) == ids[3]
    assert s.find_id_by_name("s3.pdf", ids=big) == ids[3]
    assert s.find_id_by_name("s0.pdf", ids=scope) is None
    assert s.find_id_by_name("s0.pdf", ids=[]) is None
    assert s.find_id_by_name("s0.pdf") == ids[0]
    assert s.names_like(ids=big) == ["s5.pdf", "s3.pdf", "s1.pdf"]
    assert s.names_like(ids=big, limit=1) == ["s5.pdf"]
    assert s.names_like(ids=[]) == []


def test_find_and_name_available_validate_types(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    for bad in (None, 5, b"doc.pdf"):
        with pytest.raises(InvalidInputError):
            s.find_id_by_name(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidInputError):
            s.name_available(bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- names


def test_name_dedupe_suffixes_and_overflow(store_dir: Path) -> None:
    s = DocStore(store_dir)
    names = [add(s, name="report.pdf", pages=["x"])[1] for _ in range(100)]
    assert names == ["report.pdf"] + [f"report_{i}.pdf" for i in range(1, 100)]

    with pytest.raises(GlosaError, match="Too many documents with similar names") as ei:
        add(s, name="report.pdf")
    assert ei.value.code == "NAME_CONFLICT"
    assert s.list_documents()[1] == 100
    with raw(s) as c:
        assert c.execute("SELECT count(*) FROM pages").fetchone()[0] == 100
        assert c.execute("SELECT count(*) FROM trees").fetchone()[0] == 100

    # Freeing a suffix makes it available again.
    victim = s.find_id_by_name("report_42.pdf")
    assert victim is not None and s.delete_document(victim)
    assert add(s, name="report.pdf")[1] == "report_42.pdf"


def test_name_dedupe_long_names_stay_bounded(store_dir: Path) -> None:
    s = DocStore(store_dir)
    long_name = "x" * 170 + "é" * 4 + ".pdf"  # 182 UTF-8 bytes
    first = add(s, name=long_name)[1]
    second = add(s, name=long_name)[1]
    third = add(s, name=long_name)[1]
    assert first == long_name
    assert len({first, second, third}) == 3
    for n in (second, third):
        assert len(n.encode("utf-8")) <= 180
    assert second.endswith("_1.pdf") and third.endswith("_2.pdf")
    # Names without an extension get a plain suffix.
    assert add(s, name="notes")[1] == "notes"
    assert add(s, name="notes")[1] == "notes_1"


def test_thread_race_names_unique(store_dir: Path) -> None:
    shared = DocStore(store_dir)  # fresh root: the threads also race on creating it
    barrier = threading.Barrier(8)
    names: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def work(k: int) -> None:
        s = shared if k % 2 else DocStore(store_dir)
        barrier.wait(timeout=30)
        for _ in range(3):
            try:
                n = add(s, name="same.pdf", pages=["a", "b"])[1]
            except BaseException as exc:
                with lock:
                    errors.append(exc)
            else:
                with lock:
                    names.append(n)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors
    assert sorted(names) == sorted(["same.pdf"] + [f"same_{i}.pdf" for i in range(1, 24)])
    assert shared.list_documents()[1] == 24


def test_concurrent_first_use_creates_schema_once(tmp_path: Path) -> None:
    """Separate instances racing to create a fresh store: no instance may see it as foreign."""
    for round_no in range(8):
        root = tmp_path / f"r{round_no}"
        barrier = threading.Barrier(8)
        errors: list[BaseException] = []
        names: list[str] = []
        lock = threading.Lock()

        def work(k: int, root: Path = root, barrier: threading.Barrier = barrier) -> None:
            s = DocStore(root)
            barrier.wait(timeout=30)
            try:
                n = add(s, name=f"t{k}.pdf")[1]
            except BaseException as exc:
                with lock:
                    errors.append(exc)
            else:
                with lock:
                    names.append(n)

        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not errors, errors
        assert sorted(names) == sorted(f"t{k}.pdf" for k in range(8))
        with raw(DocStore(root)) as c:
            assert c.execute("PRAGMA user_version").fetchone()[0] == 1
            assert c.execute("PRAGMA auto_vacuum").fetchone()[0] == 2


def _race_worker(root: str, n: int, barrier: Any, results: Any) -> None:
    """Runs in a spawned process: add the same name ``n`` times."""
    from glosa.store import DocStore

    store = DocStore(root)
    names: list[str] = []
    errors: list[str] = []
    try:
        barrier.wait(timeout=60)
    except Exception as exc:
        errors.append(f"barrier: {exc!r}")
    for _ in range(n):
        try:
            _, final = store.add_document(
                name="race.pdf",
                pages=iter(["a", "b", "c"]),
                tree=[],
                description=None,
                mode="flash",
                toc_source=None,
                metadata=None,
            )
            names.append(final)
        except Exception as exc:
            errors.append(repr(exc))
    results.put((names, errors))


def test_process_race_names_unique(store_dir: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_race_worker, args=(str(store_dir), 5, barrier, results))
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    try:
        collected = [results.get(timeout=120) for _ in procs]
    except queue_mod.Empty:
        pytest.fail("a worker process did not report")
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
    assert [p.exitcode for p in procs] == [0, 0, 0, 0]
    errors = [e for _, errs in collected for e in errs]
    names = [n for ns, _ in collected for n in ns]
    assert errors == []
    assert sorted(names) == sorted(["race.pdf"] + [f"race_{i}.pdf" for i in range(1, 20)])

    s = DocStore(store_dir)
    docs, total = s.list_documents(limit=100)
    assert total == 20 and sorted(d["name"] for d in docs) == sorted(names)
    assert all(d["page_count"] == 3 for d in docs)
    with raw(s) as c:
        assert c.execute("SELECT count(*) FROM pages").fetchone()[0] == 60


# --------------------------------------------------------------------------- pages


def test_get_pages_sorted_deduped_chunked(store_dir: Path) -> None:
    s = DocStore(store_dir)
    doc, _ = add(s, pages=[f"p{i}" for i in range(1, 1201)])
    req = [*range(1200, 0, -2), 0, -1, 5000, 10**30, 7, 7, 7]
    got = s.get_pages(doc, req)
    expected = sorted({p for p in req if 1 <= p <= 1200})
    assert len(expected) > 500  # exercises the chunked IN lists
    assert [p for p, _ in got] == expected
    assert all(text == f"p{p}" for p, text in got)
    assert all(isinstance(row, tuple) for row in got)
    assert s.get_pages(doc, 3) == [(3, "p3")]
    assert len(s.get_pages(doc, range(1, 1201))) == 1200
    assert s.get_pages(doc, []) == []
    assert s.get_pages(doc, (p for p in [2, 1])) == [(1, "p1"), (2, "p2")]
    assert s.get_pages(doc, [_Index(4)]) == [(4, "p4")]
    assert s.get_pages(new_doc_id(), [1]) == []
    for bad in ("12", b"12", None, [1.0], [True], ["1"], [None]):
        with pytest.raises(InvalidInputError):
            s.get_pages(doc, bad)


def test_clip_range_matches_brute_force() -> None:
    for hi in (0, 1, 7):
        for start in range(-9, 12):
            for stop in range(-9, 12):
                for step in (-4, -3, -1, 1, 2, 5):
                    r = range(start, stop, step)
                    clipped = store_mod._clip_range(r, hi)
                    assert clipped.step > 0
                    assert list(clipped) == sorted(p for p in r if 1 <= p <= hi), (r, hi)


def test_get_pages_huge_range_is_clamped(store_dir: Path) -> None:
    s = DocStore(store_dir)
    doc, _ = add(s, pages=[f"p{i}" for i in range(1, 11)])
    t0 = time.monotonic()
    assert s.get_pages(doc, range(-(10**15), 10**15)) == [(i, f"p{i}") for i in range(1, 11)]
    assert s.get_pages(doc, range(10**15, -(10**15), -3))[:2] == [(1, "p1"), (4, "p4")]
    assert s.get_pages(doc, range(11, 10**18)) == []
    assert time.monotonic() - t0 < 5  # would never finish if the range were walked


def test_iter_page_range(store_dir: Path) -> None:
    s = DocStore(store_dir)
    doc, _ = add(s, pages=[f"p{i}" for i in range(1, 41)])
    assert [p for p, _ in s.iter_page_range(doc, 1, 40)] == list(range(1, 41))  # several batches
    assert list(s.iter_page_range(doc, 1, 40))[-1] == (40, "p40")
    assert list(s.iter_page_range(doc, 5, 4)) == []
    assert [p for p, _ in s.iter_page_range(doc, -10, 3)] == [1, 2, 3]
    assert [p for p, _ in s.iter_page_range(doc, 38, 10**30)] == [38, 39, 40]
    assert list(s.iter_page_range(doc, 41, 50)) == []
    assert list(s.iter_page_range(new_doc_id(), 1, 5)) == []
    for start, end in (("1", 2), (1, 2.0), (True, 2), (1, None)):
        with pytest.raises(InvalidInputError):
            s.iter_page_range(doc, start, end)  # validated eagerly, before iteration

    # The iterator holds no connection, so another thread may consume it.
    it = s.iter_page_range(doc, 1, 40)
    first = next(it)
    rest: list[tuple[int, str]] = []
    th = threading.Thread(target=lambda: rest.extend(it))
    th.start()
    th.join(timeout=30)
    assert [p for p, _ in [first, *rest]] == list(range(1, 41))

    # A delete between batches ends the iteration cleanly.
    it = s.iter_page_range(doc, 1, 40)
    head = [next(it) for _ in range(store_mod._RANGE_BATCH)]
    assert [p for p, _ in head] == list(range(1, store_mod._RANGE_BATCH + 1))
    assert s.delete_document(doc)
    assert list(it) == []


def test_large_document_streams_and_reads_one_page(
    store_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = DocStore(store_dir)
    n_pages = 20_000
    filler = "lorem ipsum dolor sit amet " * 20  # ~540 chars, ~11 MB for the whole document

    def pages() -> Iterator[str]:
        for i in range(1, n_pages + 1):
            yield f"page {i} {filler}"

    tracemalloc.start()
    try:
        doc_id, _ = add(s, name="big.pdf", pages=pages())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 3 * 2**20, f"insert peak {peak} bytes: pages were materialized"
    assert s.page_count(doc_id) == n_pages

    steps: list[int] = []
    original_open = DocStore._open

    def counting_open(self: DocStore) -> sqlite3.Connection:
        conn = original_open(self)
        conn.set_progress_handler(lambda: steps.append(1), 100)  # one tick per 100 VM ops
        return conn

    monkeypatch.setattr(DocStore, "_open", counting_open)

    tracemalloc.start()
    try:
        got = s.get_pages(doc_id, [12345])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got == [(12345, f"page 12345 {filler}")]
    assert peak < 256 * 1024, f"single-page read peak {peak} bytes"
    assert len(steps) < 20, f"{len(steps) * 100} VM ops for one page"

    steps.clear()
    assert [p for p, _ in s.iter_page_range(doc_id, 19_999, 30_000)] == [19_999, 20_000]
    assert len(steps) < 20

    steps.clear()  # calibration: reading 2,000 pages costs far more
    assert len(s.get_pages(doc_id, range(1, 2001))) == 2000
    assert len(steps) > 50

    # Deleting returns the space to the file system (auto_vacuum=INCREMENTAL).
    size_before = os.path.getsize(s.db_path)
    assert size_before > 5 * 2**20
    assert s.delete_document(doc_id)
    assert os.path.getsize(s.db_path) < size_before / 10


# --------------------------------------------------------------------------- files


def test_reopen_existing_db(store_dir: Path) -> None:
    s1 = DocStore(store_dir)
    a, _ = add(s1, name="a.pdf", metadata={"x": 1})
    s2 = DocStore(store_dir)
    doc = s2.get_document(a)
    assert doc is not None and doc["name"] == "a.pdf" and doc["metadata"] == {"x": 1}
    assert s2.get_pages(a, [2]) == [(2, "two")]
    _, n = add(s2, name="a.pdf")
    assert n == "a_1.pdf"
    assert s1.list_documents()[1] == 2
    with raw(s1) as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1
        assert c.execute("PRAGMA application_id").fetchone()[0] == APPLICATION_ID
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert c.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # incremental


def test_connection_pragmas(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    conn = s._open()
    try:
        assert conn.isolation_level is None
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -2048
        assert conn.execute("PRAGMA mmap_size").fetchone()[0] == 0
    finally:
        conn.close()


def test_schema_constraints(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    with raw(s) as c:
        for bad in ("gl-xyz", "gl-" + "A" * 32, "nope", "gl-" + "0" * 32 + "'"):
            with pytest.raises(sqlite3.IntegrityError):
                c.execute(
                    "INSERT INTO documents (id, name, created_at, page_count, mode) "
                    "VALUES (?, ?, 't', 0, 'flash')",
                    (bad, f"n-{bad}"),
                )
        with pytest.raises(sqlite3.IntegrityError):  # UNIQUE name
            c.execute(
                "INSERT INTO documents (id, name, created_at, page_count, mode) "
                "VALUES (?, 'doc.pdf', 't', 0, 'flash')",
                (new_doc_id(),),
            )
        c.rollback()
        sql = " ".join(
            r[0] for r in c.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")
        )
        assert "WITHOUT ROWID" in sql and "ON DELETE CASCADE" in sql
        assert (
            c.execute(
                "SELECT count(*) FROM sqlite_master WHERE name = 'documents_created_at'"
            ).fetchone()[0]
            == 1
        )


def test_corrupt_db_file_is_refused(store_dir: Path) -> None:
    store_dir.mkdir()
    db = store_dir / "glosa.db"
    junk = b"this is not a database\n" * 100
    db.write_bytes(junk)
    s = DocStore(store_dir)
    for op in (
        s.list_documents,
        lambda: add(s),
        lambda: s.get_document(new_doc_id()),
        lambda: s.delete_document(new_doc_id()),
    ):
        with pytest.raises(GlosaError, match="not a glosa database"):
            op()
    assert db.read_bytes() == junk  # never overwritten


def test_sqlite_magic_with_garbage_is_refused(store_dir: Path) -> None:
    store_dir.mkdir()
    (store_dir / "glosa.db").write_bytes(b"SQLite format 3\x00" + b"\xff" * 4080)
    s = DocStore(store_dir)
    with pytest.raises(GlosaError) as ei:
        s.list_documents()
    assert not isinstance(ei.value, InvalidInputError)
    assert isinstance(ei.value.__cause__, sqlite3.DatabaseError)


def test_foreign_sqlite_db_is_refused(tmp_path: Path) -> None:
    a = tmp_path / "a"
    a.mkdir()
    conn = sqlite3.connect(a / "glosa.db")
    conn.execute("CREATE TABLE foo (x)")
    conn.commit()
    conn.close()
    with pytest.raises(GlosaError, match="not a glosa database"):
        DocStore(a).list_documents()

    b = tmp_path / "b"
    b.mkdir()
    conn = sqlite3.connect(b / "glosa.db")
    conn.execute("PRAGMA user_version = 1")  # right version, wrong application_id
    conn.close()
    with pytest.raises(GlosaError, match="not a glosa database"):
        DocStore(b).list_documents()


@pytest.mark.parametrize("auto_vacuum", [0, 1, 2])
def test_foreign_sqlite_db_is_never_modified(tmp_path: Path, auto_vacuum: int) -> None:
    db = tmp_path / "glosa.db"
    conn = sqlite3.connect(db)
    conn.execute(f"PRAGMA auto_vacuum = {auto_vacuum}")
    conn.execute("CREATE TABLE foo (x)")
    conn.execute("INSERT INTO foo VALUES (1)")
    conn.commit()
    conn.close()
    before = db.read_bytes()
    s = DocStore(tmp_path)
    with pytest.raises(GlosaError, match="not a glosa database"):
        s.list_documents()
    with pytest.raises(GlosaError, match="not a glosa database"):
        add(s)
    assert db.read_bytes() == before  # header (auto_vacuum, journal mode) untouched
    assert sorted(p.name for p in tmp_path.iterdir()) == ["glosa.db"]


def test_future_user_version_is_refused(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    with raw(s) as c:
        c.execute("PRAGMA user_version = 2")
    s2 = DocStore(store_dir)
    with pytest.raises(GlosaError, match="newer glosa") as ei:
        s2.list_documents()
    assert ei.value.code == "STORE_VERSION"
    with pytest.raises(GlosaError, match="newer glosa"):
        add(s2, name="other.pdf")


def test_storage_path_is_a_file(tmp_path: Path) -> None:
    f = tmp_path / "file"
    f.write_text("x")
    s = DocStore(f)
    assert s.list_documents() == ([], 0)
    with pytest.raises(GlosaError, match="not a directory"):
        add(s)


def test_db_path_is_a_directory(store_dir: Path) -> None:
    (store_dir / "glosa.db").mkdir(parents=True)
    s = DocStore(store_dir)
    with pytest.raises(GlosaError):
        s.list_documents()
    with pytest.raises(GlosaError):
        add(s)


def test_db_file_removed_while_running(store_dir: Path) -> None:
    s = DocStore(store_dir)
    add(s)
    assert not os.path.exists(s.db_path + "-wal")  # every connection is closed
    os.remove(s.db_path)
    assert s.list_documents() == ([], 0)
    assert not os.path.exists(s.db_path)  # reads never create the database
    _, name = add(s, name="doc.pdf")
    assert name == "doc.pdf" and s.list_documents()[1] == 1


def test_close_is_idempotent_and_store_stays_usable(store_dir: Path) -> None:
    with DocStore(store_dir) as s:
        add(s)
    s.close()
    s.close()
    assert s.list_documents()[1] == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_posix_permissions(store_dir: Path) -> None:
    old = os.umask(0)
    try:
        s = DocStore(store_dir)
        add(s)
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(store_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(s.db_path).st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_posix_existing_dir_permissions_untouched(tmp_path: Path) -> None:
    root = tmp_path / "shared"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    s = DocStore(root)
    add(s)
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o755
    assert stat.S_IMODE(os.stat(s.db_path).st_mode) == 0o600


# --------------------------------------------------------------------------- text


def test_unicode_round_trip(store_dir: Path) -> None:
    s = DocStore(store_dir)
    name = "Bericht – résumé 報告書 🚀.pdf"
    pages = [
        "Ünïcødé ✓ 日本語のテキスト",
        "emoji 🚀👩‍🚀 and RTL שלום مرحبا",
        "combining e\u0301, NUL\x00inside, tab\tand\nnewline",
        "",
    ]
    tree = [
        {
            "title": "Глава 1 — «Введение» 🚀",
            "node_id": "0000",
            "start_index": 1,
            "end_index": 4,
            "summary": "要約",
        }
    ]
    meta = {"作者": "José", "tags": ["ü", "🚀"], "quote": 'he said "hi"\\'}
    doc_id, final = add(
        s, name=name, pages=pages, tree=tree, metadata=meta, description="Descripción 📄"
    )
    assert final == name
    assert s.get_pages(doc_id, range(1, 5)) == list(enumerate(pages, 1))
    assert list(s.iter_page_range(doc_id, 1, 4)) == list(enumerate(pages, 1))
    assert s.get_tree(doc_id) == tree
    doc = s.get_document(doc_id)
    assert doc is not None
    assert (
        doc["metadata"] == meta and doc["description"] == "Descripción 📄" and doc["name"] == name
    )
    assert s.find_id_by_name(name) == doc_id
    assert s.list_documents(name=name)[1] == 1

    with raw(s) as c:
        raw_tree, raw_meta = c.execute(
            "SELECT t.tree, d.metadata FROM trees t JOIN documents d ON d.id = t.doc_id"
        ).fetchone()
    # Compact JSON, non-ASCII kept as is.
    assert raw_tree == json.dumps(tree, ensure_ascii=False, separators=(",", ":"))
    assert raw_meta == json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    assert "Глава" in raw_tree and "\\u" not in raw_tree


def test_lone_surrogates_are_scrubbed(store_dir: Path) -> None:
    s = DocStore(store_dir)
    doc_id, final = add(
        s,
        name="sur\ud800.pdf",
        pages=["a\ud800b", "fine"],
        tree=[{"title": "x\udfffy", "node_id": "0000", "start_index": 1, "end_index": 2}],
        description="d\ud83d",
        toc_source="pages",
        metadata={"k\udc00": "v\ud800"},
    )
    assert final == "sur\ufffd.pdf"
    assert s.get_pages(doc_id, [1, 2]) == [(1, "a\ufffdb"), (2, "fine")]
    tree = s.get_tree(doc_id)
    assert tree is not None and tree[0]["title"] == "x\ufffdy"
    doc = s.get_document(doc_id)
    assert doc is not None
    assert doc["description"] == "d\ufffd"
    assert doc["metadata"] == {"k\ufffd": "v\ufffd"}
    assert s.find_id_by_name("sur\ud800.pdf") == doc_id
    assert s.name_available("sur\ud800.pdf") is False
    for page, text in s.get_pages(doc_id, [1, 2]):
        text.encode("utf-8")  # surrogate-free


def test_unicode_storage_path(tmp_path: Path) -> None:
    s = DocStore(tmp_path / "störe 日本 🚀")
    doc_id, _ = add(s)
    assert DocStore(tmp_path / "störe 日本 🚀").get_pages(doc_id, [1]) == [(1, "one")]


# --------------------------------------------------------------------------- locking


def test_readers_not_blocked_and_writers_wait(store_dir: Path) -> None:
    s = DocStore(store_dir)
    seed, _ = add(s, name="seed.pdf")
    started = threading.Event()
    release = threading.Event()
    outcome: dict[str, Any] = {}

    def slow_pages() -> Iterator[str]:
        yield "first"
        started.set()
        release.wait(20)
        yield "second"

    def writer(key: str, **kw: Any) -> None:
        try:
            outcome[key] = add(s, **kw)
        except BaseException as exc:
            outcome[key] = exc

    t1 = threading.Thread(
        target=writer, args=("slow",), kwargs={"name": "slow.pdf", "pages": slow_pages()}
    )
    t1.start()
    try:
        assert started.wait(20)
        # The writer holds the write lock; readers still get a consistent snapshot at once.
        t0 = time.monotonic()
        docs, total = s.list_documents()
        assert total == 1 and docs[0]["id"] == seed
        assert s.get_pages(seed, [1]) == [(1, "one")]
        assert s.name_available("slow.pdf")  # uncommitted rows are invisible
        assert time.monotonic() - t0 < 3

        t2 = threading.Thread(target=writer, args=("second",), kwargs={"name": "slow.pdf"})
        t2.start()
        time.sleep(0.3)
        assert t2.is_alive() and "second" not in outcome  # waiting for the lock
    finally:
        release.set()
    t1.join(30)
    t2.join(30)
    assert outcome["slow"][1] == "slow.pdf"
    assert outcome["second"][1] == "slow_1.pdf"
    assert s.page_count(outcome["slow"][0]) == 2


class _FakeConn:
    def __init__(self, failures: int, message: str = "database is locked") -> None:
        self.failures = failures
        self.message = message
        self.calls = 0

    def execute(self, sql: str) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise sqlite3.OperationalError(self.message)


def test_begin_immediate_retries_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod.time, "sleep", lambda s: None)
    s = DocStore(tmp_path, lock_timeout=30)
    conn = _FakeConn(failures=3)
    s._begin_immediate(conn)  # type: ignore[arg-type]
    assert conn.calls == 4

    impatient = DocStore(tmp_path, lock_timeout=0)
    with pytest.raises(sqlite3.OperationalError):
        impatient._begin_immediate(_FakeConn(failures=1))  # type: ignore[arg-type]

    other = _FakeConn(failures=1, message="disk I/O error")
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        s._begin_immediate(other)  # type: ignore[arg-type]
    assert other.calls == 1  # not a busy error: no retry


def test_sqlite_errors_become_glosa_errors(tmp_path: Path) -> None:
    s = DocStore(tmp_path)
    err = s._error(sqlite3.OperationalError("database is locked"))
    assert isinstance(err, GlosaError) and "busy" in str(err) and err.code == "STORE_ERROR"
    err = s._error(sqlite3.DatabaseError("file is not a database"))
    assert "not a glosa database" in str(err)
    err = s._error(sqlite3.OperationalError("disk I/O error"))
    assert str(err).startswith("Document store error")


# --------------------------------------------------------------------------- sessions


def _count_opens(monkeypatch: pytest.MonkeyPatch) -> list[sqlite3.Connection]:
    opened: list[sqlite3.Connection] = []
    original_open = DocStore._open

    def recording_open(self: DocStore) -> sqlite3.Connection:
        conn = original_open(self)
        opened.append(conn)
        return conn

    monkeypatch.setattr(DocStore, "_open", recording_open)
    return opened


def _is_closed(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


def test_calls_outside_a_session_close_their_connection(
    store_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    opened = _count_opens(monkeypatch)
    s.get_document(doc_id)
    s.get_pages(doc_id, [1])
    list(s.iter_page_range(doc_id, 1, 3))
    s.list_documents()
    assert len(opened) == 4
    assert all(_is_closed(c) for c in opened)


def test_session_reuses_one_connection(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s, pages=[f"p{i}" for i in range(1, 41)])
    opened = _count_opens(monkeypatch)
    with s.session() as same:
        assert same is s
        with s.session():  # nesting keeps the same connection
            assert s.get_document(doc_id) is not None
            assert len(list(s.iter_page_range(doc_id, 1, 40))) == 40  # 3 batches
        assert s.get_pages(doc_id, [1, 2]) == [(1, "p1"), (2, "p2")]
        other_id, _ = add(s, name="other.pdf")
        assert s.list_documents()[1] == 2
        assert s.delete_document(other_id)
        assert len(opened) == 1
        assert not _is_closed(opened[0])
        assert not opened[0].in_transaction  # nothing held between calls
    assert len(opened) == 1 and _is_closed(opened[0])
    s.get_document(doc_id)  # back to one connection per call
    assert len(opened) == 2 and _is_closed(opened[1])


def test_session_is_per_thread(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    opened = _count_opens(monkeypatch)
    errors: list[BaseException] = []

    def other_thread() -> None:
        try:
            s.get_document(doc_id)
            s.get_document(doc_id)
        except BaseException as exc:
            errors.append(exc)

    with s.session():
        s.get_document(doc_id)
        th = threading.Thread(target=other_thread)
        th.start()
        th.join(timeout=30)
        s.get_document(doc_id)
    assert not errors
    assert len(opened) == 3  # 1 pinned in this thread + 2 per-call in the other one


def test_session_recovers_after_errors(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    opened = _count_opens(monkeypatch)
    with s.session():
        s.get_document(doc_id)
        with pytest.raises(InvalidInputError):
            s.get_pages(doc_id, ["x"])  # fails inside a read transaction
        assert len(opened) == 1 and _is_closed(opened[0])  # dropped, not reused
        with pytest.raises(GlosaError, match="Too many"):
            for _ in range(101):
                add(s, name="loop.pdf", pages=["x"])
        assert s.get_pages(doc_id, [1]) == [(1, "one")]
        assert not opened[-1].in_transaction
    with pytest.raises(RuntimeError):
        with s.session():
            s.get_document(doc_id)
            raise RuntimeError("caller error")
    assert all(_is_closed(c) for c in opened)


def test_session_on_missing_store_creates_nothing(tmp_path: Path) -> None:
    s = DocStore(tmp_path / "none")
    with s.session():
        assert s.list_documents() == ([], 0)
        assert s.get_document(new_doc_id()) is None
    assert not (tmp_path / "none").exists()
    s.close()


# --------------------------------------------------------------------------- fork (POSIX)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fork_start_method_race(store_dir: Path) -> None:
    warm = DocStore(store_dir)
    add(warm, name="warm.pdf")  # the parent has used the store before forking
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(4)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_race_worker, args=(str(store_dir), 5, barrier, results))
        for _ in range(4)
    ]
    for p in procs:
        p.start()
    try:
        collected = [results.get(timeout=120) for _ in procs]
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
    assert [e for _, errs in collected for e in errs] == []
    names = sorted(n for ns, _ in collected for n in ns)
    assert names == sorted(["race.pdf"] + [f"race_{i}.pdf" for i in range(1, 20)])
    assert warm.list_documents()[1] == 21


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fork_inside_a_session(store_dir: Path) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    with s.session():
        assert s.get_document(doc_id) is not None  # pins a connection in this thread
        pid = os.fork()
        if pid == 0:  # child: must not reuse (or close) the parent's connection
            code = 1
            try:
                ok = s.get_document(doc_id) is not None
                ok = ok and add(s, name="child.pdf")[1] == "child.pdf"
                code = 0 if ok and store_mod._FORK_ORPHANS else 2
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        # The parent's pinned connection still works after the child exited.
        assert s.get_pages(doc_id, [1]) == [(1, "one")]
        assert s.find_id_by_name("child.pdf") is not None
    assert s.list_documents()[1] == 2


def test_a_second_store_of_the_process_leaves_the_first_ones_locks_alone(store_dir: Path) -> None:
    """On POSIX, closing any descriptor of a file drops the process's locks on it. Another process
    then takes the library for unused, and deletes the WAL that is still written to."""
    first = DocStore(store_dir)
    other = "import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); c.execute('SELECT count(*) FROM documents').fetchone(); c.close()"
    with first.session():
        add(first, name="one.pdf")
        assert DocStore(store_dir).list_documents()[1] == 1
        subprocess.run([sys.executable, "-c", other, str(store_dir / "glosa.db")], check=True)
        assert (store_dir / "glosa.db-wal").exists()
        add(first, name="two.pdf")
        assert DocStore(store_dir).list_documents()[1] == 2


def test_a_session_object_shared_by_threads(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    doc_id, _ = add(s)
    shared = s.session()
    opened = _count_opens(monkeypatch)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            for _ in range(200):
                with shared:
                    assert s.page_count(doc_id) == 3 and s.get_pages(doc_id, [1]) == [(1, "one")]
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(opened) == 800 and all(_is_closed(c) for c in opened)


def test_a_signal_handler_may_use_the_store_while_it_is_set_up(store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = DocStore(store_dir)
    set_up = DocStore._init_schema
    seen: list[Any] = []

    def interrupted(store: DocStore) -> None:
        if not seen:
            seen.append(None)
            seen.append(store.list_documents())
        set_up(store)

    monkeypatch.setattr(DocStore, "_init_schema", interrupted)
    thread = threading.Thread(target=lambda: add(s), daemon=True)  # it used to wait for itself
    thread.start()
    thread.join(20)
    assert seen == [None, ([], 0)] and s.list_documents()[1] == 1 and s._gen == 1
