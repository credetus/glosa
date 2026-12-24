# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""SQLite document store.

One file, ``<root>/glosa.db``, holds every indexed document:

* ``documents``: one row per document (unique display name, description,
  creation time, page count, indexing mode, TOC source, user metadata JSON);
* ``pages``: the text of every page, keyed by ``(doc_id, page)`` for random access;
* ``trees``: the document tree as compact JSON.

Design notes:

* No I/O happens before the first call. Reads on a store that does not exist yet
  return empty results and create nothing. The first write creates the directory
  (mode 0o700) and the database file (mode 0o600) on POSIX.
* Every call uses its own short-lived connection (or, inside
  ``with store.session():``, one connection pinned to the calling thread), so one
  ``DocStore`` can be shared by threads, and several processes can use the same
  root. SQLite's locking serializes writers on every platform.
  ``add_document`` picks a unique name and inserts the document, its pages and its
  tree in one ``BEGIN IMMEDIATE`` transaction, so concurrent submits can never
  produce duplicate names.
* Document ids are checked against a strict allowlist regex before any query, and
  all SQL is parametrized.
* Reads touch only what they need: ``get_pages`` and ``iter_page_range`` use the
  ``(doc_id, page)`` primary key, and pages are inserted from any iterable
  without materializing the document.
"""

from __future__ import annotations

import json
import logging
import operator
import os
import random
import re
import sqlite3
import threading
import time
import uuid
import weakref
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from typing import Any

from .errors import ConfigError, GlosaError, InvalidInputError, is_foreign
from .text import scrub_surrogates, truncate_filename

__all__ = [
    "APPLICATION_ID",
    "DB_FILENAME",
    "DOC_ID_RE",
    "MAX_LIST_LIMIT",
    "MODES",
    "SCHEMA_VERSION",
    "DocStore",
    "new_doc_id",
    "validate_doc_id",
]

log = logging.getLogger(__name__)

DOC_ID_RE = re.compile(r"^gl-[0-9a-f]{32}$")
DB_FILENAME = "glosa.db"
SCHEMA_VERSION = 1
APPLICATION_ID = 0x676C6F73  # b"glos": marks the SQLite file as a glosa store
MODES = ("flash", "standard", "markdown")
MAX_LIST_LIMIT = 10_000
MAX_NAME_SUFFIX = 99

_DOC_ID_LEN = 35
_BUSY_TIMEOUT_MS = 5000
_IN_CHUNK = 500  # at most this many values per IN (...) list
_RANGE_BATCH = 16  # pages fetched per round trip by iter_page_range
_INT64_MAX = 2**63 - 1
_POSIX = os.name == "posix"

_CONNECTION_PRAGMAS = (
    "PRAGMA foreign_keys = ON",
    f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}",
    "PRAGMA cache_size = -2048",
    "PRAGMA mmap_size = 0",
    "PRAGMA journal_size_limit = 67108864",
    "PRAGMA trusted_schema = OFF",
)

_SCHEMA = (
    """CREATE TABLE documents (
        id TEXT PRIMARY KEY
            CHECK (id GLOB 'gl-*' AND length(id) = 35 AND substr(id, 4) NOT GLOB '*[^0-9a-f]*'),
        name TEXT NOT NULL UNIQUE,
        description TEXT,
        created_at TEXT NOT NULL,
        page_count INTEGER NOT NULL CHECK (page_count >= 0),
        mode TEXT NOT NULL,
        toc_source TEXT,
        metadata TEXT,
        info TEXT
    )""",
    "CREATE INDEX documents_created_at ON documents (created_at DESC, id)",
    """CREATE TABLE pages (
        doc_id TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        page INTEGER NOT NULL,
        text TEXT NOT NULL,
        PRIMARY KEY (doc_id, page)
    ) WITHOUT ROWID""",
    """CREATE TABLE trees (
        doc_id TEXT PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE,
        tree TEXT NOT NULL
    )""",
)

# Session connections inherited through fork(): kept referenced so the child
# never closes (and so never releases the locks of) the parent's handles.
_FORK_ORPHANS: list[sqlite3.Connection] = []


class _Connection(sqlite3.Connection):
    """A connection that can be referred to weakly."""

    thread = 0  # the thread that opened it
    closed_for_fork = False


class _Call:
    """One call into SQLite, under way for as long as this object lives: an exception raised by
    a signal handler, wherever it strikes, leaves none behind."""

    __slots__ = ("__weakref__",)


class _CallRef(weakref.ref[_Call]):
    """Tells whose call it is without a reference to the call: the traceback of an exception that
    strikes meanwhile would keep that, and another thread's call would never seem to end.

    Compared by identity: a call can end before its reference was ever hashed."""

    __slots__ = ("thread",)
    __eq__ = object.__eq__
    __hash__ = object.__hash__
    thread: int


class _ForkGate:
    """Lets the process fork only while no thread is inside SQLite or has a connection open.

    SQLite keeps its mutexes and its record of the locks it holds in the process. A child forked
    in the middle of another thread's call inherits both as they are, for good: it hangs, finds
    the store busy, or shares the file without locking it, which loses documents.

    A call takes no lock: a signal handler may raise at any point, use the library or fork, and a
    lock left locked would stop every later call. The callbacks of the weak references are
    built-in methods, because Python drops what a signal handler raises inside one.

    Python also drops what is raised in a fork hook, and forks all the same. So :meth:`before`
    ends only when its work is done, and can run again.
    """

    WAIT = 30.0  # seconds a fork waits for calls under way; then it goes on
    POLL = 0.001

    def __init__(self) -> None:
        self.turn = threading.RLock()  # held by the thread that forks, others wait for it
        self.fork_lock = threading.Lock()  # locked while a thread forks or waits to: no new calls
        self.last_lock = threading.Lock()  # locked once it waits no more: nothing is closed now
        self.forker = 0
        self.deadline = 0.0
        self.pid = os.getpid()
        self.calls: set[_CallRef] = set()
        self.pinned: set[weakref.ref[_Connection]] = set()  # every open connection

    def enter(self, closing: bool = False) -> _Call:
        """Register a call, after a fork under way. Delete the result when the call is over.

        ``closing``: only to close a connection. That does not wait for a fork that waits itself:
        maybe for a write, which waits until this connection's transaction has ended.
        """
        lock = self.last_lock if closing else self.fork_lock
        call = _Call()
        ref = _CallRef(call, self.calls.discard)
        ref.thread = me = threading.get_ident()
        try:
            while True:
                self.calls.add(ref)  # then look at the lock; a fork does it the other way round
                if not lock.locked() or self.forker == me or me in self._busy(ref):
                    return call
                self.calls.discard(ref)
                time.sleep(self.POLL)
        except BaseException:
            self.calls.discard(ref)  # the traceback keeps ``call`` alive
            raise

    def pin(self, conn: _Connection) -> None:
        """Have the connection closed before a fork, unless its thread is in a call."""
        conn.thread = threading.get_ident()
        self.pinned.add(weakref.ref(conn, self.pinned.discard))

    def _busy(self, but: _CallRef | None = None) -> set[int]:
        """The threads with a call under way, other than ``but``."""
        return {ref.thread for ref in list(self.calls) if ref is not but}

    def before(self) -> None:
        dropped: BaseException | None = None
        while True:
            try:
                self._prepare()
                break
            except BaseException as exc:  # a time limit or Ctrl-C while waiting
                dropped = exc
        if dropped is not None:
            raise dropped  # Python reports it as ignored

    def _prepare(self) -> None:
        me = threading.get_ident()
        if not self.turn._is_owned():  # type: ignore[attr-defined]
            self.turn.acquire()
        if not self.fork_lock.locked():  # else it is this thread's, from a run that was interrupted
            self.forker = me
            self.deadline = time.monotonic() + self.WAIT
            self.fork_lock.acquire()
        while True:
            if not self.last_lock.locked():
                self.last_lock.acquire()
            busy = self._busy()
            if not busy - {me} or time.monotonic() >= self.deadline:
                break
            self.last_lock.release()
            time.sleep(self.POLL)
        for ref in list(self.pinned):
            conn = ref()
            if conn is not None and conn.thread not in busy:
                conn.closed_for_fork = True
                conn.close()

    def after_in_child(self) -> None:
        self.pid = os.getpid()
        me = threading.get_ident()
        _FORK_ORPHANS.extend(conn for ref in list(self.pinned) if (conn := ref()) is not None)
        for ref in list(self.calls):
            if ref.thread != me:
                self.calls.discard(ref)
        self.pinned.clear()


class _Pin:
    """The connection that a thread's sessions share. It lives as long as they do."""

    __slots__ = ("__weakref__", "conn", "gen", "pid")

    def __init__(self) -> None:
        self.conn: _Connection | None = None
        self.gen = self.pid = 0


class _Session:
    """What :meth:`DocStore.session` returns.

    An exception raised by a signal handler can strike just as a session begins. The session is
    then never left, and ends only with the exception's traceback: maybe much later, in the
    middle of another call or in another thread. So it owns the connection, and nothing here
    counts sessions.
    """

    __slots__ = ("_pins", "_store")

    def __init__(self, store: DocStore) -> None:
        self._store = store
        self._pins: dict[int, tuple[_Pin, bool]] = {}  # by thread; True: this session began it

    def __enter__(self) -> DocStore:
        pin = self._store._pin()
        outermost = pin is None
        if pin is None:
            pin = _Pin()
            self._store._local.pin = weakref.ref(pin)
        self._pins.setdefault(threading.get_ident(), (pin, outermost))
        return self._store

    def __exit__(self, *exc: object) -> None:
        pin, outermost = self._pins.pop(threading.get_ident(), (None, False))
        if outermost and pin is not None:
            _close_pinned(pin)


def _close_pinned(pin: _Pin) -> None:
    """Close the connection, also when a signal handler raises in here. An open one would be
    closed by Python's garbage collection, which drops what a second one raises meanwhile."""
    conn = pin.conn
    if conn is None:
        return
    call = None
    try:
        call = _FORK_GATE.enter(closing=True)
    finally:
        try:
            pin.conn = None
            if pin.pid == _FORK_GATE.pid:
                conn.close()
            else:  # inherited through fork(): never close the parent's connection here
                _FORK_ORPHANS.append(conn)
        finally:
            del call


_FORK_GATE = _ForkGate()
if hasattr(os, "register_at_fork"):
    # Twice, in case a signal handler raises before the first run gets into its ``try``. The locks
    # are released by built-in methods, in which no signal handler runs: they do not wait.
    os.register_at_fork(before=_FORK_GATE.before, after_in_child=_FORK_GATE.after_in_child)
    os.register_at_fork(before=_FORK_GATE.before)
    for _lock in (_FORK_GATE.last_lock, _FORK_GATE.fork_lock, _FORK_GATE.turn):
        os.register_at_fork(
            after_in_parent=_lock.release,
            after_in_child=_lock._at_fork_reinit,  # type: ignore[union-attr]
        )

_DOC_COLUMNS = "id, name, description, created_at, page_count, mode, toc_source, metadata"
#: What indexing found out about a document, kept as JSON in ``documents.info`` and part
#: of its record (``get_document`` only). None where the version that stored the
#: document did not record it: the column is NULL for glosa 0.2.0.
INFO_KEYS = (
    "empty_pages",
    "failed_pages",
    "image_pages",
    "truncated_pages",
    "pages_without_headings",
    "damaged_streams",
    "indexed_by",
)
_BLANKS = " \t\n\r\f\v\x85\xa0"
_ORDER = "ORDER BY created_at DESC, id ASC"


# --------------------------------------------------------------------------- ids


def new_doc_id() -> str:
    """Return a fresh document id: ``"gl-"`` followed by 32 lowercase hex digits."""
    return "gl-" + uuid.uuid4().hex


def validate_doc_id(doc_id: object) -> str:
    """Return ``doc_id`` as a plain ``str`` if it is a well-formed id.

    Raises:
        InvalidInputError: not a string, or not ``gl-`` + 32 lowercase hex digits.
    """
    if not isinstance(doc_id, str):
        raise InvalidInputError(f"doc_id must be a string, not {type(doc_id).__name__}")
    if type(doc_id) is not str:  # a str subclass may override __len__/__eq__/__str__
        doc_id = str.__str__(doc_id)
    if len(doc_id) != _DOC_ID_LEN or DOC_ID_RE.fullmatch(doc_id) is None:
        raise InvalidInputError(
            f"Invalid document id {doc_id[:40]!r}: expected 'gl-' followed by 32 lowercase hex digits"
        )
    return doc_id


# --------------------------------------------------------------------------- helpers


def _utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with milliseconds and a ``Z`` suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _as_int(value: object, what: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool):
        raise InvalidInputError(f"{what} must be an integer, not bool")
    try:
        number = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise InvalidInputError(f"{what} must be an integer, not {type(value).__name__}") from None
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        if hi is None:
            raise InvalidInputError(f"{what} must be >= {lo}")
        raise InvalidInputError(f"{what} must be between {lo} and {hi}")
    return number


def _opt_text(value: object, what: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidInputError(f"{what} must be a string or None, not {type(value).__name__}")
    return scrub_surrogates(str.__str__(value))


def _name_arg(value: object, what: str = "name") -> str:
    if not isinstance(value, str):
        raise InvalidInputError(f"{what} must be a string, not {type(value).__name__}")
    return scrub_surrogates(str.__str__(value))


def _dumps(value: Any, what: str) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise InvalidInputError(f"{what} must be JSON-serializable: {str(exc)[:200]}") from exc
    return scrub_surrogates(text)


def _scope(ids: Any) -> list[str] | None:
    """Validate an optional id scope; a lone id string counts as a one-id scope."""
    if ids is None:
        return None
    if isinstance(ids, str):
        ids = (ids,)
    elif isinstance(ids, (bytes, bytearray, memoryview)) or not isinstance(ids, Iterable):
        raise InvalidInputError("ids must be a sequence of document ids")
    return list(dict.fromkeys(validate_doc_id(i) for i in ids))


def _chunks(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _clip_range(r: range, hi: int) -> range:
    """The members of ``r`` that lie in ``1..hi``, as an ascending range (constant time)."""
    if r.step < 0:
        r = r[::-1]
    start = r.start
    if start < 1:
        start += -((start - 1) // r.step) * r.step  # first member >= 1
    return range(start, min(r.stop, hi + 1), r.step)


def _qmarks(n: int) -> str:
    return ",".join("?" * n)


def _is_busy(exc: BaseException) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in (5, 6)  # SQLITE_BUSY, SQLITE_LOCKED
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _rollback(conn: sqlite3.Connection) -> None:
    try:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    except sqlite3.Error:  # the connection is closed right after; that rolls back too
        log.debug("glosa store: rollback failed", exc_info=True)


def _doc_dict(row: Sequence[Any]) -> dict[str, Any]:
    meta_json = row[7]
    metadata: Any = None
    if meta_json is not None:
        try:
            metadata = json.loads(meta_json)
        except ValueError:
            log.warning(
                "glosa store: unreadable metadata JSON for %s; treating it as absent", row[0]
            )
    return {
        "id": row[0],
        "name": row[1],
        "description": row[2],
        "created_at": row[3],
        "page_count": row[4],
        "mode": row[5],
        "toc_source": row[6],
        "metadata": metadata,
    }


class _PageRows:
    """Iterator of ``(doc_id, page, text)`` rows that counts what it yields.

    Feeds ``executemany`` straight from the caller's iterable, one page at a time.
    """

    __slots__ = ("_doc_id", "_it", "count")

    def __init__(self, doc_id: str, pages: Iterable[str]) -> None:
        self._doc_id = doc_id
        self._it = iter(pages)
        self.count = 0

    def __iter__(self) -> _PageRows:
        return self

    def __next__(self) -> tuple[str, int, str]:
        text = next(self._it)
        if not isinstance(text, str):
            raise InvalidInputError(
                f"pages must yield str, got {type(text).__name__} for page {self.count + 1}"
            )
        self.count += 1
        return (self._doc_id, self.count, scrub_surrogates(str.__str__(text)))


# --------------------------------------------------------------------------- store


def _exists(path: str) -> bool:
    """``os.path.lexists``, which would take a time limit raised as TimeoutError (an
    OSError) for a missing file."""
    try:
        os.lstat(path)
    except (OSError, ValueError) as exc:
        if is_foreign(exc):
            raise
        return False
    return True


class DocStore:
    """Documents, page texts and trees in one SQLite file at ``<root>/glosa.db``.

    Thread-safe and multi-process safe. By default every call opens and closes
    its own connection, so nothing stays open between calls; ``session()`` pins
    one connection per thread for a block of calls.

    Args:
        root: storage directory (``~`` is expanded; a relative path is resolved
            against the current directory now, not at first use).
        lock_timeout: how long a write waits in total for another writer to
            finish, in seconds (each attempt also waits up to SQLite's 5 s busy timeout).
    """

    __slots__ = (
        "_db_path",
        "_gen",
        "_has_info",
        "_init_lock",
        "_local",
        "_lock_timeout",
        "_ready",
        "_root",
    )

    def __init__(self, root: str | os.PathLike[str], *, lock_timeout: float = 30.0) -> None:
        try:
            path = os.fspath(root)
        except TypeError:
            raise ConfigError(
                f"storage path must be a str or os.PathLike, not {type(root).__name__}"
            ) from None
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            raise ConfigError("storage path must be a non-empty text path")
        if (
            isinstance(lock_timeout, bool)
            or not isinstance(lock_timeout, (int, float))
            or not 0 <= lock_timeout <= 3600
        ):
            raise ConfigError("lock_timeout must be a number of seconds between 0 and 3600")
        self._root = os.path.abspath(os.path.expanduser(path))
        self._db_path = os.path.join(self._root, DB_FILENAME)
        self._lock_timeout = float(lock_timeout)
        self._init_lock = threading.RLock()  # a signal handler may use the store during its set-up
        self._local = threading.local()  # per-thread session state (see session())
        self._ready = False
        self._has_info = False  # the documents.info column is there, see _info_column
        self._gen = 0  # bumped on every (re)initialization; stale session connections are dropped

    def __repr__(self) -> str:
        return f"DocStore(root={self._root!r})"

    @property
    def root(self) -> str:
        """Absolute path of the storage directory."""
        return self._root

    @property
    def db_path(self) -> str:
        """Absolute path of the SQLite database file."""
        return self._db_path

    # ------------------------------------------------------------------ writes

    def add_document(
        self,
        *,
        name: str,
        pages: Iterable[str],
        tree: list[dict],
        description: str | None,
        mode: str,
        toc_source: str | None,
        metadata: dict | None,
        info: dict[str, Any] | None = None,
        doc_id: str | None = None,
        created_at: str | None = None,
    ) -> tuple[str, str]:
        """Store a document atomically and return ``(doc_id, final_name)``.

        One ``BEGIN IMMEDIATE`` transaction picks a unique name (``name``, then
        ``truncate_filename(name, suffix="_1")`` .. ``"_99"``), inserts the document
        row, streams ``pages`` (page numbers start at 1) and stores the tree as
        compact JSON. ``pages`` is consumed while the write lock is held, so it
        should be cheap to iterate (already-extracted text). If anything fails,
        nothing is stored. ``doc_id`` and ``created_at`` (default: new, now) are for imports.

        Raises:
            InvalidInputError: a malformed argument (checked before the transaction
                where possible; a non-str page aborts and rolls back).
            GlosaError: 99 suffixed variants of the name are taken, or a storage error.
        """
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("name must be a non-empty string")
        name = _name_arg(name)
        if not isinstance(mode, str) or mode not in MODES:
            raise InvalidInputError(f"mode must be one of {', '.join(MODES)}")
        mode = str.__str__(mode)
        description = _opt_text(description, "description")
        toc_source = _opt_text(toc_source, "toc_source")
        if not isinstance(tree, list):
            raise InvalidInputError("tree must be a list of nodes")
        tree_json = _dumps(tree, "tree")
        if metadata is not None and not isinstance(metadata, dict):
            raise InvalidInputError("metadata must be a dict or None")
        meta_json = None if metadata is None else _dumps(metadata, "metadata")
        info_json = None if info is None else _dumps(info, "info")
        if isinstance(pages, (str, bytes, bytearray, memoryview)) or not isinstance(
            pages, Iterable
        ):
            raise InvalidInputError("pages must be an iterable of page texts")

        doc_id = new_doc_id() if doc_id is None else validate_doc_id(doc_id)
        created_at = _utc_now_iso() if created_at is None else _name_arg(created_at, "created_at")
        rows = _PageRows(doc_id, pages)
        with self._write() as conn:
            self._has_info = False  # the file may have been replaced by an older library
            if self._info_column(conn) == "NULL":
                conn.execute("ALTER TABLE documents ADD COLUMN info TEXT")
            final_name = self._unique_name(conn, name)
            conn.execute(
                f"INSERT INTO documents ({_DOC_COLUMNS}, info) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)",  # noqa: S608
                (
                    doc_id,
                    final_name,
                    description,
                    created_at,
                    mode,
                    toc_source,
                    meta_json,
                    info_json,
                ),
            )
            conn.executemany("INSERT INTO pages (doc_id, page, text) VALUES (?, ?, ?)", rows)
            if rows.count:
                conn.execute(
                    "UPDATE documents SET page_count = ? WHERE id = ?", (rows.count, doc_id)
                )
            conn.execute("INSERT INTO trees (doc_id, tree) VALUES (?, ?)", (doc_id, tree_json))
        log.debug("glosa store: added %s (%d pages)", doc_id, rows.count)
        return doc_id, final_name

    def delete_document(self, doc_id: object) -> bool:
        """Delete a document with its pages and tree. Returns False if it did not exist."""
        doc_id = validate_doc_id(doc_id)
        call = _FORK_GATE.enter()
        try:
            exists = self._ensure(create=False)
        finally:
            del call
        if not exists:
            return False
        with self._write() as conn:
            deleted = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0
        if deleted:
            self._reclaim_space()
        return deleted

    # ------------------------------------------------------------------ reads

    def name_available(self, name: str) -> bool:
        """Advisory check that no document is called ``name`` (``add_document`` re-checks)."""
        name = _name_arg(name)
        with self._connect(create=False) as conn:
            if conn is None:
                return True
            row = conn.execute("SELECT 1 FROM documents WHERE name = ?", (name,)).fetchone()
        return row is None

    def get_document(self, doc_id: object) -> dict[str, Any] | None:
        """Return the document record, or None if it does not exist.

        Keys: id, name, description, created_at, page_count, mode, toc_source,
        metadata, and :data:`INFO_KEYS` (page lists hold 1-based page numbers).
        For a document stored by glosa 0.2.0, ``empty_pages`` is read from its
        page texts and the others are None (not recorded).
        """
        doc_id = validate_doc_id(doc_id)
        with self._connect(create=False) as conn:
            if conn is None:
                return None
            row = conn.execute(
                f"SELECT {_DOC_COLUMNS}, {self._info_column(conn)} FROM documents WHERE id = ?",  # noqa: S608
                (doc_id,),
            ).fetchone()
            if row is None:
                return None
            try:
                info = json.loads(row[8] or "null")
            except ValueError:
                log.warning(
                    "glosa store: unreadable info JSON for %s; treating it as absent", row[0]
                )
                info = None
            if not isinstance(info, dict):
                query = "SELECT page FROM pages WHERE doc_id = ? AND trim(text, ?) = '' ORDER BY page"
                info = {"empty_pages": [r[0] for r in conn.execute(query, (doc_id, _BLANKS))]}
        return {**_doc_dict(row), **{key: info.get(key) for key in INFO_KEYS}}

    def list_documents(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        name: str | None = None,
        ids: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return ``(documents, total)``, newest first (ties by id).

        ``name`` filters by exact name; ``ids`` restricts the listing to those
        documents. ``total`` counts every match, ignoring ``limit``/``offset``.

        Raises:
            InvalidInputError: limit outside 1..10000, a negative offset, a bad
                name type, or a malformed id in ``ids``.
        """
        limit = _as_int(limit, "limit", 1, MAX_LIST_LIMIT)
        offset = _as_int(offset, "offset", 0, _INT64_MAX)
        if name is not None:
            name = _name_arg(name)
        scope = _scope(ids)
        if scope is not None and not scope:
            return [], 0
        with self._reading() as conn:
            if conn is None:
                return [], 0
            if scope is None:
                where, params = ("WHERE name = ?", (name,)) if name is not None else ("", ())
                total = conn.execute(
                    f"SELECT count(*) FROM documents {where}",  # noqa: S608
                    params,
                ).fetchone()[0]
                if offset >= total:
                    return [], total
                rows = conn.execute(
                    f"SELECT {_DOC_COLUMNS} FROM documents {where} {_ORDER} LIMIT ? OFFSET ?",  # noqa: S608
                    (*params, limit, offset),
                ).fetchall()
                return [_doc_dict(r) for r in rows], total

            keys = self._scoped_keys(conn, scope, name)
            total = len(keys)
            wanted = [k[1] for k in keys[offset : offset + limit]]
            by_id: dict[str, dict[str, Any]] = {}
            for chunk in _chunks(wanted, _IN_CHUNK):
                for row in conn.execute(
                    f"SELECT {_DOC_COLUMNS} FROM documents WHERE id IN ({_qmarks(len(chunk))})",  # noqa: S608
                    tuple(chunk),
                ):
                    by_id[row[0]] = _doc_dict(row)
        return [by_id[i] for i in wanted if i in by_id], total

    def find_id_by_name(self, name: str, *, ids: Sequence[str] | None = None) -> str | None:
        """Return the id of the document called exactly ``name`` (within ``ids`` if given)."""
        name = _name_arg(name)
        scope = _scope(ids)
        if scope is not None and not scope:
            return None
        with self._connect(create=False) as conn:
            if conn is None:
                return None
            row = conn.execute("SELECT id FROM documents WHERE name = ?", (name,)).fetchone()
        if row is None or (scope is not None and row[0] not in set(scope)):
            return None
        return str(row[0])

    def names_like(self, ids: Sequence[str] | None = None, limit: int = 1000) -> list[str]:
        """Return up to ``limit`` document names, newest first, for "did you mean" hints."""
        limit = _as_int(limit, "limit", 1, MAX_LIST_LIMIT)
        scope = _scope(ids)
        if scope is not None and not scope:
            return []
        with self._reading() as conn:
            if conn is None:
                return []
            if scope is None:
                rows = conn.execute(
                    f"SELECT name FROM documents {_ORDER} LIMIT ?",  # noqa: S608
                    (limit,),
                ).fetchall()
                return [r[0] for r in rows]
            keys = self._scoped_keys(conn, scope, None)
        return [k[2] for k in keys[:limit]]

    def get_tree(self, doc_id: object) -> list[dict] | None:
        """Return the stored tree, or None if the document does not exist."""
        doc_id = validate_doc_id(doc_id)
        with self._connect(create=False) as conn:
            if conn is None:
                return None
            row = conn.execute("SELECT tree FROM trees WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])  # type: ignore[no-any-return]
        except ValueError:
            raise GlosaError(
                f"The stored tree of {doc_id} is corrupt", code="STORE_ERROR"
            ) from None

    def page_count(self, doc_id: object) -> int | None:
        """Return the number of stored pages, or None if the document does not exist."""
        doc_id = validate_doc_id(doc_id)
        with self._connect(create=False) as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT page_count FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
        return None if row is None else int(row[0])

    def get_pages(self, doc_id: object, pages: Iterable[int]) -> list[tuple[int, str]]:
        """Return ``[(page, text), ...]`` for the requested 1-based pages, sorted.

        Duplicates are collapsed; pages that do not exist (or a missing document)
        are omitted. Only the requested rows are read (primary-key lookups in
        chunks of at most 500 pages).

        Raises:
            InvalidInputError: a bad id, a non-iterable, or a non-integer page.
        """
        doc_id = validate_doc_id(doc_id)
        if isinstance(pages, int) and not isinstance(pages, bool):
            pages = (pages,)
        elif isinstance(pages, (str, bytes, bytearray, memoryview)) or not isinstance(
            pages, Iterable
        ):
            raise InvalidInputError("pages must be an iterable of page numbers")
        with self._reading() as conn:
            if conn is None:
                return []
            row = conn.execute(
                "SELECT page_count FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is None:
                return []
            count = int(row[0])
            if isinstance(pages, range):  # O(1): never walk numbers past the last page
                pages = _clip_range(pages, count)
            # Validate every item, but keep only existing pages: memory stays
            # bounded by the page count whatever the caller passes.
            wanted_set: set[int] = set()
            for p in pages:
                number = _as_int(p, "page")
                if 1 <= number <= count:
                    wanted_set.add(number)
            wanted = sorted(wanted_set)
            del wanted_set
            out: list[tuple[int, str]] = []
            for chunk in _chunks(wanted, _IN_CHUNK):
                out.extend(
                    conn.execute(
                        "SELECT page, text FROM pages WHERE doc_id = ? "  # noqa: S608
                        f"AND page IN ({_qmarks(len(chunk))}) ORDER BY page",
                        (doc_id, *chunk),
                    )
                )
        return out

    def iter_page_range(self, doc_id: object, start: int, end: int) -> Iterator[tuple[int, str]]:
        """Yield ``(page, text)`` for the existing pages in ``start..end`` (inclusive), in order.

        Arguments are validated immediately. Rows are fetched lazily in batches of
        16 pages; no connection or transaction is held between batches (each batch
        uses the consuming thread's session connection, or a fresh one), so the
        iterator may be consumed from any thread, at any pace, or abandoned.
        """
        doc_id = validate_doc_id(doc_id)
        lo = max(1, _as_int(start, "start"))
        hi = min(_as_int(end, "end"), _INT64_MAX)
        return self._iter_range(doc_id, lo, hi)

    def session(self) -> AbstractContextManager[DocStore]:
        """Reuse one connection for every call this thread makes inside the block.

        Opening a connection costs about 1-2 ms (more on Windows, where WAL side
        files are created and removed each time), so wrap a burst of calls (node
        texts for a whole tree, a chat tool loop) in ``with store.session():``.
        Sessions nest; other threads are unaffected; the connection is opened
        lazily, holds no transaction between calls, and is closed when the
        outermost block exits.
        """
        return _Session(self)

    def close(self) -> None:
        """Close the calling thread's session connection, if any. Idempotent; the
        store stays usable (calls outside a session hold no connection)."""
        self._drop_session_conn()

    def __enter__(self) -> DocStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ internals

    def _reclaim_space(self) -> None:
        """Return free pages to the file system (auto_vacuum=INCREMENTAL); best effort.

        ``executescript`` steps the pragma to completion on every Python version
        (sqlite3 before 3.12 stops a column-less statement after its first step,
        which frees a single page). It runs in its own transaction, after the
        delete has committed, so a failure here never undoes the delete. It does
        not wait for the write lock: if another writer holds it, the free pages
        simply stay on the free list (new pages reuse them).
        """
        try:
            with self._connect(create=False) as conn:
                if conn is None:
                    return
                conn.execute("PRAGMA busy_timeout = 0")
                try:
                    conn.executescript("PRAGMA incremental_vacuum;")
                finally:
                    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        except GlosaError as exc:
            log.debug("glosa store: incremental vacuum skipped (%s)", exc)

    def _iter_range(self, doc_id: str, lo: int, hi: int) -> Iterator[tuple[int, str]]:
        nxt = lo
        while nxt <= hi:
            with self._connect(create=False) as conn:
                if conn is None:
                    return
                rows = conn.execute(
                    "SELECT page, text FROM pages WHERE doc_id = ? AND page BETWEEN ? AND ? "
                    "ORDER BY page LIMIT ?",
                    (doc_id, nxt, hi, _RANGE_BATCH),
                ).fetchall()
            if not rows:
                return
            full = len(rows) == _RANGE_BATCH
            nxt = rows[-1][0] + 1
            rows.reverse()
            while rows:  # pop so each page is released as soon as it is consumed
                yield rows.pop()
            if not full:
                return

    @staticmethod
    def _scoped_keys(
        conn: sqlite3.Connection, scope: list[str], name: str | None
    ) -> list[tuple[str, str, str]]:
        """``(created_at, id, name)`` of the scoped documents, newest first, then by id."""
        keys: list[tuple[str, str, str]] = []
        extra = " AND name = ?" if name is not None else ""
        for chunk in _chunks(scope, _IN_CHUNK):
            params = (*chunk, name) if name is not None else tuple(chunk)
            keys.extend(
                conn.execute(
                    "SELECT created_at, id, name FROM documents "  # noqa: S608
                    f"WHERE id IN ({_qmarks(len(chunk))}){extra}",
                    params,
                )
            )
        keys.sort(key=operator.itemgetter(1))
        keys.sort(key=operator.itemgetter(0), reverse=True)  # stable: ties stay by id
        return keys

    @staticmethod
    def _unique_name(conn: sqlite3.Connection, name: str) -> str:
        candidates = list(
            dict.fromkeys(
                [name]
                + [truncate_filename(name, suffix=f"_{i}") for i in range(1, MAX_NAME_SUFFIX + 1)]
            )
        )
        taken: set[str] = set()
        for chunk in _chunks(candidates, _IN_CHUNK):
            taken.update(
                r[0]
                for r in conn.execute(
                    f"SELECT name FROM documents WHERE name IN ({_qmarks(len(chunk))})",  # noqa: S608
                    tuple(chunk),
                )
            )
        for candidate in candidates:
            if candidate not in taken:
                return candidate
        raise GlosaError(
            "Too many documents with similar names", status_code=409, code="NAME_CONFLICT"
        )

    def _error(self, exc: sqlite3.Error) -> GlosaError:
        msg = str(exc) or type(exc).__name__
        low = msg.lower()
        if _is_busy(exc):
            text = (
                f"The document store at {self._root} is busy (another writer holds the lock): {msg}"
            )
        elif "not a database" in low or "malformed" in low or "encrypted" in low:
            text = (
                f"The document store file {self._db_path} is corrupt or not a glosa database: {msg}"
            )
        else:
            text = f"Document store error ({self._db_path}): {msg}"
        return GlosaError(text, code="STORE_ERROR")

    def _open(self) -> _Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=_BUSY_TIMEOUT_MS / 1000,
            isolation_level=None,
            cached_statements=16,
            factory=_Connection,
            check_same_thread=False,  # a fork closes idle session connections, see _ForkGate
        )
        try:
            _FORK_GATE.pin(conn)
            for pragma in _CONNECTION_PRAGMAS:
                conn.execute(pragma)
        except BaseException:
            conn.close()
            raise
        return conn

    def _pin(self) -> _Pin | None:
        """What the calling thread's sessions share; None outside a session."""
        ref: weakref.ref[_Pin] | None = getattr(self._local, "pin", None)
        return None if ref is None else ref()

    def _drop_session_conn(self, only: _Connection | None = None) -> None:
        """Close the calling thread's session connection (if it is ``only``, when given)."""
        pin = self._pin()
        if pin is not None and (only is None or pin.conn is only):
            _close_pinned(pin)

    @contextmanager
    def _connect(self, *, create: bool) -> Iterator[sqlite3.Connection | None]:
        call = _FORK_GATE.enter()
        try:
            with self._connection(create=create) as conn:
                yield conn
        finally:
            del call

    @contextmanager
    def _connection(self, *, create: bool) -> Iterator[sqlite3.Connection | None]:
        """A connection for one call, or None when the store does not exist and ``create`` is False.

        Outside a session the connection is closed afterwards; inside one it is
        kept for the thread's next call. sqlite3 errors are re-raised as
        :class:`GlosaError`.
        """
        if not self._ensure(create=create):
            yield None
            return
        pin = self._pin()
        conn: _Connection | None = None
        if pin is not None and pin.conn is not None:
            if pin.pid != _FORK_GATE.pid or pin.conn.closed_for_fork:
                _close_pinned(pin)
            elif pin.conn.in_transaction:
                pin = None  # a call inside another one, as from a signal handler
            elif pin.gen != self._gen:
                _close_pinned(pin)  # the database file was re-created
            else:
                conn = pin.conn
        pinned = pin is not None
        if conn is None:
            try:
                conn = self._open()
            except sqlite3.Error as exc:
                self._ready = False
                raise self._error(exc) from exc
        # A signal handler can raise at any call. So none before ``try``: see _close_pinned.
        failed = False
        if pin is not None:
            pin.pid, pin.gen, pin.conn = _FORK_GATE.pid, self._gen, conn
        try:
            del pin  # the sessions decide how long it lives
            yield conn
        except sqlite3.Error as exc:
            failed = True
            if "no such table" in str(exc) or "no such column" in str(exc):
                self._ready = False  # the file was replaced; re-initialize on the next call
            raise self._error(exc) from exc
        except GeneratorExit:  # left over from an interrupted call: a later one may use it now
            raise
        except BaseException:
            failed = True
            raise
        finally:
            if not pinned:
                call = None
                try:  # this may run with an interrupted call's traceback, after that call's end
                    call = _FORK_GATE.enter(closing=True)
                finally:
                    conn.close()
                    del call
            elif failed:
                self._drop_session_conn(conn)  # start the next call on a fresh connection

    @contextmanager
    def _reading(self) -> Iterator[sqlite3.Connection | None]:
        """A connection inside a read transaction (one consistent snapshot)."""
        with self._connect(create=False) as conn:
            if conn is None:
                yield None
                return
            conn.execute("BEGIN")
            try:
                yield conn
            finally:
                _rollback(conn)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """A connection inside a ``BEGIN IMMEDIATE`` transaction, committed on success."""
        with self._connect(create=True) as conn:
            assert conn is not None  # create=True never yields None
            self._begin_immediate(conn)
            try:
                yield conn
            except BaseException:
                _rollback(conn)
                raise
            conn.execute("COMMIT")

    def _begin_immediate(self, conn: sqlite3.Connection) -> None:
        deadline = time.monotonic() + self._lock_timeout
        while True:
            try:
                conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as exc:
                if not _is_busy(exc) or time.monotonic() >= deadline:
                    raise
                log.debug("glosa store: write lock busy, retrying")
                time.sleep(random.uniform(0.02, 0.1))

    def _ensure(self, *, create: bool) -> bool:
        """Make sure the database exists and has the current schema.

        Returns False (and does nothing) when the database file does not exist
        and ``create`` is False.
        """
        if self._ready:
            if _exists(self._db_path):
                return True
            self._ready = False  # the file vanished: start over
        with self._init_lock:
            if self._ready:
                return True
            if not _exists(self._db_path):
                if not create:
                    return False
                self._create_files()
            self._init_schema()
            if not self._ready:  # else a signal handler's call did it meanwhile
                self._gen += 1
                self._ready = True
            return True

    def _create_files(self) -> None:
        root = self._root
        try:
            if not os.path.isdir(root):
                os.makedirs(root, mode=0o700, exist_ok=True)
                if _POSIX:
                    os.chmod(root, 0o700)  # makedirs' mode is filtered by the umask
            fd = os.open(self._db_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if not os.path.isdir(root):
                raise GlosaError(
                    f"The storage path {root} exists and is not a directory", code="STORE_ERROR"
                ) from None
            return  # another thread or process created the database first
        except OSError as exc:
            if is_foreign(exc):
                raise
            raise GlosaError(
                f"Cannot create the document store at {root}: {exc.strerror or exc}",
                code="STORE_ERROR",
            ) from exc
        os.close(fd)
        if _POSIX:
            os.chmod(self._db_path, 0o600)
        log.debug("glosa store: created %s", self._db_path)

    def _init_schema(self) -> None:
        # Never open the file other than through SQLite: on POSIX, closing it drops the locks that
        # the process's other connections hold, and another process then deletes their WAL.
        try:
            conn = self._open()
        except sqlite3.Error as exc:
            raise self._error(exc) from exc
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._create_schema(conn)
                version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise GlosaError(
                    f"{self._db_path} was written by a newer glosa (schema version {version}; "
                    f"this version supports {SCHEMA_VERSION}). Upgrade glosa to open it.",
                    code="STORE_VERSION",
                )
            app_id = conn.execute("PRAGMA application_id").fetchone()[0]
            if version != SCHEMA_VERSION or app_id != APPLICATION_ID:
                raise GlosaError(f"{self._db_path} is not a glosa database", code="STORE_ERROR")
            self._has_info = False  # looked up when needed
            self._enable_wal(conn)
        except sqlite3.Error as exc:
            raise self._error(exc) from exc
        finally:
            conn.close()

    def _info_column(self, conn: sqlite3.Connection) -> str:
        """``info``, or NULL while the library, created by glosa 0.2.0, lacks that column.

        The next document stored adds it; reading never writes. The schema version stays
        1: the column is nullable and 0.2.0 names every column it reads or writes, so both
        versions can use the same library.
        """
        if not self._has_info:
            query = "SELECT 1 FROM pragma_table_info('documents') WHERE name = 'info'"
            if not conn.execute(query).fetchone():
                return "NULL"
            self._has_info = not conn.in_transaction  # not while it could be rolled back
        return "info"

    def _unclaimed(self, conn: sqlite3.Connection) -> bool:
        """True if the database is still empty (``user_version`` 0, no schema objects).

        Raises if it has ``user_version`` 0 but already holds tables: a foreign
        database. Run inside a transaction so both reads see one snapshot.
        """
        if conn.execute("PRAGMA user_version").fetchone()[0] != 0:
            return False  # another thread or process created the schema first
        if conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
            raise GlosaError(
                f"{self._db_path} is not a glosa database (it holds other tables)",
                code="STORE_ERROR",
            )
        return True

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        # Refuse a foreign database before any statement that could write to it:
        # on a file whose auto_vacuum is FULL, the auto_vacuum pragma below would
        # rewrite its header.
        conn.execute("BEGIN")
        try:
            unclaimed = self._unclaimed(conn)
        finally:
            _rollback(conn)
        if not unclaimed:
            return
        # auto_vacuum only takes effect when set before the first table exists,
        # and outside a transaction.
        conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self._begin_immediate(conn)
        created = False
        try:
            # Re-check under the write lock: another process may have won the race.
            if self._unclaimed(conn):
                for stmt in _SCHEMA:
                    conn.execute(stmt)
                conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                created = True
            conn.execute("COMMIT")
        except BaseException:
            _rollback(conn)
            raise
        if created:
            if _POSIX:
                try:
                    os.chmod(self._db_path, 0o600)
                except OSError as exc:
                    if is_foreign(exc):
                        raise
                    log.debug("glosa store: chmod failed", exc_info=True)
            log.debug("glosa store: initialized schema v%d in %s", SCHEMA_VERSION, self._db_path)

    @staticmethod
    def _enable_wal(conn: sqlite3.Connection) -> None:
        """Switch the file to WAL mode once (the setting persists in the file)."""
        mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        if mode == "wal":
            return
        try:
            mode = str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
        except sqlite3.OperationalError as exc:  # busy: another process is switching it
            log.debug("glosa store: could not enable WAL yet (%s)", exc)
            return
        if mode != "wal":
            log.debug("glosa store: WAL unavailable, journal mode is %s", mode)
