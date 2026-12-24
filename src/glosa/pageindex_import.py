"""Import a local pageindex library (``<storage_path>/docs/pi-*/``) into the glosa store.

Everything read here is untrusted: ids, sizes, JSON nesting, node types and page
ranges are checked before anything is stored, and one bad document never stops
the others. No model and no PDF is needed.
"""

from __future__ import annotations

import os
import re
import stat
from datetime import datetime, timezone
from typing import Any, cast

from .config import Limits
from .errors import GlosaError, InvalidInputError, NotFoundError, is_foreign
from .store import DocStore
from .text import sanitize_filename, scrub_surrogates

__all__ = ["glosa_id_for", "import_pageindex"]

_PI_ID = re.compile(r"pi-([0-9a-f]{32})")


def glosa_id_for(pageindex_id: str) -> str:
    """The glosa id of an imported pageindex document: ``pi-<hex>`` becomes ``gl-<hex>``."""
    match = _PI_ID.fullmatch(pageindex_id) if isinstance(pageindex_id, str) else None
    if match is None:
        raise InvalidInputError("not a pageindex local document id ('pi-' and 32 hex digits)")
    return "gl-" + match[1]


def _open_at_once(path: str, flags: int) -> int:
    """For ``open``: a named pipe is opened without waiting for a writer."""
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _read(path: str, limits: Limits) -> Any:
    from .llm.json import loads_bounded

    name = os.path.basename(path)
    try:
        with open(path, "rb", opener=_open_at_once) as fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise InvalidInputError(f"{name} is not a regular file")
            # read(n) allocates n bytes up front, so never ask for the cap itself.
            data = fh.read(min(info.st_size, limits.max_file_bytes) + 1)
    except OSError as exc:
        if is_foreign(exc):
            raise
        raise InvalidInputError(f"cannot read {name} ({type(exc).__name__})") from None
    if len(data) > limits.max_file_bytes:
        raise InvalidInputError(f"{name} is larger than {limits.max_file_bytes} bytes")
    try:
        return loads_bounded(data)
    except (ValueError, RecursionError):
        raise InvalidInputError(f"{name} is not valid JSON") from None


def _pages(value: Any, limits: Limits) -> tuple[list[str], list[int]]:
    if not isinstance(value, list) or not value:
        raise InvalidInputError("pages.json holds no pages")
    if len(value) > limits.max_pages:
        raise InvalidInputError(f"more than {limits.max_pages} pages")
    texts: list[str] = []
    cut: list[int] = []
    total = 0
    for number, page in enumerate(value, 1):
        text = page.get("markdown") if isinstance(page, dict) else None
        if not isinstance(text, str) or page.get("page_index") != number:
            raise InvalidInputError(f"pages.json: entry {number} is not page {number}")
        if len(text) > limits.max_page_chars:
            cut.append(number)
        text = scrub_surrogates(text[: limits.max_page_chars])
        total += len(text)
        if total > limits.max_total_chars:
            raise InvalidInputError(f"more than {limits.max_total_chars} characters")
        texts.append(text)
    return texts, cut


def _tree(value: Any, page_count: int, limits: Limits) -> list[dict[str, Any]]:
    from .flash.api import clean_titles
    from .tree import (
        check_page_bounds,
        cover_subtree_ranges,
        iter_nodes,
        structure_for_output,
        write_node_id,
    )

    if not isinstance(value, list) or not value:
        raise InvalidInputError("tree.json holds no nodes")
    for node in iter_nodes(value):  # also checks node types and nesting
        for key in ("title", "summary"):
            if node.get(key) is not None and not isinstance(node[key], str):
                raise InvalidInputError(f"tree.json: a node's {key} is not text")
        items = node.get("key_items")
        if items is not None and not (
            isinstance(items, list) and all(isinstance(i, str) for i in items)
        ):
            raise InvalidInputError("tree.json: a node's key_items is not a list of texts")
    check_page_bounds(value, page_count)
    cover_subtree_ranges(value)
    clean_titles(value, limits.max_title_chars)
    write_node_id(value)
    return structure_for_output(value, summary=True)


def _created_at(value: Any) -> str:
    """pageindex's naive UTC time in glosa's form (``...:SS.mmmZ``), so listings sort together."""
    try:
        when = datetime.fromisoformat(value)
        when = (
            when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
        )
    except (TypeError, ValueError, OverflowError):
        raise InvalidInputError("doc.json: createdAt is not an ISO time") from None
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _has_record(folder: str) -> bool:
    try:
        os.stat(os.path.join(folder, "doc.json"))
    except FileNotFoundError:  # being written or deleted, or not a document
        return False
    except OSError as exc:
        if is_foreign(exc):
            raise
    return True  # also one that may not be looked at: it is reported as failed


def _is_record(value: Any, source_id: str) -> bool:
    """pageindex's own conditions for a usable record."""
    if not isinstance(value, dict) or value.get("id") != source_id:
        return False
    pages = value.get("pageNum")
    return (
        all(isinstance(value.get(key), str) for key in ("name", "status", "createdAt"))
        and all(isinstance(value.get(k), (str, type(None))) for k in ("description", "folderId", "mode"))
        and isinstance(value.get("metadata"), (dict, type(None)))
        and type(pages) is int
        and pages >= 0
    )


def _record(folder: str, source_id: str, limits: Limits) -> dict[str, Any]:
    """doc.json, or when that holds no record, the copy in manifest.json, as pageindex does."""
    error = InvalidInputError("doc.json does not describe this document")
    try:
        record = _read(os.path.join(folder, "doc.json"), limits)
        if _is_record(record, source_id):
            return cast("dict[str, Any]", record)
    except InvalidInputError as exc:
        error = exc
    try:
        root = os.path.dirname(os.path.dirname(folder))  # not "..", which leaves a linked folder
        record = _read(os.path.join(root, "manifest.json"), limits)["docs"][source_id]
        if _is_record(record, source_id):
            return cast("dict[str, Any]", record)
    except (InvalidInputError, KeyError, TypeError):
        pass
    raise error


def _import_one(folder: str, source_id: str, store: DocStore, limits: Limits) -> tuple[str, str]:
    from .indexer import validate_metadata

    doc_id = glosa_id_for(source_id)
    meta = _record(folder, source_id, limits)
    if meta.get("status") != "completed":
        raise InvalidInputError("the document was not indexed completely")
    pages, cut = _pages(_read(os.path.join(folder, "pages.json"), limits), limits)
    if meta.get("pageNum") != len(pages):
        raise InvalidInputError(f"doc.json counts other pages than pages.json ({len(pages)})")
    return store.add_document(
        name=sanitize_filename(meta["name"]),
        pages=pages,
        tree=_tree(_read(os.path.join(folder, "tree.json"), limits), len(pages), limits),
        description=meta.get("description") or None,
        mode="flash" if meta.get("mode") == "flash" else "standard",
        toc_source="pageindex",
        metadata=validate_metadata(meta.get("metadata"), limits),
        doc_id=doc_id,
        created_at=_created_at(meta.get("createdAt")),
        info={
            "indexed_by": "pageindex",
            "truncated_pages": cut,
            "empty_pages": [n for n, text in enumerate(pages, 1) if not text.strip()],
        },
    )


def import_pageindex(
    source: str | os.PathLike[str], *, store: DocStore, limits: Limits
) -> dict[str, Any]:
    """See :meth:`glosa.GlosaClient.import_pageindex`."""
    try:
        root = os.path.abspath(os.path.expanduser(os.fspath(source)))
        with os.scandir(os.path.join(root, "docs")) as entries:
            ids = sorted(
                e.name
                for e in entries
                if e.is_dir() and _has_record(e.path)
            )
    except (OSError, TypeError, ValueError) as exc:
        if is_foreign(exc):
            raise
        raise NotFoundError(
            "no pageindex library there (expected a folder with a docs/ folder in it)"
        ) from None
    imported: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    for source_id in ids:
        try:
            doc_id = glosa_id_for(source_id)
            if store.page_count(doc_id) is not None:
                skipped.append({"source_id": source_id, "doc_id": doc_id})
                continue
            _, name = _import_one(os.path.join(root, "docs", source_id), source_id, store, limits)
        except GlosaError as exc:
            if exc.code in ("STORE_ERROR", "STORE_VERSION"):
                if store.page_count(doc_id) is None:
                    raise  # the target store is unusable: not this document's fault
                skipped.append({"source_id": source_id, "doc_id": doc_id})  # another import was faster
                continue
            failed.append({"source_id": source_id, "error": str(exc)})
        else:
            imported.append({"source_id": source_id, "doc_id": doc_id, "name": name})
    return {"imported": imported, "skipped": skipped, "failed": failed}
