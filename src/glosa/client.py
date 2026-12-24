# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""The glosa client: index PDFs, read the library, chat over documents.

Constructing a :class:`GlosaClient` is cheap: it validates the configuration
and imports nothing heavy. SQLite opens on the first library call, httpx on
the first model call, and PDFium plus the flash engine on the first
:meth:`~GlosaClient.submit_document`.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload
from urllib.parse import urlsplit

from .config import MIN_CONTEXT_CHARS, Backend, ChatConfig, IndexConfig, Limits
from .errors import ConfigError, InvalidInputError, NotFoundError

if TYPE_CHECKING:  # pragma: no cover
    from .chat import AttrDict, ChatStream, ChunkStream
    from .llm.http import LLMClient
    from .store import DocStore
    from .tools import ToolRunner

__all__ = ["CHAT_HEADER", "GlosaClient"]

#: First paragraph of the chat system prompt.
CHAT_HEADER = (
    "You are glosa, a document-focused assistant. Be concise, never use emojis, "
    "and do not expose tool names."
)

_MAX_SCOPE = 10_000  # most document ids one call may name
_MAX_INSTRUCTIONS_CHARS = 100_000
_MAX_CALL_CLIENTS = 4  # per-call backends kept warm
_TEXT_CACHE_PAGES = 32  # pages get_tree(include_text=True) keeps around


def _safe_url(url: str) -> str:
    """``scheme://host[:port]/path`` without query, fragment or credentials."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "<invalid>"
    return f"{parts.scheme}://{host}{port}{parts.path}"


def _instructions(value: Any, what: str = "instructions") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidInputError(f"{what} must be a string")
    value = value.strip()
    if len(value) > _MAX_INSTRUCTIONS_CHARS:
        raise InvalidInputError(f"{what} is longer than {_MAX_INSTRUCTIONS_CHARS} characters")
    return value or None


def _scope(doc_id: Any) -> tuple[str, ...] | None:
    """None, or the validated, de-duplicated ids of ``doc_id`` (an id or a list of ids)."""
    if doc_id is None:
        return None
    from .store import validate_doc_id

    if isinstance(doc_id, str):
        ids: Sequence[Any] = (doc_id,)
    elif isinstance(doc_id, (list, tuple)):
        ids = doc_id
    else:
        raise InvalidInputError("doc_id must be a document id or a list of ids")
    if not ids:
        raise InvalidInputError(
            "doc_id is empty: pass one or more document ids, or None for the whole library"
        )
    if len(ids) > _MAX_SCOPE:
        raise InvalidInputError(f"doc_id names more than {_MAX_SCOPE} documents")
    return tuple(dict.fromkeys(validate_doc_id(i) for i in ids))


def _citation_rules(citations: Any) -> str | None:
    from .tools import citation_prompt

    if citations is None or citations is False:
        return None
    if citations is True:
        return citation_prompt("xml")
    if isinstance(citations, str):
        return citation_prompt(citations)
    raise InvalidInputError("citations must be True, False, 'xml' or 'markdown'")


class _PageCache:
    """Reads page ranges for node texts with few queries and bounded memory."""

    __slots__ = ("_cache", "_doc_id", "_store")

    def __init__(self, store: DocStore, doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id
        self._cache: OrderedDict[int, str] = OrderedDict()

    def text(self, start: int, end: int) -> str:
        from .tree import join_texts

        missing = [p for p in range(start, end + 1) if p not in self._cache]
        fetched = dict(self._store.get_pages(self._doc_id, missing)) if missing else {}
        parts: list[str] = []
        for page in range(start, end + 1):
            text = self._cache.get(page)
            if text is None:
                text = fetched.get(page, "")
            parts.append(text)
            self._cache[page] = text
            self._cache.move_to_end(page)
        while len(self._cache) > _TEXT_CACHE_PAGES:
            self._cache.popitem(last=False)
        return join_texts(parts)


#: The lock of every client. Not the clients: a subclass may define ``__eq__``, and has no hash
#: then. Not a WeakSet: Python drops what a signal handler raises inside its callback.
_LOCKS: set[weakref.ref[Any]] = set()


def _after_fork_in_child() -> None:
    # Another thread may have held a lock at the fork: it would stay locked for good.
    for ref in list(_LOCKS):
        lock = ref()
        if lock is not None:
            lock._at_fork_reinit()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class GlosaClient:
    """Index PDFs into a local library and chat with an OpenAI-compatible model about them.

    Args:
        index: indexing settings, a dict with the keys ``model``,
            ``summary_model``, ``backend``, ``storage_path`` (default
            ``./.glosa``), ``summary_concurrency`` (16), ``summary_max_words``
            (150), ``summary_reasoning_effort``, ``use_embedded_toc`` (True),
            ``optimize`` (``"full"``, ``"merge"`` or ``"off"``) and the
            standard-mode knobs ``toc_check_page_num``,
            ``max_page_num_each_node`` and ``max_token_num_each_node``.
        chat: chat settings: ``model`` (falls back to the index model),
            ``backend`` (falls back to the index backend), ``max_turns`` (10),
            ``reasoning_effort``, ``temperature``, ``tool_char_budget``
            (95,000), ``max_context_chars``, ``prompt_cache_key``.
        instructions: text appended to the chat system prompt and to
            :meth:`agent_instructions`.
        limits: resource caps (a :class:`glosa.config.Limits` or a dict).

    A ``backend`` is ``{"base_url" (or "api_base"), "api_key", "headers",
    "timeout", "connect_timeout", "extra_body", "reasoning_effort"}``. Missing
    values fall back to ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``, and missing
    models to ``OPENAI_INDEX_MODEL`` / ``OPENAI_CHAT_MODEL``. Nothing else is
    read from the environment, and no ``.env`` file is ever loaded.

    The client is thread-safe and cheap to construct; :meth:`close` releases
    its connections (it stays usable). It is also a context manager.
    """

    def __init__(
        self,
        index: IndexConfig | Mapping[str, Any] | None = None,
        chat: ChatConfig | Mapping[str, Any] | None = None,
        *,
        instructions: str | None = None,
        limits: Limits | Mapping[str, Any] | None = None,
    ) -> None:
        self._index = IndexConfig.from_value(index)
        self._chat = ChatConfig.from_value(chat, index=self._index)
        self._limits = Limits.from_value(limits)
        self._instructions = _instructions(instructions)
        self._storage_path = os.path.abspath(os.path.expanduser(os.fspath(self._index.storage_path)))
        self._lock = threading.RLock()  # the thread that a time limit interrupted can go on
        _LOCKS.add(weakref.ref(self._lock, _LOCKS.discard))
        self._store: DocStore | None = None
        self._index_llm: LLMClient | None = None
        self._chat_llm: LLMClient | None = None
        self._call_llms: list[tuple[Backend, LLMClient]] = []

    # ------------------------------------------------------------------ properties

    @property
    def index_config(self) -> IndexConfig:
        """The validated indexing settings."""
        return self._index

    @property
    def chat_config(self) -> ChatConfig:
        """The validated chat settings."""
        return self._chat

    @property
    def limits(self) -> Limits:
        """The resource caps in force."""
        return self._limits

    @property
    def storage_path(self) -> str:
        """Absolute path of the library directory (the database is ``glosa.db`` in it)."""
        return self._storage_path

    @property
    def index_model(self) -> str | None:
        """Model that builds and refines trees (standard mode's outline)."""
        return self._index.model

    @property
    def summary_model(self) -> str | None:
        """Model that writes summaries and descriptions (defaults to the index model)."""
        return self._index.effective_summary_model

    @property
    def chat_model(self) -> str | None:
        """Model that answers in :meth:`chat`."""
        return self._chat.model

    @property
    def instructions(self) -> str | None:
        """Client-wide instructions added to the chat system prompt."""
        return self._instructions

    def __repr__(self) -> str:
        chat_backend = self._chat.backend or self._index.backend
        return (
            f"GlosaClient(storage_path={self._storage_path!r}, index_model={self._index.model!r}, "
            f"chat_model={self._chat.model!r}, base_url={_safe_url(self._index.backend.base_url)!r}, "
            f"chat_base_url={_safe_url(chat_backend.base_url)!r})"
        )

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Close the HTTP connection pools and this thread's store session.

        Idempotent; the client stays usable (connections reopen on demand).
        """
        with self._lock:
            clients = [c for c in (self._index_llm, self._chat_llm) if c is not None]
            clients += [c for _, c in self._call_llms]
            self._index_llm = self._chat_llm = None
            self._call_llms = []
            store = self._store
        for client in clients:
            client.close()
        if store is not None:
            store.close()

    def __enter__(self) -> GlosaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ lazy parts

    def _get_store(self) -> DocStore:
        store = self._store
        if store is None:
            with self._lock:
                store = self._store
                if store is None:
                    from .store import DocStore

                    store = self._store = DocStore(self._storage_path)
        return store

    def _get_index_llm(self) -> LLMClient:
        llm = self._index_llm
        if llm is None:
            with self._lock:
                llm = self._index_llm
                if llm is None:
                    from .llm.http import LLMClient

                    llm = self._index_llm = LLMClient(
                        self._index.backend, lane="index", limits=self._limits
                    )
        return llm

    def _get_chat_llm(self, backend: Backend | Mapping[str, Any] | None = None) -> LLMClient:
        base = self._chat.backend or self._index.backend
        if backend is None:
            llm = self._chat_llm
            if llm is None:
                with self._lock:
                    llm = self._chat_llm
                    if llm is None:
                        from .llm.http import LLMClient

                        llm = self._chat_llm = LLMClient(base, lane="chat", limits=self._limits)
            return llm
        # A per-call backend: its keys win over the chat backend's.
        merged = Backend.from_value(backend, fallback=base, use_env=False)
        with self._lock:
            for known, client in self._call_llms:
                if known == merged:
                    return client
            from .llm.http import LLMClient

            client = LLMClient(merged, lane="chat", limits=self._limits)
            self._call_llms.append((merged, client))
            if len(self._call_llms) > _MAX_CALL_CLIENTS:
                # Dropped, not closed: a stream may still be reading through it.
                self._call_llms.pop(0)
            return client

    def _runner(
        self, doc_id: Any = None, *, include_management: bool = False
    ) -> ToolRunner:
        from .tools import ToolRunner

        return ToolRunner(
            self._get_store(),
            scope=_scope(doc_id),
            include_management=include_management,
            char_budget=self._chat.tool_char_budget,
        )

    def _resolver(self, doc_id: Any) -> Callable[[str], str | None]:
        store = self._get_store()
        scope = _scope(doc_id)

        def resolve(name: str) -> str | None:
            return store.find_id_by_name(name, ids=scope)

        return resolve

    # ------------------------------------------------------------------ indexing

    def submit_document(
        self,
        file_path: str | os.PathLike[str],
        mode: str | None = "flash",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Index a PDF and add it to the library; returns ``{"doc_id", "name", "usage"}``
        and the page report of :meth:`get_document` (``empty_pages`` and so on).

        ``mode="flash"`` (default) reads the outline from the PDF's layout and
        bookmarks, then refines it and writes summaries with the model;
        ``mode="standard"`` builds the outline with the model from the page
        text (many more model calls). ``metadata`` is an optional JSON-able
        dict stored with the document (size and depth are capped by
        ``limits``). Indexing is synchronous.

        The document's name is its sanitized file name; if the library
        already holds that name, ``_1``.. ``_99`` is added and a
        ``UserWarning`` says so. ``usage`` sums the tokens of every model call.

        Raises:
            NotFoundError: the file does not exist.
            InvalidInputError: bad arguments (not a ``.pdf`` name, bad metadata).
            ConfigError: no index model is configured.
            DocumentRejected: the PDF is not usable (not a PDF, encrypted,
                too large, too many pages, no text layer, no structure).
            LLMError: the model server failed for good (``usage`` attached).
        """
        from .indexer import submit_document

        return submit_document(
            file_path,
            mode=mode,
            metadata=metadata,
            store=self._get_store(),
            llm=self._get_index_llm(),
            cfg=self._index,
            limits=self._limits,
            stacklevel=3,
        )

    def import_pageindex(self, storage_path: str | os.PathLike[str]) -> dict[str, Any]:
        """Copy the documents of a local pageindex library (its ``storage_path``) into this one.

        Needs neither the PDFs nor a model: trees, summaries, page texts, names,
        metadata and creation times are kept as they are (pages longer than
        ``limits.max_page_chars`` are cut and listed in the document's
        ``truncated_pages``). ``pi-<hex>`` becomes
        ``gl-<hex>``, so stored ids can be translated without a table, and a
        second run skips what is already here. The pageindex folder is only read.

        Returns ``{"imported": [{"source_id", "doc_id", "name"}], "skipped":
        [{"source_id", "doc_id"}], "failed": [{"source_id", "error"}]}``.

        Raises:
            NotFoundError: ``storage_path`` holds no pageindex library.
        """
        from .pageindex_import import import_pageindex

        return import_pageindex(storage_path, store=self._get_store(), limits=self._limits)

    # ------------------------------------------------------------------ library

    def list_documents(
        self, limit: int = 50, offset: int = 0, name: str | None = None
    ) -> dict[str, Any]:
        """The library, newest first: ``{"documents", "total", "limit", "offset"}``.

        Each document is ``{"id", "name", "description", "created_at",
        "page_count", "mode", "toc_source", "metadata"}``. ``limit`` is
        1..10000; ``name`` keeps only the document with exactly that name.
        ``total`` counts every match, ignoring ``limit`` and ``offset``.
        """
        documents, total = self._get_store().list_documents(limit=limit, offset=offset, name=name)
        return {"documents": documents, "total": total, "limit": limit, "offset": offset}

    def get_document(self, doc_id: str) -> dict[str, Any]:
        """One document's record (the keys of :meth:`list_documents` entries).

        Raises:
            InvalidInputError: a malformed id.
            NotFoundError: no such document.
        """
        doc = self._get_store().get_document(doc_id)
        if doc is None:
            raise NotFoundError(f"Document not found: {doc_id}")
        return doc

    def get_document_id(self, name: str) -> str:
        """The id of the document called exactly ``name``.

        A path such as ``"data/report.pdf"`` matches by its file name.

        Raises:
            NotFoundError: no document has that name.
        """
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("name must be a non-empty string")
        store = self._get_store()
        with store.session():
            found = store.find_id_by_name(name)
            if found is None:
                base = name.replace("\\", "/").rsplit("/", 1)[-1]
                if base and base != name:
                    found = store.find_id_by_name(base)
        if found is None:
            shown = name if len(name) <= 120 else name[:117] + "..."
            raise NotFoundError(f"No document named {shown!r}")
        return found

    def delete_document(self, doc_id: str, *, missing_ok: bool = False) -> bool:
        """Delete a document with its pages and tree; returns True.

        Raises:
            InvalidInputError: a malformed id.
            NotFoundError: no such document (unless ``missing_ok``, which
                returns False instead).
        """
        deleted = self._get_store().delete_document(doc_id)
        if not deleted and not missing_ok:
            raise NotFoundError(f"Document not found: {doc_id}")
        return deleted

    def get_tree(
        self, doc_id: str, node_summary: bool = False, include_text: bool = False
    ) -> list[dict[str, Any]]:
        """The document's tree as a list of nodes.

        Nodes are ``{"title", "node_id", "start_index", "end_index",
        "key_items"?, "summary"?, "text"?, "nodes"?}`` (pages 1-based and
        inclusive; a parent covers its subtree). ``node_summary`` adds the
        summaries; ``include_text`` adds each node's OWN text (its pages up to
        its first child), reading only the pages that are needed.

        Raises:
            NotFoundError: no such document.
        """
        from .tree import own_pages, structure_for_output

        store = self._get_store()
        with store.session():
            tree = store.get_tree(doc_id)
            if tree is None:
                raise NotFoundError(f"Document not found: {doc_id}")
            text_for: Callable[[dict[str, Any]], str] | None = None
            if include_text:
                pages = _PageCache(store, doc_id)

                def text_for(node: dict[str, Any]) -> str:
                    span = own_pages(node)
                    return pages.text(span[0], span[1]) if span else ""

            return structure_for_output(tree, summary=bool(node_summary), text_for=text_for)

    def get_document_structure(self, doc_id: str) -> list[dict[str, Any]]:
        """The tree with summaries and without text: ``get_tree(doc_id, node_summary=True)``."""
        return self.get_tree(doc_id, node_summary=True, include_text=False)

    @overload
    def get_outline(self, doc_id: str, format: Literal["text"] = "text", flat: bool = False) -> str: ...

    @overload
    def get_outline(
        self, doc_id: str, format: Literal["json"], flat: bool = False
    ) -> list[dict[str, Any]]: ...

    @overload
    def get_outline(
        self, doc_id: str, format: str = "text", flat: bool = False
    ) -> str | list[dict[str, Any]]: ...

    def get_outline(
        self, doc_id: str, format: str = "text", flat: bool = False
    ) -> str | list[dict[str, Any]]:
        """The document's headings, compact enough for a prompt.

        ``format="text"`` gives one ``"<title> p.N"`` line per heading,
        indented 4 spaces per level; with ``flat=True``, one ``"p.N A|B"`` line
        per page. ``format="json"`` gives ``[{"title", "level", "page"}]`` in
        document order, or ``[{"title", "page"}]`` with ``flat=True``.

        Raises:
            InvalidInputError: an unknown format.
            NotFoundError: no such document.
        """
        from .tree import outline_headings, outline_text

        if format not in ("text", "json"):
            raise InvalidInputError("format must be 'text' or 'json'")
        if not isinstance(flat, bool):
            raise InvalidInputError("flat must be a bool")
        tree = self._get_store().get_tree(doc_id)
        if tree is None:
            raise NotFoundError(f"Document not found: {doc_id}")
        headings = outline_headings(tree)
        if format == "text":
            return outline_text(headings, flat=flat)
        if flat:
            return [{"title": h["title"], "page": h["page"]} for h in headings]
        return headings

    def get_page_content(
        self, doc_id: str, pages: str | int | tuple[int, int] | Sequence[int]
    ) -> list[dict[str, Any]]:
        """The text of the requested pages: ``[{"page", "text"}]`` in page order.

        ``pages`` is a spec such as ``"1-3,7"``, a page number, a
        ``(first, last)`` tuple or a list of page numbers (at most 10,000
        pages). Pages past the end of the document are left out.

        Raises:
            InvalidInputError: a malformed spec.
            NotFoundError: no such document.
        """
        from .tools import parse_page_spec

        wanted = parse_page_spec(pages)
        store = self._get_store()
        with store.session():
            if store.page_count(doc_id) is None:
                raise NotFoundError(f"Document not found: {doc_id}")
            rows = store.get_pages(doc_id, wanted)
        return [{"page": page, "text": text} for page, text in rows]

    # ------------------------------------------------------------------ chat

    @overload
    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: Literal[False] = False,
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: None = None,
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> str: ...

    @overload
    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: Literal[True],
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: None = None,
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> ChatStream: ...

    @overload
    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: Literal[False] = False,
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: Literal["chat_completions"],
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> AttrDict: ...

    @overload
    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: Literal[True],
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: Literal["chat_completions"],
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> ChunkStream: ...

    @overload
    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: bool = False,
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: str | None = None,
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> str | ChatStream | AttrDict | ChunkStream: ...

    def chat(
        self,
        messages: str | list[dict[str, Any]],
        *,
        doc_id: str | list[str] | None = None,
        stream: bool = False,
        citations: bool | str = False,
        instructions: str | None = None,
        protocol: str | None = None,
        show_process: bool | Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        backend: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_context_chars: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> str | ChatStream | AttrDict | ChunkStream:
        """Answer a question about the library with the chat model and the document tools.

        Args:
            messages: the question, or an OpenAI-style message list (earlier
                turns, including the ``messages`` a previous
                ``protocol="chat_completions"`` call returned).
            doc_id: a document id or a list of ids to work within; the tools
                then cannot see other documents. None means the whole library.
            stream: return a :class:`~glosa.ChatStream` (iterate it for text,
                or its ``.events`` for typed events).
            citations: ``True`` (or ``"xml"``) asks for
                ``<cite doc="..." page="N"/>`` tags after each claim (see
                :meth:`resolve_citations`); ``"markdown"`` asks for readable
                ``[name, p. N]`` references.
            instructions: extra system instructions for this call.
            protocol: ``"chat_completions"`` returns the OpenAI
                ``chat.completion`` envelope (or chunk stream) plus
                ``messages`` to append to the history.
            show_process: stream text view options: True (default) or a dict
                ``{"thinking", "tool_call", "tool_result", "max_chars"}``;
                False streams only the answer.
            max_turns, model, reasoning_effort, temperature, top_p,
            max_tokens, max_context_chars, prompt_cache_key: per-call
                overrides of the chat settings.
            backend: per-call backend keys, merged over the chat backend.
            extra_headers, extra_body: added to every request of this call.

        Returns:
            The answer string; a ChatStream with ``stream=True``; with
            ``protocol="chat_completions"`` an attribute-access dict envelope,
            or an iterator of chunk dicts when streaming.

        Raises:
            InvalidInputError, ConfigError: bad arguments or no chat model.
            NotFoundError: a ``doc_id`` does not exist (before any model call).
            GlosaError: the run failed, ran out of turns, or the answer was cut
                short (``partial_answer`` and ``usage`` attached).
        """
        from .chat import run_chat
        from .tools import AGENT_INSTRUCTIONS, document_context

        cfg = self._chat
        if model is None:
            model = cfg.require_model()
        if max_context_chars is not None and (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
            or max_context_chars < MIN_CONTEXT_CHARS
        ):  # the same floor as chat={"max_context_chars": ...}
            raise InvalidInputError(
                f"max_context_chars must be an integer of at least {MIN_CONTEXT_CHARS}"
            )
        rules = _citation_rules(citations)
        call_instructions = _instructions(instructions)
        system_prompt = "\n\n".join(
            part
            for part in (
                CHAT_HEADER,
                AGENT_INSTRUCTIONS,
                self._instructions,
                rules,
                call_instructions,
            )
            if part
        )
        scope = _scope(doc_id)
        store = self._get_store()
        targeting = document_context(store, scope) if scope is not None else None
        runner = self._runner(scope)
        llm = self._get_chat_llm(backend)
        return run_chat(
            messages,
            llm=llm,
            runner=runner,
            model=model,
            system_prompt=system_prompt,
            targeting=targeting,
            stream=stream,
            protocol=protocol,
            show_process=show_process,
            max_turns=cfg.max_turns if max_turns is None else max_turns,
            temperature=cfg.temperature if temperature is None else temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=cfg.reasoning_effort if reasoning_effort is None else reasoning_effort,
            extra_headers=extra_headers,
            extra_body=extra_body,
            max_context_chars=cfg.max_context_chars if max_context_chars is None else max_context_chars,
            prompt_cache_key=cfg.prompt_cache_key if prompt_cache_key is None else prompt_cache_key,
        )

    # ------------------------------------------------------------------ citations

    def get_citations(
        self, answer: str, doc_id: str | list[str] | None = None
    ) -> list[dict[str, Any]]:
        """The ``<cite doc="..." page="N"/>`` citations of an answer, in order and de-duplicated.

        Each is ``{"doc", "page", "doc_id"}``; ``doc_id`` is None when the
        cited name matches no document (within ``doc_id`` when given).
        """
        from .citations import get_citations

        store = self._get_store()
        with store.session():
            return get_citations(answer, resolve=self._resolver(doc_id))

    def resolve_citations(
        self, answer: str, doc_id: str | list[str] | None = None, *, style: str = "markdown"
    ) -> dict[str, Any]:
        """Replace citation tags with numbered links for display.

        Returns ``{"answer", "citations"}``: in ``answer`` each tag became
        ``[[1]](#glosa-citation-01)`` (``style="plain"``: ``[1]``;
        ``"strip"``: removed), one number per distinct citation; each citation
        is ``{"anchor", "index", "doc", "page", "doc_id"}``.
        """
        from .citations import resolve_citations

        store = self._get_store()
        with store.session():
            text, citations = resolve_citations(answer, resolve=self._resolver(doc_id), style=style)
        return {"answer": text, "citations": citations}

    def citation_prompt(self, format: str = "xml") -> str:
        """The grounding and citation rules to add to an agent's system prompt.

        ``"xml"`` (alias ``"page"``) asks for ``<cite doc="..." page="N"/>``
        tags, ``"markdown"`` for ``[name, p. N]`` references.
        """
        from .tools import citation_prompt

        return citation_prompt(format)

    # ------------------------------------------------------------------ bring your own agent

    def agent_instructions(
        self, *, citations: bool | str = False, include_management: bool = False
    ) -> str:
        """System-prompt guidance for an agent that uses :meth:`agent_tools`.

        The built-in tool guidance, then the citation rules when ``citations``
        is set, then the client's ``instructions``. ``include_management`` is
        accepted for compatibility (the guidance is the same).
        """
        from .tools import agent_instructions

        if not isinstance(include_management, bool):
            raise ConfigError("include_management must be a bool")
        text = agent_instructions(citations=citations)
        return f"{text}\n\n{self._instructions}" if self._instructions else text

    def document_context(self, doc_id: str | list[str]) -> str:
        """Targeting text for the first user message: the documents' names and metadata.

        Raises:
            InvalidInputError: ``doc_id`` is None, empty or malformed.
            NotFoundError: a document does not exist.
        """
        from .tools import document_context

        if doc_id is None:
            raise InvalidInputError("doc_id must be a document id or a list of ids")
        scope = _scope(doc_id)
        assert scope is not None
        return document_context(self._get_store(), scope)

    def agent_tools(
        self, include_management: bool = False, doc_id: str | list[str] | None = None
    ) -> list[Callable[..., str]]:
        """The document tools as plain functions for any agent framework.

        ``browse_documents``, ``get_document``, ``get_document_structure`` and
        ``get_page_content`` (plus ``remove_document`` with
        ``include_management=True``): typed signatures and docstrings, each
        returning a JSON string and never raising. With ``doc_id`` they see
        only those documents.
        """
        from .tools import make_agent_tools

        return make_agent_tools(self._runner(doc_id, include_management=include_management))

    def as_openai_tools(
        self, include_management: bool = False, doc_id: str | list[str] | None = None
    ) -> list[dict[str, Any]]:
        """The document tools as Chat Completions tool definitions.

        ``[{"type": "function", "function": {"name", "description",
        "parameters"}}]``; run the calls with :meth:`call_tool` (pass it the
        same ``doc_id`` and ``include_management``). The definitions are the
        same for every scope.
        """
        from .tools import tool_specs

        if not isinstance(include_management, bool):
            raise ConfigError("include_management must be a bool")
        _scope(doc_id)  # validated for symmetry with call_tool
        return tool_specs(include_management)

    def call_tool(
        self,
        name: str,
        arguments: str | Mapping[str, Any] | None = None,
        doc_id: str | list[str] | None = None,
        *,
        include_management: bool = False,
    ) -> str:
        """Run one tool call (``arguments`` as the model's JSON text or a dict).

        Returns the tool's JSON envelope string; never raises for a bad call
        (errors come back in the envelope). ``doc_id`` limits the documents
        the tool can see.
        """
        return self._runner(doc_id, include_management=include_management).call(name, arguments)
