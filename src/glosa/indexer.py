# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""The submit pipeline: validate, parse the PDF once, build the tree, describe, store.

Flash mode (the default) reads the outline from the PDF's layout and
bookmarks, then refines it (``optimize``) and summarizes every node with the
model. Standard mode builds the outline with the model from the page text.
Both store the page texts, the tree and a one-sentence description in one
transaction.

Only the PDF parsing holds :data:`glosa.pdf.PDFIUM_LOCK`; the model calls run
outside it, so several documents can be submitted from several threads.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import signal
import threading
import warnings
from collections.abc import Mapping, MutableSequence, Sequence
from typing import TYPE_CHECKING, Any

from ._version import __version__
from .config import IndexConfig, Limits
from .errors import (
    ConfigError,
    DocumentRejected,
    GlosaError,
    InvalidInputError,
    LLMError,
    NotFoundError,
)
from .llm.usage import Usage
from .text import sanitize_filename, scrub_surrogates, truncate_filename

if TYPE_CHECKING:  # pragma: no cover
    from .llm.http import LLMClient
    from .pdf import PlainPages
    from .store import DocStore

__all__ = ["MODES", "submit_document", "validate_metadata"]

log = logging.getLogger("glosa.indexer")

#: Indexing modes of :func:`submit_document`.
MODES = ("flash", "standard")

_MAX_NAME_SUFFIX = 99  # the store tries name, name_1 .. name_99


# --------------------------------------------------------------------------- arguments


def validate_metadata(metadata: Any, limits: Limits) -> dict[str, Any] | None:
    """Check user metadata and return a detached plain copy (None stays None).

    It must be a dict with string keys whose values are JSON types (dict,
    list/tuple, str, int, finite float, bool, None), nested at most
    ``limits.max_metadata_depth`` levels (the dict itself is level 1), and at
    most ``limits.max_metadata_bytes`` bytes as compact UTF-8 JSON. The walk
    is iterative and stops early on oversized or cyclic input.

    Raises:
        InvalidInputError: any rule is broken.
    """
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise InvalidInputError("metadata must be a dict (or None)")
    max_depth = limits.max_metadata_depth
    max_bytes = limits.max_metadata_bytes
    # A lower bound of the serialized size, so oversized input fails before
    # json.dumps copies it: every value costs at least one byte, and a string
    # at least one byte per character.
    budget = max_bytes
    too_big = InvalidInputError(f"metadata is larger than {max_bytes} bytes")
    stack: list[tuple[Any, int]] = [(metadata, 1)]
    while stack:
        value, depth = stack.pop()
        if depth > max_depth:
            raise InvalidInputError(f"metadata is nested deeper than {max_depth} levels")
        is_dict = isinstance(value, dict)
        for key, item in value.items() if is_dict else enumerate(value):
            budget -= 1
            if is_dict:
                if not isinstance(key, str):
                    raise InvalidInputError("metadata keys must be strings")
                budget -= len(key)
            if isinstance(item, str):
                budget -= len(item)
            if budget < 0:
                raise too_big
            if isinstance(item, (dict, list, tuple)):
                stack.append((item, depth + 1))
            elif isinstance(item, float):
                if not math.isfinite(item):
                    raise InvalidInputError("metadata must not contain NaN or infinity")
            elif item is not None and not isinstance(item, (str, int)):  # bool is an int
                raise InvalidInputError(
                    f"metadata values must be JSON types, not {type(item).__name__}"
                )
    try:
        text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise InvalidInputError("metadata must be JSON-serializable") from None
    if len(text.encode("utf-8", "surrogatepass")) > max_bytes:
        raise InvalidInputError(f"metadata is larger than {max_bytes} bytes as JSON")
    copy: dict[str, Any] = json.loads(text)
    return copy


def _check_mode(mode: Any) -> str:
    if mode is None:
        return "flash"
    if not isinstance(mode, str) or mode.strip().lower() not in MODES:
        raise InvalidInputError("mode must be 'flash' (the default) or 'standard'")
    return mode.strip().lower()


def _check_path(file_path: Any) -> tuple[str, str, str]:
    """``(absolute path, file name as given, sanitized document name)``."""
    if not isinstance(file_path, (str, os.PathLike)):
        raise InvalidInputError("file_path must be a str or os.PathLike")
    raw = os.fspath(file_path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise InvalidInputError("file_path must be a non-empty text path")
    full = os.path.abspath(os.path.expanduser(raw))
    given = os.path.basename(full)
    if not os.path.isfile(full):
        if not os.path.exists(full):
            raise NotFoundError(f"PDF file not found: {given[:120]}")
        raise InvalidInputError(f"not a regular file: {given[:120]}")
    name = sanitize_filename(given)
    if not name.lower().endswith(".pdf"):
        raise InvalidInputError(f"the file must have a .pdf extension: {given[:120]}")
    return full, given, name


def _check_name_room(store: DocStore, name: str) -> None:
    """Fail before any model call when ``name`` and all its suffixed forms are taken
    (advisory: the store decides the final name in its write transaction)."""
    with store.session():
        if store.name_available(name):
            return
        for i in range(1, _MAX_NAME_SUFFIX + 1):
            if store.name_available(truncate_filename(name, suffix=f"_{i}")):
                return
    raise GlosaError("Too many documents with similar names", status_code=409, code="NAME_CONFLICT")


def _clean_pages(texts: MutableSequence[str], limits: Limits) -> None:
    """Scrub lone surrogates and cap every page at ``max_page_chars``, in place."""
    cap = limits.max_page_chars
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            text = ""
        texts[i] = scrub_surrogates(text[:cap])


def _page_report(
    texts: Sequence[str], notes: Mapping[int, str], unread: set[int]
) -> dict[str, list[int]]:
    """The 1-based pages stored without text, or cut (``notes`` as in PlainPages), and
    those the model gave no headings for."""
    empty = [i for i, text in enumerate(texts, 1) if not text.strip()]
    return {
        "empty_pages": empty,
        "failed_pages": [i for i in empty if notes.get(i) == "failed"],
        "image_pages": [i for i in empty if notes.get(i) == "image"],
        "truncated_pages": [i for i in sorted(notes) if notes[i] == "truncated"],
        "pages_without_headings": sorted(unread),
    }


def _warn_about(info: Mapping[str, Any], n_pages: int) -> None:
    """Log what the document lost, if anything (page counts only, no text)."""
    if info["empty_pages"] or info["truncated_pages"]:
        log.warning(
            "glosa: of %d pages, %d have no text (%d unreadable, %d with pictures only) and %d were cut",
            n_pages,
            len(info["empty_pages"]),
            len(info["failed_pages"]),
            len(info["image_pages"]),
            len(info["truncated_pages"]),
        )
    if info["pages_without_headings"]:
        log.warning(
            "glosa: the outline may lack headings on %d of %d pages: the model gave no usable answer for them",
            len(info["pages_without_headings"]),
            n_pages,
        )
    if info["damaged_streams"]:
        log.warning(
            "glosa: the PDF is damaged (%d of its streams); pages may lack part of their text",
            info["damaged_streams"],
        )


# --------------------------------------------------------------------------- modes


def _expects_signals() -> bool:
    """Whether a signal other than Ctrl-C runs Python code on this thread."""
    if threading.current_thread() is not threading.main_thread():
        return False
    usual = (None, signal.SIG_DFL, signal.SIG_IGN, signal.default_int_handler)
    return any(signal.getsignal(number) not in usual for number in signal.valid_signals())


def _flash(
    path: str,
    *,
    cfg: IndexConfig,
    limits: Limits,
    llm: LLMClient,
    model: str,
    usage: Usage,
    unread: set[int],
) -> tuple[list[dict], PlainPages, str]:
    from .flash import extract_toc
    from .flash.api import flash_rejection_reason, prepare_structure
    from .optimize import optimize_tree
    from .pdf import PDFIUM_LOCK, damaged_streams, is_encrypted, open_pdf
    from .summarize import Summaries, call_on_worker

    with PDFIUM_LOCK:
        pdf = open_pdf(path, limits)
        encrypted = is_encrypted(pdf)
        try:
            # close_document: PDFium's per-document cache is freed as soon as the
            # last page is read, before the layout stages.
            result = extract_toc(
                pdf,
                use_embedded_toc=cfg.use_embedded_toc,
                limits=limits,
                close_document=True,
                with_plain_texts=True,
            )
        finally:
            pdf.close()
    # Two texts per page: the layout blocks' text places the outline's headings and
    # refines it; the plain text, which keeps a table row on one line, is what is
    # stored, summarized and read back.
    layout_texts: list[str] = result["page_texts"]
    page_texts: PlainPages = result["plain_texts"]
    if not encrypted:
        page_texts.damaged_streams = damaged_streams(path)
    _clean_pages(layout_texts, limits)
    _clean_pages(page_texts, limits)
    structure, toc_source = prepare_structure(result, max_title_chars=limits.max_title_chars)
    if not any(text.strip() for text in page_texts):
        toc_source = "unreadable"  # glyphs, but none that maps to text
    del result
    # Collect the layout graph's leftover cycles, so its memory is released before the
    # model phase. On a worker when a signal may arrive here: during a collection it is
    # delivered inside whatever weakref callback runs next, where Python drops the exception.
    # Otherwise on this thread: the caller's own garbage goes too, and some of it must be
    # freed where it was made (tkinter ends the process if not).
    if _expects_signals():
        call_on_worker(gc.collect, None)
    else:
        gc.collect()
    reason = flash_rejection_reason(structure, toc_source)
    if reason is not None:
        raise DocumentRejected(
            reason, reason="no_text" if toc_source == "unreadable" else "no_structure"
        )
    log.debug("glosa: flash outline with %d top-level nodes (%s)", len(structure), toc_source)
    with Summaries(
        structure,
        page_texts,
        llm=llm,
        model=model,
        usage=usage,
        concurrency=cfg.summary_concurrency,
        max_words=cfg.summary_max_words,
        reasoning_effort=cfg.summary_reasoning_effort,
    ) as summaries:
        optimize_tree(
            structure,
            layout_texts,
            mode=cfg.optimize,
            llm=llm,
            model=model,
            usage=usage,
            summary_words=cfg.summary_max_words,
            unread=unread,
            summaries=summaries,
        )
        del layout_texts
        summaries.finish()
    return structure, page_texts, toc_source


def _standard(
    path: str,
    *,
    cfg: IndexConfig,
    limits: Limits,
    llm: LLMClient,
    model: str,
    usage: Usage,
    unread: set[int],
) -> tuple[list[dict], PlainPages, str | None]:
    from .pdf import PDFIUM_LOCK, damaged_streams, is_encrypted, open_pdf, plain_page_texts
    from .standard import build_tree

    with PDFIUM_LOCK:
        pdf = open_pdf(path, limits)
        encrypted = is_encrypted(pdf)
        try:
            # The path lets long documents be re-read in runs from fresh copies.
            page_texts = plain_page_texts(pdf, limits, source=path)
        finally:
            pdf.close()
    if not encrypted:
        page_texts.damaged_streams = damaged_streams(path)
    _clean_pages(page_texts, limits)
    if not any(text.strip() for text in page_texts):
        raise DocumentRejected(
            "The PDF has no text layer (scanned or image-only); run OCR before indexing it.",
            reason="no_text",
        )
    structure = build_tree(page_texts, llm=llm, model=model, usage=usage, cfg=cfg, unread=unread)
    return structure, page_texts, None


# --------------------------------------------------------------------------- entry point


def submit_document(
    file_path: str | os.PathLike[str],
    *,
    mode: str | None = "flash",
    metadata: dict[str, Any] | None = None,
    store: DocStore,
    llm: LLMClient,
    cfg: IndexConfig,
    limits: Limits,
    stacklevel: int = 2,
) -> dict[str, Any]:
    """Index one PDF and store it.

    Returns ``{"doc_id", "name", "usage"}`` and what indexing found out about the
    document (:data:`glosa.store.INFO_KEYS`).

    Steps: validate ``metadata`` and the path (it must name a ``.pdf`` file;
    the document name is the sanitized file name), open the PDF once (see
    :func:`glosa.pdf.open_pdf`), then

    * flash: :func:`glosa.flash.extract_toc` -> ``prepare_structure`` -> the
      rejection check (no text layer, or a flat page list longer than 10
      pages) -> ``optimize_tree`` (``cfg.optimize``) -> ``summarize_tree``;
    * standard: :func:`glosa.pdf.plain_page_texts` -> a blank-document check
      -> :func:`glosa.standard.build_tree`;

    then a one-sentence description, title cleaning and a page-bounds check,
    and one store transaction. A PDF without text is refused before any model
    call. ``usage`` is the token usage of every model call.

    Emits a ``UserWarning`` when the stored name differs from the file name
    (sanitized, or de-duplicated with ``_1`` .. ``_99``).

    Raises:
        InvalidInputError, NotFoundError: bad arguments or a missing file.
        ConfigError: no index model is configured.
        DocumentRejected: the PDF cannot be indexed.
        LLMError: ``"Failed to submit document: ..."`` when the model server
            failed for good; carries ``status_code`` and ``usage``.
        GlosaError: other failures (``usage`` attached).
    """
    from .flash.api import clean_titles
    from .summarize import generate_description, run_scope
    from .tree import check_page_bounds, structure_for_output

    mode = _check_mode(mode)
    metadata = validate_metadata(metadata, limits)
    path, given, name = _check_path(file_path)
    if not isinstance(cfg, IndexConfig):
        raise ConfigError("cfg must be an IndexConfig")
    index_model = cfg.require_model()  # before any work: no model, no index
    summary_model = cfg.effective_summary_model or index_model
    usage = Usage()
    unread: set[int] = set()  # pages whose headings the model did not give
    try:
        _check_name_room(store, name)
        build = _flash if mode == "flash" else _standard
        # flash refines and summarizes with the summary model; standard builds the
        # outline with the index model (its summaries use cfg.summary_model).
        with run_scope(llm) as run_llm:  # leaving with an error ends this run's calls
            structure, page_texts, toc_source = build(
                path,
                cfg=cfg,
                limits=limits,
                llm=run_llm,
                model=summary_model if mode == "flash" else index_model,
                usage=usage,
                unread=unread,
            )
            description = generate_description(
                structure,
                llm=run_llm,
                model=summary_model,
                usage=usage,
                max_input_chars=limits.max_description_input_chars,
            )
        clean_titles(structure, limits.max_title_chars)
        check_page_bounds(structure, len(page_texts))
        tree = structure_for_output(structure, summary=True)
        del structure
        info: dict[str, Any] = {
            **_page_report(page_texts, page_texts.notes, unread),
            "damaged_streams": page_texts.damaged_streams,
            "indexed_by": __version__,
        }
        doc_id, stored = store.add_document(
            name=name,
            pages=page_texts,
            tree=tree,
            description=description or None,
            mode=mode,
            toc_source=toc_source,
            metadata=metadata,
            info=info,
        )
    except LLMError as exc:
        err = LLMError(
            f"Failed to submit document: {exc}",
            status_code=exc.status_code,
            retryable=exc.retryable,
            exhausted=exc.exhausted,
        )
        err.usage = usage.to_dict()
        raise err from exc
    except GlosaError as exc:
        if exc.usage is None:
            exc.usage = usage.to_dict()
        raise
    except Exception as exc:
        err2 = GlosaError(
            f"Failed to submit document: internal error ({type(exc).__name__})",
            code="INTERNAL_ERROR",
        )
        err2.usage = usage.to_dict()
        raise err2 from exc
    _warn_about(info, len(page_texts))
    if stored != given:
        warnings.warn(f'Document "{given}" was stored as "{stored}".', UserWarning, stacklevel=stacklevel)
    return {"doc_id": doc_id, "name": stored, "usage": usage.to_dict(), **info}
