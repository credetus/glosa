# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Markdown to tree: :func:`md_to_tree`.

Headings are found exactly as the reference did: on each line with surrounding
whitespace stripped, ``#`` to ``######`` followed by whitespace and a title is
an ATX heading of that level, and a line that is entirely ``**bold**`` is a
level-1 heading. Lines inside triple-backtick fences are skipped (a line
starting with ```` ``` ```` toggles the fence); setext underlines and ``~~~``
fences are not recognised. Text before the first heading belongs to no node.
A node's text runs from its heading line to the next heading of any level.
The file is decoded as UTF-8 (a BOM is dropped, bad bytes become U+FFFD) and
line ends are translated as a text-mode read does: ``\\r\\n`` and a lone ``\\r``
become ``\\n``.

The tree is built in one pass with a level stack. Optional thinning merges a
subtree whose estimated tokens (summed bottom-up) fall under the threshold into
its root. Optional summaries run on a bounded thread pool: a node whose text is
under ``summary_token_threshold`` tokens uses that text, the others are
summarized by the model. Every node, parent or leaf, gets ``summary``.
"""

from __future__ import annotations

import logging
import os
import re
import stat
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from .config import DEFAULT_CONCURRENCY, DEFAULT_LIMITS, Backend, IndexConfig, Limits
from .errors import (
    ConfigError,
    DocumentRejected,
    GlosaError,
    InvalidInputError,
    LLMError,
    NotFoundError,
    is_foreign,
)
from .summarize import (
    UNTRUSTED_NOTE,
    Finished,
    fallback_summary,
    generate_description,
    neutralize_tags,
    parse_summary,
    run_scope,
    shutdown_pool,
)
from .text import clean_title, estimate_tokens, scrub_surrogates

if TYPE_CHECKING:  # pragma: no cover
    from .llm.http import LLMClient
    from .llm.usage import Usage

__all__ = [
    "BOLD_HEADING",
    "HEADING",
    "MAX_HEADINGS",
    "md_to_tree",
]

log = logging.getLogger(__name__)

HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
BOLD_HEADING = re.compile(r"^\*\*(.+?)\*\*\s*$")
CODE_FENCE = re.compile(r"^```")
# Start of a line whose first non-space character could open a heading or a fence.
# ``\s`` and str.strip() use the same whitespace set, and "^" only follows "\n",
# so these are exactly the lines that can match the three patterns once stripped.
_CANDIDATE = re.compile(r"^[^\S\n]*(?=[#*`])", re.MULTILINE)

MAX_HEADINGS = 50_000  # a file with more headings is refused
SUMMARY_TEXT_MAX_CHARS = 100_000  # node text per summary prompt
SUMMARY_MAX_CHARS = 3000  # a stored summary (model-written or the node's own text)
_READ_CHUNK = 1 << 20  # read size once the file outgrew its fstat size
DEFAULT_MIN_TOKEN_THRESHOLD = 5000
DEFAULT_SUMMARY_TOKEN_THRESHOLD = 200
_TRUNCATED = "\n[... text truncated ...]"
# Controls that separate words (VT, FF, the information separators, NEL) become a space;
# the other C0/C1 controls (except \t \n \r) and the bidi embedding/override/isolate
# controls are removed (as in glosa.summarize).
_SPACING_CONTROLS = re.compile(r"[\x0b\x0c\x1c-\x1f\x85]")
_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u202a-\u202e\u2066-\u2069]")

_SUMMARY_PROMPT = """You are given a part of a document, your task is to generate a description of the partial document about what are main points covered in the partial document.

{untrusted}

<document>
{text}
</document>

Directly return the description, do not include any other text."""


class _Heading:
    """One heading and the span of its own text (``content[start:end]``)."""

    __slots__ = ("end", "kids", "level", "line_num", "spans", "start", "summary", "title", "tokens")

    def __init__(self, title: str, line_num: int, level: int, start: int) -> None:
        self.title = title
        self.line_num = line_num
        self.level = level
        self.start = start
        self.end = start
        self.tokens = 0
        self.kids: list[_Heading] = []
        self.spans: list[tuple[int, int]] | None = None  # set when a subtree was merged in
        self.summary: str | None = None

    def text(self, content: str) -> str:
        """Own text, or the whole merged subtree's (own texts joined by blank lines)."""
        if self.spans is None:
            return content[self.start : self.end].strip()
        parts = (content[s:e].strip() for s, e in self.spans)
        return "\n\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- parsing


def _parse(content: str, max_title_chars: int) -> list[_Heading]:
    """The headings in document order, each with its text span."""
    found: list[_Heading] = []
    in_code = False
    line_num = 1
    counted = 0
    for m in _CANDIDATE.finditer(content):
        start = m.start()
        line_num += content.count("\n", counted, start)
        counted = start
        end = content.find("\n", start)
        stripped = content[start : len(content) if end == -1 else end].strip()
        if CODE_FENCE.match(stripped):
            in_code = not in_code
            continue
        if in_code or not stripped:
            continue
        heading = HEADING.match(stripped)
        if heading is not None:
            title, level = heading.group(2).strip(), len(heading.group(1))
        else:
            bold = BOLD_HEADING.match(stripped)
            if bold is None:
                continue
            title, level = bold.group(1).strip(), 1
            if not title:
                continue
        if len(found) >= MAX_HEADINGS:
            raise DocumentRejected(f"The markdown file has more than {MAX_HEADINGS} headings", reason="too_large")
        found.append(_Heading(clean_title(title, max_title_chars), line_num, level, start))
    for this, nxt in zip(found, found[1:]):
        this.end = nxt.start
    if found:
        found[-1].end = len(content)
    return found


def _build(headings: list[_Heading]) -> list[_Heading]:
    """Nest headings by level with one stack pass; returns the roots."""
    roots: list[_Heading] = []
    stack: list[_Heading] = []
    for node in headings:
        while stack and stack[-1].level >= node.level:
            stack.pop()
        (stack[-1].kids if stack else roots).append(node)
        stack.append(node)
    return roots


def _preorder(roots: list[_Heading]) -> Iterator[_Heading]:
    stack = list(reversed(roots))
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.kids))


def _thin(headings: list[_Heading], roots: list[_Heading], threshold: float) -> None:
    """Merge every subtree whose total tokens are under ``threshold`` into its root.

    Totals are summed bottom-up (each node's own tokens plus its children's
    totals). Going top-down, the first node under the threshold on each path
    takes its whole subtree's text (own texts in document order, blank-line
    separated) and loses its children, as the reference's bottom-up merge did.
    """
    totals: dict[int, int] = {}
    for node in reversed(headings):  # preorder reversed: children before parents
        totals[id(node)] = node.tokens + sum(totals[id(k)] for k in node.kids)
    stack = list(reversed(roots))
    while stack:
        node = stack.pop()
        if node.kids and totals[id(node)] < threshold:
            node.spans = [(d.start, d.end) for d in _preorder([node])]
            node.kids = []
        else:
            stack.extend(reversed(node.kids))


# --------------------------------------------------------------------------- options


def _flag(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip().lower()
        if word == "yes":
            return True
        if word == "no":
            return False
    raise ConfigError(f"{name} must be 'yes', 'no' or a bool")


def _threshold(name: str, value: Any, default: int) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ConfigError(f"{name} must be a non-negative number")
    return value


def _clean(text: str, limit: int | None = SUMMARY_MAX_CHARS) -> str:
    """Text made safe to store: no surrogates or control characters, stripped, and
    at most ``limit`` characters (cut on a word boundary; None for no cap)."""
    text = _CONTROLS.sub("", _SPACING_CONTROLS.sub(" ", scrub_surrogates(text))).strip()
    if limit is not None and len(text) > limit:
        cut = text[: max(1, limit - 1)]
        space = cut.rfind(" ")
        if space > limit // 2:
            cut = cut[:space]
        text = cut.rstrip() + "\u2026"
    return text


def _unreadable(exc: BaseException) -> GlosaError:
    if isinstance(exc, FileNotFoundError):
        return NotFoundError("The markdown file was not found")
    return InvalidInputError(f"The markdown file could not be read ({type(exc).__name__})")


def _read(md_path: Any, limits: Limits) -> tuple[str, str]:
    """(file name without extension, decoded content with ``\\n`` line ends).

    The size is capped. Line ends are translated as a text-mode read would (``\\r\\n``
    and a lone ``\\r`` become ``\\n``), as the reference read the file that way.
    """
    try:
        path = os.fspath(md_path)
    except TypeError:
        raise InvalidInputError("md_path must be a path") from None
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    cap = limits.max_markdown_bytes
    # refuse a directory, FIFO or device before opening it (opening a FIFO blocks)
    try:
        info = os.stat(path)
    except (OSError, ValueError) as exc:
        if is_foreign(exc):
            raise
        raise _unreadable(exc) from (None if isinstance(exc, FileNotFoundError) else exc)
    if not stat.S_ISREG(info.st_mode):
        raise InvalidInputError("md_path is not a regular file")
    try:
        fh = open(path, "rb")  # closed by the with block below
    except OSError as exc:
        if is_foreign(exc):
            raise
        raise _unreadable(exc) from (None if isinstance(exc, FileNotFoundError) else exc)
    with fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise InvalidInputError("md_path is not a regular file")
        if info.st_size > cap:
            raise DocumentRejected(f"The markdown file is larger than {cap} bytes", reason="too_large")
        # read what fstat reported (a read(n) buffer is allocated up front, so never
        # ask for the cap itself), then whatever the file grew by, up to the cap
        chunks: list[bytes] = []
        total = 0
        want = info.st_size + 1
        while total <= cap:
            want = min(want, cap + 1 - total)
            chunk = fh.read(want)
            chunks.append(chunk)
            total += len(chunk)
            if len(chunk) < want:  # a buffered read returns short only at end of file
                break
            want = _READ_CHUNK
        if total > cap:
            raise DocumentRejected(f"The markdown file is larger than {cap} bytes", reason="too_large")
        data = b"".join(chunks)  # one chunk: no copy
        del chunks
    name = os.path.splitext(os.path.basename(path))[0]
    text = data.decode("utf-8-sig", errors="replace")
    del data
    # One rebinding per step, so the original and at most one copy are alive at
    # once (chained replaces kept the original and both copies: 3x the file).
    if "\r" in text:
        text = text.replace("\r\n", "\n")
        if "\r" in text:
            text = text.replace("\r", "\n")
    return name, text


def _env_model() -> str | None:
    value = (os.environ.get("OPENAI_INDEX_MODEL") or "").strip()
    return value or None


def _model_name(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string")
    return value.strip()


# --------------------------------------------------------------------------- summaries


class _Summaries:
    """Model summaries for long nodes on a bounded pool (prompts built in the workers)."""

    def __init__(
        self,
        content: str,
        *,
        llm: LLMClient,
        model: str,
        usage: Usage | None,
        concurrency: int,
    ) -> None:
        self.content = content
        self.llm = llm
        self.model = model
        self.usage = usage
        self.concurrency = concurrency
        self.cancel = threading.Event()

    def _one(self, node: _Heading) -> tuple[str, bool, LLMError | None] | None:
        if self.cancel.is_set():
            return None
        text = node.text(self.content)
        shown = text[:SUMMARY_TEXT_MAX_CHARS] + (
            _TRUNCATED if len(text) > SUMMARY_TEXT_MAX_CHARS else ""
        )
        prompt = _SUMMARY_PROMPT.format(untrusted=UNTRUSTED_NOTE, text=neutralize_tags(shown))
        del shown
        try:
            reply = self.llm.complete_text(prompt, model=self.model, usage=self.usage)
        except LLMError as err:
            if err.fatal:
                raise
            return fallback_summary({"title": node.title}, text), False, err
        finally:
            del prompt
        summary = _clean(parse_summary(reply))
        if summary:
            return summary, True, None
        return fallback_summary({"title": node.title}, text), False, None

    def run(self, nodes: list[_Heading]) -> None:
        """Set ``summary`` on each node. A fatal error aborts; if no call succeeds,
        raises :class:`LLMError`."""
        if not nodes:
            return
        answered = False
        failure: LLMError | None = None
        todo = iter(nodes)
        in_flight: dict[Future[Any], _Heading] = {}
        done = Finished()
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="glosa-markdown")
        try:
            while True:
                while len(in_flight) < 2 * self.concurrency:
                    node = next(todo, None)
                    if node is None:
                        break
                    in_flight[done.watch(pool.submit(self._one, node))] = node
                if not in_flight:
                    break
                for fut in done.wait():
                    node = in_flight.pop(fut)
                    outcome = fut.result()  # a fatal LLMError propagates from here
                    if outcome is None:
                        continue
                    node.summary, was_answered, err = outcome
                    answered = answered or was_answered
                    if failure is None and err is not None:
                        failure = err
        except BaseException as exc:
            self.cancel.set()  # workers not started yet return without a call
            shutdown_pool(pool, exc, self.llm)  # ends the calls in flight
            raise
        shutdown_pool(pool, None)
        if not answered:
            detail = f"first failure: {failure}" if failure else "check the model"
            raise LLMError(
                f"Summary generation failed for all nodes (every summary call failed or returned empty; {detail})",
                status_code=failure.status_code if failure is not None else None,
            ) from failure


# --------------------------------------------------------------------------- public API


def md_to_tree(
    md_path: str | os.PathLike[str],
    *,
    if_thinning: bool | str = False,
    min_token_threshold: int | None = DEFAULT_MIN_TOKEN_THRESHOLD,
    if_add_node_summary: bool | str = "no",
    summary_token_threshold: int | None = DEFAULT_SUMMARY_TOKEN_THRESHOLD,
    model: str | None = None,
    backend: Backend | dict[str, Any] | None = None,
    if_add_doc_description: bool | str = "no",
    if_add_node_text: bool | str = "no",
    if_add_node_id: bool | str = "yes",
    concurrency: int = DEFAULT_CONCURRENCY,
    limits: Limits | dict[str, Any] | None = DEFAULT_LIMITS,
    summary_model: str | None = None,
    llm: LLMClient | None = None,
    usage: Usage | None = None,
) -> dict[str, Any]:
    """Build a heading tree from a Markdown file.

    Returns ``{"doc_name", "doc_description"?, "line_count", "structure"}``.
    Each node is ``{"title", "node_id"?, "line_num", "summary"?, "text"?, "nodes"?}``:
    node ids are preorder ``"0000"``... (left out with ``if_add_node_id="no"``),
    line numbers are 1-based. Flags take ``"yes"``/``"no"`` or a bool.

    With ``if_thinning``, a subtree under ``min_token_threshold`` estimated tokens
    is merged into its root. With ``if_add_node_summary``, every node gets a
    summary: its own text when under ``summary_token_threshold`` tokens, else a
    model summary (``concurrency`` calls at most at once). With
    ``if_add_doc_description``, a one-sentence description is written from the
    top-level titles and summaries.

    The model is ``summary_model`` or ``model`` (else ``OPENAI_INDEX_MODEL``); the
    server is ``backend`` (else ``OPENAI_BASE_URL``/``OPENAI_API_KEY``), or pass a
    ready ``llm`` client. No client is created unless summaries or a description
    are requested. ``usage`` collects token usage. Files over
    ``limits.max_markdown_bytes`` are refused; text is read as UTF-8 with
    undecodable bytes replaced.
    """
    thinning = _flag("if_thinning", if_thinning)
    summaries = _flag("if_add_node_summary", if_add_node_summary)
    description = _flag("if_add_doc_description", if_add_doc_description)
    add_text = _flag("if_add_node_text", if_add_node_text)
    add_id = _flag("if_add_node_id", if_add_node_id)
    min_tokens = _threshold("min_token_threshold", min_token_threshold, DEFAULT_MIN_TOKEN_THRESHOLD)
    summary_tokens = _threshold(
        "summary_token_threshold", summary_token_threshold, DEFAULT_SUMMARY_TOKEN_THRESHOLD
    )
    if (
        isinstance(concurrency, bool)
        or not isinstance(concurrency, int)
        or not 1 <= concurrency <= 64
    ):
        raise ConfigError("concurrency must be an integer between 1 and 64")
    limits = Limits.from_value(limits)

    # Resolve the model up front, so a missing setting fails before any work.
    model_name: str | None = None
    backend_obj: Backend | None = None
    if summaries or description:
        explicit = _model_name("summary_model", summary_model) or _model_name("model", model)
        if llm is None:
            opts: dict[str, Any] = {}
            if model is not None:
                opts["model"] = model
            if backend is not None:
                opts["backend"] = backend
            cfg = IndexConfig.from_value(opts)
            model_name = explicit or cfg.model
            backend_obj = cfg.backend
        else:
            model_name = explicit or _env_model()
        if not model_name:
            raise ConfigError(
                "No model configured for markdown summaries: pass model=... or set OPENAI_INDEX_MODEL"
            )

    doc_name, content = _read(md_path, limits)
    line_count = content.count("\n") + 1
    headings = _parse(content, limits.max_title_chars)
    if thinning or summaries:
        for node in headings:
            node.tokens = estimate_tokens(node.text(content))
    roots = _build(headings)
    if thinning:
        _thin(headings, roots, min_tokens)
    del headings

    client = llm
    owned: LLMClient | None = None
    try:
        if summaries:
            long_nodes: list[_Heading] = []
            for node in _preorder(roots):
                # a short node's summary is its own text, as in the reference
                if node.spans is None and node.tokens < summary_tokens:
                    node.summary = _clean(node.text(content), None)
                    continue
                if node.spans is not None:
                    text = node.text(content)
                    if estimate_tokens(text) < summary_tokens:
                        node.summary = _clean(text, None)
                        continue
                    del text
                long_nodes.append(node)
            if long_nodes:
                if client is None:
                    from .llm.http import LLMClient

                    client = owned = LLMClient(
                        backend_obj or Backend(), lane="index", limits=limits
                    )
                assert model_name is not None
                with run_scope(client) as run_llm:
                    _Summaries(
                        content, llm=run_llm, model=model_name, usage=usage, concurrency=concurrency
                    ).run(long_nodes)
            del long_nodes

        structure = _output(roots, content, add_id=add_id, add_text=add_text)
        result: dict[str, Any] = {"doc_name": doc_name}
        if description:
            text_desc = ""
            if structure:
                if client is None:
                    from .llm.http import LLMClient

                    client = owned = LLMClient(
                        backend_obj or Backend(), lane="index", limits=limits
                    )
                assert model_name is not None
                with run_scope(client) as run_llm:
                    text_desc = generate_description(
                        structure,
                        llm=run_llm,
                        model=model_name,
                        usage=usage,
                        max_input_chars=limits.max_description_input_chars,
                    )
            result["doc_description"] = text_desc
        result["line_count"] = line_count
        result["structure"] = structure
        return result
    finally:
        if owned is not None:
            owned.close()


def _output(
    roots: list[_Heading], content: str, *, add_id: bool, add_text: bool
) -> list[dict[str, Any]]:
    """Output nodes in key order title, node_id, line_num, summary, text, nodes."""
    out: list[dict[str, Any]] = []
    counter = 0
    stack: list[tuple[_Heading, list[dict[str, Any]]]] = [(n, out) for n in reversed(roots)]
    while stack:
        node, dest = stack.pop()
        item: dict[str, Any] = {"title": node.title}
        if add_id:
            item["node_id"] = str(counter).zfill(4)
            counter += 1
        item["line_num"] = node.line_num
        if node.summary is not None:
            item["summary"] = node.summary
        if add_text:
            item["text"] = node.text(content)
        dest.append(item)
        if node.kids:
            kids: list[dict[str, Any]] = []
            item["nodes"] = kids
            stack.extend((k, kids) for k in reversed(node.kids))
    return out
