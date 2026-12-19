# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Citation tags in answers: parse them, resolve them to documents, render them as links.

An answer written under ``citation_prompt("xml")`` cites its sources with tags
such as ``<cite doc="Q3 Report.pdf" page="12"/>``. This module reads those tags
(tolerating the usual model slips: single or curly quotes, spaces around ``=``,
unquoted values, upper-case names, a ``<cite ...>inner</cite>`` pair, a page
range or list, where the first page counts) and turns them into numbered
links.

The markdown style (``[name, p. N]``) is prose for readers and is not parsed.
Stdlib only; every pattern is linear in the input size.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import Any

from .errors import InvalidInputError

__all__ = [
    "ANCHOR_PREFIX",
    "LINK_STYLES",
    "get_citations",
    "parse_citations",
    "resolve_citations",
]

ANCHOR_PREFIX = "glosa-citation-"
LINK_STYLES = ("markdown", "plain", "strip")

# The opening tag: "<cite" + a separator, then everything up to the first ">"
# (a "<" ends the attempt, so a scan never runs past the next tag).
_OPEN_RE = re.compile(r"<cite(?=[\s/>])([^<>]*)>", re.IGNORECASE)
# Inner text and the closing tag right after a non-self-closing opening tag.
_CLOSE_RE = re.compile(r"([^<>]*)</cite\s*>", re.IGNORECASE)
_ATTR_RE = re.compile(
    r"""(?<![\w-])([A-Za-z_][\w-]*)\s*=\s*"""
    r"""(?:"([^"]*)"|'([^']*)'|\u201c([^\u201d]*)\u201d|([^\s"'\u201c\u201d=<>/]+))"""
)
# The first page number of a page value: "12", "12-14", "12, 14", "p. 12", "page 12".
_PAGE_RE = re.compile(
    r"\s*(?:(?:pages?|pp?|pg)\.?\s*)?#?\s*(\d{1,9})(?!\d)", re.IGNORECASE | re.ASCII
)
_DOC_KEYS = ("doc", "document")
_PAGE_KEYS = ("page", "pages")
_QUOTES = "\"'`\u2018\u2019\u201c\u201d"


def _attributes(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in _ATTR_RE.finditer(text):
        key = m.group(1).lower()
        if key in attrs:
            continue  # the first occurrence wins
        for value in m.group(2, 3, 4, 5):
            if value is not None:
                attrs[key] = value
                break
    return attrs


def _citation_of(attr_text: str) -> tuple[str, int] | None:
    """``(doc, page)`` named by a tag's attributes, or None (no document / no positive page)."""
    attrs = _attributes(attr_text)
    doc = next((attrs[k] for k in _DOC_KEYS if k in attrs), "").strip()
    page_text = next((attrs[k] for k in _PAGE_KEYS if k in attrs), "")
    # A page value is short; the bound keeps the match constant-time on hostile input.
    m = _PAGE_RE.match(page_text.lstrip()[:64])
    if not doc or m is None:
        return None
    page = int(m.group(1))
    return (doc, page) if page > 0 else None


def _tags(text: str) -> Iterator[tuple[int, int, tuple[str, int] | None, str]]:
    """``(start, end, citation, inner)`` per ``<cite ...>`` tag, in order.

    ``end`` covers the inner text and ``</cite>`` when the tag is not self-closing
    and a closing tag follows; ``citation`` is None for a tag that names no
    document or no positive page.
    """
    pos = 0
    while True:
        m = _OPEN_RE.search(text, pos)
        if m is None:
            return
        attr_text = m.group(1)
        end = m.end()
        inner = ""
        if not attr_text.rstrip().endswith("/"):
            close = _CLOSE_RE.match(text, end)
            if close is not None:
                inner = close.group(1)
                end = close.end()
        yield m.start(), end, _citation_of(attr_text), inner
        pos = end


def _check_text(text: Any) -> str:
    if not isinstance(text, str):
        raise InvalidInputError(
            f"text must be a str (the answer with its citation tags), not {type(text).__name__}"
        )
    return text


def parse_citations(text: str) -> list[dict[str, Any]]:
    """The citations in ``text``: ``[{"doc": str, "page": int}, ...]``.

    In order of first appearance and de-duplicated by ``(doc, page)``. ``doc`` is
    the name as written (surrounding whitespace removed); ``page`` is the first
    page of the tag's page value. Tags without a document or a positive page are
    ignored.

    Raises:
        InvalidInputError: ``text`` is not a str.
    """
    text = _check_text(text)
    seen: set[tuple[str, int]] = set()
    found: list[dict[str, Any]] = []
    for _, _, citation, _ in _tags(text):
        if citation is not None and citation not in seen:
            seen.add(citation)
            found.append({"doc": citation[0], "page": citation[1]})
    return found


def _candidates(doc: str) -> Iterator[str]:
    """Names to try for a cited document, most literal first."""
    yield doc
    unquoted = doc.strip(_QUOTES).strip()
    if unquoted and unquoted != doc:
        yield unquoted
    if "&" in doc:  # HTML-escaped by the model (&amp; &quot; ...): tried after the literal name
        import html

        unescaped = html.unescape(doc).strip()
        if unescaped and unescaped != doc:
            yield unescaped
            stripped = unescaped.strip(_QUOTES).strip()
            if stripped and stripped != unescaped:
                yield stripped
    base = re.split(r"[/\\]", unquoted or doc)[-1].strip()
    if base and base != doc and base != unquoted:
        yield base  # a cited path matches by its file name


def _resolver(resolve: Callable[[str], str | None] | None) -> Callable[[str], str | None]:
    cache: dict[str, str | None] = {}

    def lookup(doc: str) -> str | None:
        if doc in cache:
            return cache[doc]
        result: str | None = None
        if resolve is not None:
            tried: set[str] = set()
            for name in _candidates(doc):
                if name in tried:
                    continue
                tried.add(name)
                result = resolve(name) or None
                if result is not None:
                    break
        cache[doc] = result
        return result

    return lookup


def get_citations(
    text: str, *, resolve: Callable[[str], str | None] | None = None
) -> list[dict[str, Any]]:
    """:func:`parse_citations` plus ``"doc_id"`` for each citation.

    ``resolve(name) -> doc_id | None`` maps a cited document name to an id; it is
    called at most a few times per distinct name (the name as written, then
    without stray quotes, HTML-unescaped, and its last path component).
    ``doc_id`` is None when there is no resolver or no match. Exceptions from
    ``resolve`` propagate.
    """
    lookup = _resolver(resolve)
    return [{**c, "doc_id": lookup(c["doc"])} for c in parse_citations(text)]


def _link(style: str, index: int) -> str:
    if style == "markdown":
        return f"[[{index}]](#{ANCHOR_PREFIX}{index:02d})"
    if style == "plain":
        return f"[{index}]"
    return ""


def resolve_citations(
    text: str,
    *,
    resolve: Callable[[str], str | None] | None = None,
    style: str = "markdown",
) -> tuple[str, list[dict[str, Any]]]:
    """Replace citation tags with numbered links; return ``(new_text, citations)``.

    Each distinct ``(doc, page)`` gets one number, so a repeated citation reuses
    it. ``style``:

    * ``"markdown"``: ``[[1]](#glosa-citation-01)``;
    * ``"plain"``: ``[1]``;
    * ``"strip"``: the tag is removed.

    The inner text of a ``<cite ...>inner</cite>`` pair is kept after the link.
    Tags that name no document or page are left as written. Each citation is
    ``{"anchor": "glosa-citation-01", "index": 1, "doc", "page", "doc_id"}``.

    Raises:
        InvalidInputError: ``text`` is not a str, or an unknown ``style``.
    """
    text = _check_text(text)
    if style not in LINK_STYLES:
        raise InvalidInputError(f"style must be one of {', '.join(LINK_STYLES)}")
    entries = get_citations(text, resolve=resolve)
    if not entries:
        return text, []
    number = {(e["doc"], e["page"]): i for i, e in enumerate(entries, 1)}
    out: list[str] = []
    pos = 0
    for start, end, citation, inner in _tags(text):
        index = number.get(citation) if citation is not None else None
        if index is None:
            continue
        out.append(text[pos:start])
        out.append(_link(style, index))
        out.append(inner)
        pos = end
    out.append(text[pos:])
    citations = [
        {"anchor": f"{ANCHOR_PREFIX}{i:02d}", "index": i, **entry}
        for i, entry in enumerate(entries, 1)
    ]
    return "".join(out), citations
