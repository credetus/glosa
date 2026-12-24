# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Tree helpers: node ids, iteration, own pages, output shaping, outlines, printing.

A tree is a list of node dicts (see the canonical node schema in the package
docs): ``{"title", "node_id", "start_index", "end_index", "key_items"?,
"summary"?, "nodes"?}`` with 1-based inclusive page ranges, where a parent's
range covers its whole subtree.

Every walk here is iterative and refuses trees nested deeper than
:data:`MAX_DEPTH` levels, so a malformed or cyclic tree raises
:class:`~glosa.errors.InvalidInputError` instead of exhausting the stack.
Stdlib only and cheap to import.
"""

from __future__ import annotations

import sys
import textwrap
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import groupby
from typing import Any, TextIO, TypeGuard

from .errors import GlosaError, InvalidInputError

__all__ = [
    "INTERNAL_KEYS",
    "INTRO_SUFFIX",
    "MAX_DEPTH",
    "OUTPUT_KEYS",
    "check_page_bounds",
    "cover_subtree_ranges",
    "flat_outline_text",
    "get_node",
    "get_node_map",
    "get_node_parent",
    "get_node_path",
    "intro_title",
    "is_intro",
    "iter_nodes",
    "iter_with_depth",
    "iter_with_parent",
    "join_pages",
    "join_texts",
    "max_depth",
    "node_count",
    "outline_headings",
    "outline_text",
    "own_pages",
    "own_text",
    "print_tree",
    "print_wrapped",
    "remove_fields",
    "strip_internal_keys",
    "structure_for_output",
    "write_node_id",
]

Node = dict[str, Any]

#: Deepest nesting any walk accepts (top-level nodes are depth 0).
MAX_DEPTH = 64
#: Canonical key order of an output node.
OUTPUT_KEYS = (
    "title",
    "node_id",
    "start_index",
    "end_index",
    "key_items",
    "summary",
    "text",
    "nodes",
)
#: Bookkeeping keys the optimize/summary passes may leave on nodes.
INTERNAL_KEYS = ("_same_page",)
#: Title suffix of the synthetic node holding a parent's opening pages.
INTRO_SUFFIX = " (intro)"

# remove_fields copies arbitrary dict/list data: a node level is two containers.
_MAX_DATA_DEPTH = 4 * MAX_DEPTH


# --------------------------------------------------------------------------- walks


def _roots(tree: Any) -> Sequence[Any]:
    if isinstance(tree, dict):
        return (tree,)
    if isinstance(tree, (list, tuple)):
        return tree
    raise TypeError(f"tree must be a list of nodes or a node dict, got {type(tree).__name__}")


def _kids(node: Any) -> Sequence[Any]:
    if not isinstance(node, dict):
        raise InvalidInputError(f"tree nodes must be dicts, got {type(node).__name__}")
    kids = node.get("nodes")
    if not kids:
        return ()
    if not isinstance(kids, (list, tuple)):
        raise InvalidInputError("a node's 'nodes' must be a list")
    return kids


def _too_deep() -> InvalidInputError:
    return InvalidInputError(f"tree is nested deeper than {MAX_DEPTH} levels")


def iter_with_depth(tree: Any) -> Iterator[tuple[Node, int]]:
    """Yield ``(node, depth)`` in preorder (document order); top-level nodes are depth 0."""
    stack: list[tuple[Any, int]] = [(n, 0) for n in reversed(_roots(tree))]
    while stack:
        node, depth = stack.pop()
        kids = _kids(node)  # also checks that node is a dict
        yield node, depth
        if kids:
            if depth + 1 >= MAX_DEPTH:
                raise _too_deep()
            stack.extend((c, depth + 1) for c in reversed(kids))


def iter_with_parent(tree: Any) -> Iterator[tuple[Node, Node | None]]:
    """Yield ``(node, parent)`` in preorder; top-level nodes have parent None."""
    stack: list[tuple[Any, Any, int]] = [(n, None, 0) for n in reversed(_roots(tree))]
    while stack:
        node, parent, depth = stack.pop()
        kids = _kids(node)
        yield node, parent
        if kids:
            if depth + 1 >= MAX_DEPTH:
                raise _too_deep()
            stack.extend((c, node, depth + 1) for c in reversed(kids))


def iter_nodes(tree: Any) -> Iterator[Node]:
    """Yield every node in preorder (document order). The nodes themselves, not copies."""
    for node, _ in iter_with_depth(tree):
        yield node


def node_count(tree: Any) -> int:
    """Number of nodes in the tree."""
    return sum(1 for _ in iter_with_depth(tree))


def max_depth(tree: Any) -> int:
    """Number of levels: 0 for an empty tree, 1 when there are only top-level nodes."""
    deepest = -1
    for _, depth in iter_with_depth(tree):
        if depth > deepest:
            deepest = depth
    return deepest + 1


def write_node_id(tree: Any, start: int = 0) -> int:
    """Number every node in preorder as ``"0000"``, ``"0001"``, ... and return the next free number."""
    n = start
    for node in iter_nodes(tree):
        node["node_id"] = str(n).zfill(4)
        n += 1
    return n


# --------------------------------------------------------------------------- intro nodes


def intro_title(title: Any) -> str:
    """Title of a parent's intro node: ``"<title> (intro)"`` (``"Intro"`` for an untitled parent)."""
    text = (title or "").strip() if isinstance(title, str) or title is None else str(title).strip()
    if text and not text.endswith(INTRO_SUFFIX):
        text += INTRO_SUFFIX
    return text or "Intro"


def is_intro(parent: Node, child: Node) -> bool:
    """Whether ``child`` is the intro node holding ``parent``'s opening pages."""
    return child.get("start_index") == parent.get("start_index") and child.get(
        "title"
    ) == intro_title(parent.get("title"))


# --------------------------------------------------------------------------- pages


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def own_pages(node: Node) -> tuple[int, int] | None:
    """First and last page of the node's OWN text, or None when it has none.

    A leaf owns ``start_index..end_index``. A parent owns its pages up to and
    including the page its first child starts on (that child's heading may sit
    mid-page), and nothing when its first child is its intro node.
    """
    start, end = node.get("start_index"), node.get("end_index")
    if not _is_int(start) or not _is_int(end):
        return None
    kids = node.get("nodes") or ()
    if kids:
        first = kids[0]
        if not isinstance(first, dict) or is_intro(node, first):
            return None
        first_start = first.get("start_index")
        if _is_int(first_start):
            end = min(end, first_start)
    if end < start:
        return None
    return start, end


def join_texts(texts: Iterable[str | None]) -> str:
    """Page texts in a row, each on a new line (a page's text usually ends without one)."""
    out: list[str] = []
    for text in texts:
        if text:
            if out and not out[-1].endswith("\n"):
                out.append("\n")
            out.append(text)
    return "".join(out)


def join_pages(page_texts: Sequence[str], start: int, end: int) -> str:
    """Text of pages ``start..end`` (1-based, inclusive; out-of-range pages are skipped), joined
    by :func:`join_texts`."""
    lo = max(1, start)
    hi = min(end, len(page_texts))
    if hi < lo:
        return ""
    return join_texts(page_texts[i] for i in range(lo - 1, hi))


def own_text(node: Node, page_texts: Sequence[str]) -> str:
    """The node's own text (see :func:`own_pages`), or ``""``."""
    span = own_pages(node)
    return join_pages(page_texts, span[0], span[1]) if span else ""


def check_page_bounds(tree: Any, page_count: int) -> None:
    """Raise :class:`GlosaError` unless every node's pages lie within ``1..page_count``."""
    if not _is_int(page_count) or page_count < 0:
        raise InvalidInputError("page_count must be a non-negative integer")
    for node in iter_nodes(tree):
        start, end = node.get("start_index"), node.get("end_index")
        if not _is_int(start) or not _is_int(end):
            raise GlosaError(
                "the extracted structure has a node without an integer page range",
                code="BAD_STRUCTURE",
            )
        if not (1 <= start <= page_count and 1 <= end <= page_count):
            raise GlosaError(
                f"the extracted structure references pages {start}-{end} outside the "
                f"document's {page_count} pages",
                code="BAD_STRUCTURE",
            )


def cover_subtree_ranges(tree: Any) -> Any:
    """Widen every parent's range to cover its whole subtree (in place); returns ``tree``."""
    for node in reversed(list(iter_nodes(tree))):  # descendants before ancestors
        kids = node.get("nodes") or ()
        if kids:
            node["start_index"] = min([node["start_index"], *(c["start_index"] for c in kids)])
            node["end_index"] = max([node["end_index"], *(c["end_index"] for c in kids)])
    return tree


def strip_internal_keys(tree: Any) -> Any:
    """Remove the optimize/summary bookkeeping keys (``_same_page``) in place; returns ``tree``."""
    for node in iter_nodes(tree):
        for key in INTERNAL_KEYS:
            node.pop(key, None)
    return tree


# --------------------------------------------------------------------------- output


def structure_for_output(
    tree: Any,
    *,
    summary: bool,
    text_for: Callable[[Node], str] | None = None,
) -> list[Node]:
    """A new tree in canonical key order, built in one preorder pass.

    Keys: title, node_id, start_index, end_index, key_items (only when
    non-empty), summary (only with ``summary=True`` and when present), text
    (only with ``text_for``, called once per node in document order) and
    nodes (only when the node has children). Other keys are dropped.
    """
    out: list[Node] = []
    stack: list[tuple[Any, list[Node], int]] = [(n, out, 0) for n in reversed(_roots(tree))]
    while stack:
        node, dest, depth = stack.pop()
        kids = _kids(node)
        item: Node = {
            "title": node.get("title", ""),
            "node_id": node.get("node_id"),
            "start_index": node.get("start_index"),
            "end_index": node.get("end_index"),
        }
        key_items = node.get("key_items")
        if key_items:
            item["key_items"] = list(key_items)
        if summary:
            value = node.get("summary")
            if value is not None:
                item["summary"] = value
        if text_for is not None:
            item["text"] = text_for(node)
        dest.append(item)
        if kids:
            if depth + 1 >= MAX_DEPTH:
                raise _too_deep()
            children: list[Node] = []
            item["nodes"] = children
            stack.extend((c, children, depth + 1) for c in reversed(kids))
    return out


def remove_fields(
    data: Any, fields: Iterable[str] | str = ("text",), max_len: int | None = None
) -> Any:
    """A copy of nested dicts/lists without the given keys.

    With ``max_len``, strings longer than that are cut and suffixed with
    ``"..."``. Other values are shared, not copied.
    """
    drop = frozenset((fields,) if isinstance(fields, str) else fields)

    def leaf(value: Any) -> Any:
        if max_len is not None and isinstance(value, str) and len(value) > max_len:
            return value[:max_len] + "..."
        return value

    if not isinstance(data, (dict, list)):
        return leaf(data)
    root: Any = {} if isinstance(data, dict) else []
    stack: list[tuple[Any, Any, int]] = [(data, root, 0)]
    while stack:
        src, dst, depth = stack.pop()
        if depth >= _MAX_DATA_DEPTH:
            raise InvalidInputError(f"data is nested deeper than {_MAX_DATA_DEPTH} levels")
        is_dict = isinstance(src, dict)
        for key, value in src.items() if is_dict else enumerate(src):
            if is_dict and key in drop:
                continue
            new: Any
            if isinstance(value, dict):
                new = {}
                stack.append((value, new, depth + 1))
            elif isinstance(value, list):
                new = []
                stack.append((value, new, depth + 1))
            else:
                new = leaf(value)
            if is_dict:
                dst[key] = new
            else:
                dst.append(new)
    return root


# --------------------------------------------------------------------------- lookup


def _require_node_tree(tree: Any) -> None:
    if not (isinstance(tree, list) or (isinstance(tree, dict) and "node_id" in tree)):
        raise TypeError(
            "tree must be a node list such as get_document_structure(doc_id) or "
            f"get_tree(doc_id), got {type(tree).__name__}"
        )


def _require_node_id(node_id: Any) -> None:
    if not isinstance(node_id, str):
        raise TypeError(f"node_id must be a str like '0007', got {type(node_id).__name__}")


def get_node_path(tree: Any, node_id: str) -> list[Node]:
    """``[top-level ancestor, ..., node]`` for ``node_id``, or ``[]`` when absent."""
    _require_node_tree(tree)
    _require_node_id(node_id)
    path: list[Node] = []
    for node, depth in iter_with_depth(tree):
        del path[depth:]
        path.append(node)
        if node.get("node_id") == node_id:
            return list(path)
    return []


def get_node(tree: Any, node_id: str) -> Node | None:
    """The node with ``node_id`` (the first in document order), or None."""
    _require_node_tree(tree)
    _require_node_id(node_id)
    for node in iter_nodes(tree):
        if node.get("node_id") == node_id:
            return node
    return None


def get_node_parent(tree: Any, node_id: str) -> Node | None:
    """The parent of ``node_id``; None for a top-level or absent node."""
    path = get_node_path(tree, node_id)
    return path[-2] if len(path) > 1 else None


def get_node_map(tree: Any) -> dict[str, Node]:
    """``{node_id: node}`` for every node that has a node_id."""
    _require_node_tree(tree)
    return {node["node_id"]: node for node in iter_nodes(tree) if node.get("node_id")}


# --------------------------------------------------------------------------- outline


def outline_headings(tree: Any) -> list[dict[str, Any]]:
    """The tree's headings in document order: ``{"title", "level" (1 = top), "page" (start_index)}``."""
    return [
        {"title": node.get("title", ""), "level": depth + 1, "page": node.get("start_index")}
        for node, depth in iter_with_depth(tree)
    ]


def _heading_title(heading: dict[str, Any]) -> str:
    title = heading.get("title")
    return " ".join(("" if title is None else str(title)).split())


def outline_text(headings: Iterable[dict[str, Any]], flat: bool = False) -> str:
    """Render headings as text: one ``"<title> p.N"`` line each, indented 4 spaces per level below 1.

    ``flat=True`` gives :func:`flat_outline_text` instead.
    """
    if flat:
        return flat_outline_text(headings)
    return "\n".join(
        "    " * (h["level"] - 1) + f"{_heading_title(h)} p.{h['page']}" for h in headings
    )


def flat_outline_text(headings: Iterable[dict[str, Any]]) -> str:
    """Render headings one line per page run: ``"p.N Title 1|Title 2"``."""
    return "\n".join(
        f"p.{page} " + "|".join(map(_heading_title, group))
        for page, group in groupby(headings, key=lambda h: h["page"])
    )


# --------------------------------------------------------------------------- printing


def print_tree(
    tree: Any,
    exclude_fields: Iterable[str] | None = None,
    indent: int = 0,
    *,
    file: TextIO | None = None,
) -> None:
    """Print an outline: ``'  '*depth + '[node_id] title  —  summary[:60]...'`` per node.

    With ``exclude_fields`` it pretty-prints the tree without those fields
    instead (strings cut to 40 characters).
    """
    out = file if file is not None else sys.stdout
    if exclude_fields is not None:
        from pprint import pprint

        pprint(
            remove_fields(tree, exclude_fields, max_len=40), stream=out, sort_dicts=False, width=100
        )
        return
    for node, depth in iter_with_depth(tree):
        summary = node.get("summary") or node.get("prefix_summary") or ""
        if not isinstance(summary, str):
            summary = str(summary)
        tail = f"  \u2014  {summary[:60]}..." if summary else ""
        print(
            "  " * (indent + depth) + f"[{node.get('node_id', '?')}] {node.get('title', '')}{tail}",
            file=out,
        )


def print_wrapped(text: str, width: int = 100, *, file: TextIO | None = None) -> None:
    """Print ``text`` with each line wrapped to ``width`` columns."""
    out = file if file is not None else sys.stdout
    for line in (text or "").splitlines():
        print(textwrap.fill(line, width=width), file=out)
