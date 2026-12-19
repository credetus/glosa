# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Post-processing of a flash extraction into an indexable tree (no model calls)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["FLAT_TREE_MAX_NODES", "UNTITLED", "clean_titles", "flash_rejection_reason", "prepare_structure"]

# A flat "one node per page" fallback tree larger than this is refused: it
# carries no structure worth indexing, and standard mode should build one.
FLAT_TREE_MAX_NODES = 10

#: Title given to a node whose title is empty once cleaned.
UNTITLED = "(untitled)"


class _PageLines(Sequence):
    """``lines[i]`` = the stripped non-empty lines of page i+1, split on demand."""

    __slots__ = ("_cache", "_pages")

    def __init__(self, pages: Sequence[str]) -> None:
        self._pages = pages
        self._cache: dict[int, list[str]] = {}

    def __len__(self) -> int:
        return len(self._pages)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self._pages)))]
        n = len(self._pages)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("page index out of range")
        hit = self._cache.get(index)
        if hit is None:
            from ..optimize import page_lines

            hit = page_lines(self._pages[index])
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[index] = hit
        return hit


def _page_nodes(page_texts: Sequence[str]) -> list[dict]:
    """One node per page, so every page is reachable; [] when no page carries text."""
    if not any((text or "").strip() for text in page_texts):
        return []
    return [
        {"title": f"Page {index}", "node_id": "", "start_index": index, "end_index": index}
        for index in range(1, len(page_texts) + 1)
    ]


def _add_preface(structure: list[dict], lines: Sequence[list[str]]) -> None:
    """The pages before a hierarchy that starts late become a Preface node, as in
    standard mode. It runs onto the first section's page unless that heading opens it."""
    from ..optimize import heading_at_page_start

    first = structure[0]
    opens = first["start_index"] <= len(lines) and heading_at_page_start(
        lines, first["start_index"], first["title"])
    structure.insert(0, {"title": "Preface", "start_index": 1,
                         "end_index": first["start_index"] - (1 if opens else 0)})


def clean_titles(structure: list[dict], max_title_chars: int = 300) -> list[dict]:
    """Clean every title in place with :func:`glosa.text.clean_title`.

    Control, bidi and surrogate characters go, whitespace is collapsed and a
    title longer than ``max_title_chars`` is cut (ending in "…"); a title left
    empty becomes :data:`UNTITLED`. An intro child keeps its form,
    ``"<cleaned parent title> (intro)"``, so it is still recognised as one.
    Returns ``structure``.
    """
    from ..text import clean_title
    from ..tree import intro_title, iter_with_parent

    parents: dict[int, tuple[Any, str]] = {}  # id(parent) -> (raw title, cleaned title)
    for node, parent in iter_with_parent(structure):
        raw = node.get("title")
        known = parents.get(id(parent)) if parent is not None else None
        if (
            known is not None
            and parent is not None
            and node.get("start_index") == parent.get("start_index")
            and raw == intro_title(known[0])
        ):
            cleaned = intro_title(known[1])
        else:
            cleaned = clean_title(raw, max_title_chars) or UNTITLED
        node["title"] = cleaned
        if node.get("nodes"):
            parents[id(node)] = (raw, cleaned)
    return structure


def prepare_structure(result: dict, *, max_title_chars: int = 300) -> tuple[list[dict], str]:
    """The indexable tree and its source for an ``extract_toc`` result.

    * Titles are cleaned (:func:`clean_titles`, at most ``max_title_chars``).
    * No hierarchy: one ``"Page N"`` node per page (source ``"pages"``), or
      ``[]`` with source ``"unreadable"`` when no page carries text.
    * A hierarchy that starts after page 1 gets a ``Preface`` node for the
      pages before it (and the first section's page unless its heading opens it).
    * A parent whose first child starts on a later page gets an intro child
      ``"<parent title> (intro)"`` for the pages before it.
    * Node ids are written in preorder (``"0000"``, ``"0001"``, ...).

    The structure list in ``result`` is updated in place and returned.
    """
    from ..optimize import add_intro_nodes
    from ..tree import write_node_id

    page_texts = result.get("page_texts") or []
    structure = result.get("structure") or []
    toc_source = result.get("toc_source") or "detected"
    lines = _PageLines(page_texts)
    if structure:
        clean_titles(structure, max_title_chars)
    if not structure:
        structure = _page_nodes(page_texts)
        toc_source = "pages" if structure else "unreadable"
    elif structure[0]["start_index"] > 1:
        _add_preface(structure, lines)
    if structure:
        add_intro_nodes(structure, lines)
        write_node_id(structure)
    return structure, toc_source


def flash_rejection_reason(structure: list[dict], toc_source: str) -> str | None:
    """Why the flash result should be refused, or None to accept it."""
    if toc_source == "unreadable":
        return ("Flash mode found no text layer in this PDF (scanned or "
                "image-only); run OCR before indexing it.")
    if toc_source == "pages" and len(structure) > FLAT_TREE_MAX_NODES:
        return (f"Flash mode found no layout structure in this document "
                f"({len(structure)} pages); try mode='standard', which builds "
                "the structure with the model.")
    if not structure:
        return ("Flash mode could not extract a structure from this PDF; "
                "try mode='standard', which builds the structure with the model.")
    return None
