# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Embedded PDF bookmark (outline dictionary) consumption.

Gated behind ``extract_toc(use_embedded_toc=True)``; with it off this module
is never imported.

Bookmarks are read with PDFium, validated, and classified into tiers:

  * FULL      deep and dense enough to be the frame: the bookmark tree
              replaces the detected hierarchy, then detected sections it
              lacks are grafted back in by page range, after dropping
              recurring-label and overlong-title noise.
  * SKELETON  coarse but reliable (typically chapter-only): top-level
              entries pin the chapter frame and detected nodes are
              re-hung under them by page range. With page text available,
              deeper sparse entries are verified against it and filled
              in, and a detected title that disagrees with a same-page
              entry is repaired from the bookmark string (bookmark
              titles never pass through text extraction, so they are
              immune to its garbling).
  * IGNORE    absent or untrustworthy (non-monotonic targets, generic
              "Page 12"-style titles, near-empty, or an enumeration:
              most titles collapse to one template plus a counter, like
              per-page labels or file-name codes): detection stands.
              Templates whose word is a numbering unit ("Chapter N",
              "Part N") are real if coarse frames, not enumerations.

Title comparisons everywhere use a normalized key: lowercased, LaTeX
spans dropped, punctuation stripped, and roman-numeral tokens converted
to digits, so "II. The General Assembly" and "2. The General Assembly"
compare equal. Displayed titles are never rewritten by normalization.

A detected heading is matched against every bookmark that starts on its
page or the page before, not only the last one (see ``_matching_anchor``),
and on the page before, a section number in front of the bookmark's title
still counts as the same heading. pageindex compared it with the last
bookmark only, and across pages required the exact title, so where several
sections start on one page, as in most papers, or a bookmark targets the
page before its numbered heading, the heading was filed under the wrong
bookmark as a duplicate. The outlines differ from pageindex's on purpose
there (tests/golden/README.md, "Deliberate deviations").

Section boundary semantics: a bookmark target carries no reliable
on-page position, so a section runs onto the page where the next entry
starts (the boundary page is shared; slack, never truncation). Parent
``end_index`` is then promoted to the subtree maximum, the same union
semantics the detected-outline output layer uses.
"""

from __future__ import annotations

import bisect
import difflib
import re
from collections import Counter
from typing import Any, Optional

from ..errors import is_foreign
from ._guard import stage_failed
from ._limits import cap_title

IGNORE, SKELETON, FULL = 1, 2, 3

# Same-page titles at or above this similarity refer to the same section.
_REPAIR_SIMILARITY = 0.7

# A detected heading is compared with at most this many of the bookmarks that
# start on its page (the nearest ones), so a page carrying thousands of
# bookmarks costs linear time.
_SAME_PAGE_SCAN = 64

# Backfill noise filters: a normalized title recurring this often across the
# detected tree is a running label, not a section; a title longer than this
# is a paragraph lead picked up as a heading.
_BACKFILL_DUP_MIN = 3
_BACKFILL_MAX_TITLE = 100

_GENERIC_TITLE = re.compile(
    r"^(?:(?:page|slide|folie|document\s+page)\s*)?\d+$", re.IGNORECASE
)
_LATEX_SPAN = re.compile(r"\$.*?\$")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_ROMAN = re.compile(r"m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_DIGIT_RUN = re.compile(r"[0-9]+")
# A section number as it reads after _normalize_title: "5.4." -> "54",
# "B." -> "b", "A.1" -> "a1", "III." -> "3".
_SECTION_NUMBER = re.compile(r"[a-z]?[0-9]*")
_ROMAN_EXCLUDED = frozenset({"di", "div", "li", "liv", "mi", "mix", "xi"})

# Words that number a CONTENT unit: a majority template built on one of
# these ("Chapter N") is a genuine coarse frame, not a filing enumeration.
_CONTENT_UNITS = frozenset({
    "chapter", "chap", "ch", "part", "pt", "section", "sec", "book",
    "appendix", "unit", "lesson",
    "章", "部", "节", "篇", "卷", "第章", "第部", "第节", "第篇", "第卷",
})


def _roman_to_arabic(token: str) -> str:
    total = 0
    prev = 0
    for char in reversed(token):
        value = _ROMAN_VALUES[char]
        total = total - value if value < prev else total + value
        prev = max(prev, value)
    return str(total)


def _is_roman(token: str) -> bool:
    return bool(_ROMAN.fullmatch(token)) and token not in _ROMAN_EXCLUDED


def _normalize_title(title: str) -> str:
    tokens = _TOKEN.findall(_LATEX_SPAN.sub("", title.lower()))
    return "".join(
        _roman_to_arabic(token) if _is_roman(token) else token
        for token in tokens
    )


def _title_template(title: str) -> str:
    """Collapse every counter (digit run or roman token) to ``#``."""
    tokens = _TOKEN.findall(_LATEX_SPAN.sub("", title.lower()))
    return "".join(
        "#" if _is_roman(token) else _DIGIT_RUN.sub("#", token)
        for token in tokens
    )


def read_bookmarks(
    pdf: Any, max_entries: Optional[int] = None, max_title_chars: Optional[int] = None,
) -> list[dict]:
    """Extract raw bookmark entries of the open ``pypdfium2.PdfDocument`` as {title, level, page}, all 1-based.

    Returns [] when the document has no outline or the outline is unreadable
    (any error, logged without its content); the caller treats both as
    IGNORE. The document is left open. At most ``max_entries`` outline items
    are visited (None: no cap); pypdfium2 bounds the depth (15 levels) and
    stops at circular references. A title longer than ``max_title_chars``
    (after stripping) is cut to that length, ending in "…".
    """
    try:
        entries = []
        for visited, item in enumerate(pdf.get_toc()):
            if max_entries is not None and visited >= max_entries:
                break
            if hasattr(item, "get_dest"):
                dest = item.get_dest()
                page_idx = dest.get_index() if dest else None
                title = item.get_title()
            else:
                page_idx, title = item.page_index, item.title
            if page_idx is None:
                continue
            title = (title or "").strip()
            if not title:
                continue
            entries.append(
                {"title": cap_title(title, max_title_chars), "level": item.level + 1, "page": page_idx + 1}
            )
        return entries
    except Exception as exc:
        if is_foreign(exc):
            raise
        stage_failed("bookmark reading", exc, "the bookmarks are ignored")
        return []


def validate_bookmarks(entries: list[dict], n_pages: int) -> list[dict]:
    """Drop unusable entries, then re-stack levels over the survivors.

    Bookmarks must walk forward through the document: an entry whose
    target page precedes an earlier entry's is dropped. Level re-stacking
    (position in the pruned ancestor stack) closes the nesting gaps the
    drops leave behind.
    """
    kept = []
    last_page = 0
    for entry in entries:
        if not 1 <= entry["page"] <= n_pages:
            continue
        if entry["page"] < last_page:
            continue
        kept.append(entry)
        last_page = entry["page"]

    out = []
    stack: list[int] = []
    for entry in kept:
        while stack and stack[-1] >= entry["level"]:
            stack.pop()
        stack.append(entry["level"])
        out.append({"title": entry["title"], "level": len(stack), "page": entry["page"]})
    return out


def classify_bookmarks(entries: list[dict], n_pages: int) -> int:
    """Pick the consumption tier for a validated bookmark set.

    Beyond the generic-title and duplicate checks, a set where most
    titles collapse to a single template with a counter is a filing
    enumeration (per-page labels, file-name codes) and is ignored --
    unless the template is one content-numbering word ("Chapter N"),
    which is a genuine coarse frame.
    """
    if len(entries) < 3:
        return IGNORE
    generic = sum(1 for entry in entries if _GENERIC_TITLE.match(entry["title"]))
    if 2 * generic >= len(entries):
        return IGNORE
    templates = Counter(_title_template(entry["title"]) for entry in entries)
    top_template, top_count = templates.most_common(1)[0]
    if ("#" in top_template and 2 * top_count >= len(entries)
            and (top_template.count("#") >= 2
                 or top_template.replace("#", "") not in _CONTENT_UNITS)):
        return IGNORE
    distinct = {_normalize_title(entry["title"]) for entry in entries}
    if 4 * len(distinct) <= len(entries):
        return IGNORE
    max_level = max(entry["level"] for entry in entries)
    if max_level >= 2 and len(entries) >= max(6, n_pages // 20):
        return FULL
    return SKELETON


def _preorder(nodes: list[dict]) -> list[dict]:
    """Every node of a dict tree in preorder, by an explicit stack (no recursion)."""
    flat: list[dict] = []
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        flat.append(node)
        children = node.get("nodes")
        if children:
            stack.extend(reversed(children))
    return flat


def copy_tree(nodes: list[dict]) -> list[dict]:
    """A copy of a dict tree: every node dict and ``nodes`` list is new (values are shared)."""
    copies: list[dict] = []
    stack = [(nodes, copies)]
    while stack:
        source, target = stack.pop()
        for node in source:
            clone = dict(node)
            if "nodes" in node:
                clone["nodes"] = []
                stack.append((node["nodes"] or [], clone["nodes"]))
            target.append(clone)
    return copies


def _promote_ends(flat: list[dict]) -> None:
    """Raise each node's ``end_index`` to its subtree maximum; ``flat`` is the tree's preorder.

    In reverse preorder every node comes after all of its descendants, so one
    backwards pass settles the maxima.
    """
    for node in reversed(flat):
        children = node.get("nodes")
        if children:
            node["end_index"] = max(node["end_index"], max(child["end_index"] for child in children))


def _finalize(roots: list[dict], n_pages: int) -> list[dict]:
    """End fill (shared boundary), union promotion, node ids, leaf cleanup."""
    flat = _preorder(roots)

    for index, node in enumerate(flat):
        boundary = flat[index + 1]["start_index"] if index + 1 < len(flat) else n_pages
        node["end_index"] = max(node["start_index"], boundary)

    _promote_ends(flat)

    for index, node in enumerate(flat):
        node["node_id"] = str(index).zfill(4)
        if "nodes" in node and not node["nodes"]:
            del node["nodes"]
    return roots


def _build_bookmark_nodes(entries: list[dict]) -> list[dict]:
    roots: list[dict] = []
    stack: list[dict] = []
    for entry in entries:
        node = {
            "title": entry["title"],
            "node_id": "",
            "start_index": entry["page"],
            "end_index": entry["page"],
            "nodes": [],
        }
        while len(stack) >= entry["level"]:
            stack.pop()
        (stack[-1]["nodes"] if stack else roots).append(node)
        stack.append(node)
    return roots


def bookmarks_to_structure(entries: list[dict], n_pages: int) -> list[dict]:
    """Nest validated entries into the output tree shape."""
    return _finalize(_build_bookmark_nodes(entries), n_pages)


def _numbered(node_norm: str, chapter_norm: str) -> bool:
    """``node_norm`` is ``chapter_norm`` behind a section number ("5.4. Discussion", "B. Details")."""
    prefix = node_norm[: len(node_norm) - len(chapter_norm)]
    return (bool(prefix) and node_norm.endswith(chapter_norm)
            and _SECTION_NUMBER.fullmatch(prefix) is not None)


def _same_heading(node: dict, chapter: dict) -> bool:
    node_norm = _normalize_title(node["title"])
    chapter_norm = _normalize_title(chapter["title"])
    if not node_norm or not chapter_norm:
        return False
    # A bookmark can target the page before its printed title. pageindex
    # required the same title there; a section number in front of it counts
    # too, as on the same page (glosa's deliberate deviation).
    if node["start_index"] == chapter["start_index"] + 1:
        return node_norm == chapter_norm or _numbered(node_norm, chapter_norm)
    if node["start_index"] != chapter["start_index"]:
        return False
    return (node_norm == chapter_norm or node_norm.endswith(chapter_norm)
            or chapter_norm.endswith(node_norm)
            or _similar(node_norm, chapter_norm))


def _subtree_max_start(node: dict) -> int:
    return max(item["start_index"] for item in _preorder([node]))


def _similarity_at_least(a_norm: str, b_norm: str, threshold: float) -> Optional[float]:
    """``difflib.SequenceMatcher(None, a, b).ratio()`` when it is at least ``threshold``, else None.

    ``real_quick_ratio`` and ``quick_ratio`` are upper bounds of ``ratio``
    (same formula, more matches), so pairs they rule out are skipped without
    the quadratic ``ratio``; the outcome is the same as comparing ``ratio``.
    """
    matcher = difflib.SequenceMatcher(None, a_norm, b_norm)
    if matcher.real_quick_ratio() < threshold or matcher.quick_ratio() < threshold:
        return None
    ratio = matcher.ratio()
    return ratio if ratio >= threshold else None


def _similar(a_norm: str, b_norm: str) -> bool:
    return _similarity_at_least(a_norm, b_norm, _REPAIR_SIMILARITY) is not None


def _page_locator(pages: list[int]):
    """A function giving the index of the last ``pages`` value <= its page before the first one above it, or None.

    That is the reference's linear "scan until the first page past the
    target"; when ``pages`` is non-decreasing (validated bookmarks always are)
    it is answered by bisection instead.
    """
    if all(pages[pos] <= pages[pos + 1] for pos in range(len(pages) - 1)):
        def locate(page: int) -> Optional[int]:
            idx = bisect.bisect_right(pages, page) - 1
            return idx if idx >= 0 else None
        return locate

    def scan(page: int) -> Optional[int]:
        idx = None
        for pos, value in enumerate(pages):
            if page >= value:
                idx = pos
            else:
                break
        return idx
    return scan


def _title_in_text(entry: dict, page_norms: list[str]) -> bool:
    """The entry's normalized title appears on its target page or a neighbour."""
    norm = _normalize_title(entry["title"])
    if not norm:
        return False
    page = entry["page"]
    window_start = max(0, page - 2)
    window_end = min(len(page_norms), page + 1)
    return any(norm in page_norms[page_pos]
               for page_pos in range(window_start, window_end))


def _repair_titles(structure: list[dict], entries: list[dict]) -> None:
    """Overwrite garbled extracted titles with same-page bookmark strings.

    Only fires when the two titles are fuzzy-similar but neither is a
    suffix of the other: a suffix pair is the numbering-prefix case, where
    the extracted title is the richer one and must be kept.
    """
    entries_by_page: dict[int, list[dict]] = {}
    for entry in entries:
        entries_by_page.setdefault(entry["page"], []).append(entry)

    # Preorder (a node's title is settled before its children's; each title
    # depends only on its own node).
    for node in _preorder(structure):
        node_norm = _normalize_title(node["title"])
        best, best_ratio = None, _REPAIR_SIMILARITY
        for entry in entries_by_page.get(node["start_index"], ()):
            entry_norm = _normalize_title(entry["title"])
            if not node_norm or not entry_norm:
                continue
            if node_norm.endswith(entry_norm) or entry_norm.endswith(node_norm):
                continue
            ratio = _similarity_at_least(node_norm, entry_norm, best_ratio)
            if ratio is not None:
                best, best_ratio = entry, ratio
        if best is not None:
            node["title"] = best["title"]


def _find_entry_node(root: dict, entry: dict) -> Optional[dict]:
    """Locate a node in ``root``'s subtree that already represents ``entry``."""
    entry_norm = _normalize_title(entry["title"])
    # The first match in preorder, by an explicit stack.
    stack = [root]
    while stack:
        node = stack.pop()
        if abs(node["start_index"] - entry["page"]) <= 1:
            node_norm = _normalize_title(node["title"])
            if entry_norm and node_norm and (
                    node_norm.endswith(entry_norm)
                    or entry_norm.endswith(node_norm)
                    or _similar(node_norm, entry_norm)):
                return node
        children = node.get("nodes")
        if children:
            stack.extend(reversed(children))
    return None


def _start_index(node: dict) -> int:
    return node["start_index"]


def _matching_anchor(
    node: dict, anchors: list[dict], idx: int, hint: Optional[int] = None,
) -> int:
    """Index of the anchor ``node`` belongs to, among those starting on its page or the one before.

    ``idx`` is the last anchor starting on or before the node's page, which
    is the only one pageindex looked at. Anchors are in page order, so the
    ones starting on the node's page or the page before (a bookmark can
    target the page before its printed heading) run contiguously up to
    ``idx``; the nearest ``_SAME_PAGE_SCAN`` of them that are
    ``_same_heading`` as the node are candidates, and the most similar title
    wins (the later anchor on a tie). With no candidate, ``hint`` (the anchor
    the node's detected parent merged into) is kept when it starts on the
    node's own page, else ``idx`` as before.
    """
    first_page = node["start_index"] - 1
    node_norm = _normalize_title(node["title"])
    best, best_ratio = None, -1.0
    stop = max(-1, idx - _SAME_PAGE_SCAN)
    pos = idx
    while pos > stop and anchors[pos]["start_index"] >= first_page:
        anchor = anchors[pos]
        if _same_heading(node, anchor):
            ratio = difflib.SequenceMatcher(None, node_norm, _normalize_title(anchor["title"])).ratio()
            if ratio > best_ratio:
                best, best_ratio = pos, ratio
        pos -= 1
    if best is not None:
        return best
    if hint is not None and anchors[hint]["start_index"] == node["start_index"]:
        return hint
    return idx


def merge_bookmark_skeleton(
    structure: list[dict], entries: list[dict], n_pages: int,
    page_texts: Optional[list[str]] = None,
) -> list[dict]:
    """Re-hang the detected tree under the bookmark chapter frame (SKELETON tier).

    Top-level entries partition the document by start page. Each detected
    node is anchored to the chapter it repeats among those starting on its
    page or the page before, else the last chapter starting on or before it
    (``_matching_anchor``). A node whose subtree fits inside its chapter's
    range moves under that chapter whole; a node whose subtree spans
    chapter boundaries (the detected hierarchy disagrees with the bookmark
    frame) is dissolved -- its heading stays behind as a leaf and its
    children are placed individually. A node that duplicates its chapter
    heading (same start page, normalized-equal or numbering-prefixed title;
    or the next page, normalized-equal title or the same behind a section
    number) dissolves into it without
    leaving a leaf, and its children that repeat no chapter of their own
    stay with that chapter while they start on its page.
    Nodes wholly before the first chapter stay at the root. All end_index
    values are recomputed for the merged tree, so detected ends derived
    from the heading-at-page-top signal may gain one page of slack.

    With ``page_texts``, two extra passes run: detected titles are
    repaired from same-page bookmark strings, and deeper bookmark entries
    with no counterpart in the merged tree are inserted under their
    chapter (or their nearest inserted ancestor) -- but only when the
    title is non-generic and actually appears in the page text.
    """
    chapters = [entry for entry in entries if entry["level"] == 1]
    if not chapters:
        return structure
    if page_texts:
        _repair_titles(structure, entries)

    chapter_nodes = [
        {
            "title": entry["title"],
            "node_id": "",
            "start_index": entry["page"],
            "end_index": entry["page"],
            "nodes": [],
        }
        for entry in chapters
    ]
    range_end = [
        chapters[index + 1]["page"] if index + 1 < len(chapters) else n_pages + 1
        for index in range(len(chapters))
    ]

    chapter_index = _page_locator([chapter["page"] for chapter in chapters])

    front: list[dict] = []
    # Depth-first placement by an explicit stack: a dissolved node's children
    # are placed, in order, before its next sibling. Each entry carries the
    # chapter its detected parent dissolved into, if any (``_matching_anchor``).
    pending: list[tuple[dict, Optional[int]]] = [(node, None) for node in reversed(structure)]
    while pending:
        node, hint = pending.pop()
        children = node.get("nodes") or []
        idx = chapter_index(node["start_index"])
        if idx is None:
            if _subtree_max_start(node) < chapters[0]["page"]:
                front.append(node)
            else:
                front.append(dict(node, nodes=[]))
                pending.extend((child, None) for child in reversed(children))
            continue
        idx = _matching_anchor(node, chapter_nodes, idx, hint)
        target = chapter_nodes[idx]
        if _subtree_max_start(node) < range_end[idx]:
            if _same_heading(node, target):
                target["nodes"].extend(children)
            else:
                target["nodes"].append(node)
            continue
        if _same_heading(node, target):
            pending.extend((child, idx) for child in reversed(children))
        else:
            target["nodes"].append(dict(node, nodes=[]))
            pending.extend((child, None) for child in reversed(children))

    if page_texts:
        page_norms = [_normalize_title(text or "") for text in page_texts]
        node_for_entry: dict[int, dict] = {}
        chapter_pos = 0
        stack: list[tuple[int, int]] = []
        for index, entry in enumerate(entries):
            while stack and stack[-1][0] >= entry["level"]:
                stack.pop()
            parent_index = stack[-1][1] if stack else None
            stack.append((entry["level"], index))
            if entry["level"] == 1:
                node_for_entry[index] = chapter_nodes[chapter_pos]
                chapter_pos += 1
                continue
            idx = chapter_index(entry["page"])
            if idx is None:
                continue
            existing = _find_entry_node(chapter_nodes[idx], entry)
            if existing is not None:
                node_for_entry[index] = existing
                continue
            if _GENERIC_TITLE.match(entry["title"]):
                continue
            if not _title_in_text(entry, page_norms):
                continue
            node = {
                "title": entry["title"],
                "node_id": "",
                "start_index": entry["page"],
                "end_index": entry["page"],
                "nodes": [],
            }
            parent = chapter_nodes[idx]
            if parent_index is not None and parent_index in node_for_entry:
                parent = node_for_entry[parent_index]
            siblings = parent.setdefault("nodes", [])
            pos = len(siblings)
            for sibling_pos, sibling in enumerate(siblings):
                if sibling["start_index"] > entry["page"]:
                    pos = sibling_pos
                    break
            siblings.insert(pos, node)
            node_for_entry[index] = node

    return _finalize(front + chapter_nodes, n_pages)


def merge_bookmark_tree(
    structure: list[dict], entries: list[dict], n_pages: int
) -> list[dict]:
    """Graft filtered detected sections into the bookmark tree (FULL tier).

    The bookmark tree is the frame. Each flat bookmark node owns the page
    range up to the next entry's start, and every detected node is
    anchored to the bookmark it repeats among those starting on its page
    or the page before, else to the deepest bookmark section active at its
    start page
    (``_matching_anchor``). A detected subtree that fits inside its
    anchor's range moves under it whole; one that spans ranges is
    dissolved, leaving a leaf, with its children placed individually. A
    node that duplicates its anchor heading dissolves into it, and its
    children that repeat no bookmark of their own stay with that anchor
    while they start on its page. Two noise filters prune the whole detected
    tree before placement: titles recurring across it (running labels,
    not sections) and overlong titles (paragraph leads picked up as
    headings) are spliced out, their children promoted into their place.
    Nodes wholly before the first bookmark stay at the root.
    """
    roots = _build_bookmark_nodes(entries)
    flat = _preorder(roots)
    if not flat:
        return structure

    range_end = [
        flat[pos + 1]["start_index"] if pos + 1 < len(flat) else n_pages + 1
        for pos in range(len(flat))
    ]

    anchor_index = _page_locator([node["start_index"] for node in flat])

    title_counts: Counter = Counter(_normalize_title(node["title"]) for node in _preorder(structure))

    def filtered_out(node: dict) -> bool:
        norm = _normalize_title(node["title"])
        if norm and title_counts[norm] >= _BACKFILL_DUP_MIN:
            return True
        return len(node["title"]) > _BACKFILL_MAX_TITLE

    def prune(nodes: list[dict]) -> list[dict]:
        """Splice filtered nodes out, children promoted in place; a post-order walk by an explicit stack."""
        kept_roots: list[dict] = []
        # Frame: (iterator over a node list, the kept list being built for it, the node owning that list).
        stack: list[tuple[Any, list[dict], Optional[dict]]] = [(iter(nodes), kept_roots, None)]
        while stack:
            pending, kept, owner = stack[-1]
            node = next(pending, None)
            if node is not None:
                stack.append((iter(node.get("nodes") or []), [], node))
                continue
            stack.pop()
            if owner is None:
                continue
            parent_kept = stack[-1][1]
            if filtered_out(owner):
                parent_kept.extend(kept)
            else:
                owner["nodes"] = kept
                parent_kept.append(owner)
        return kept_roots

    def insert_by_page(siblings: list[dict], node: dict) -> None:
        # Before the first sibling that starts after the node. Every sibling
        # list here stays sorted by start page (bookmark children follow the
        # validated page order and every insert lands at this position), so
        # bisection finds the same place as a scan.
        pos = bisect.bisect_right(siblings, node["start_index"], key=_start_index)
        siblings.insert(pos, node)

    front: list[dict] = []
    # Depth-first placement by an explicit stack: a dissolved node's children
    # are placed, in order, before its next sibling. Each entry carries the
    # bookmark its detected parent dissolved into, if any (``_matching_anchor``).
    pending: list[tuple[dict, Optional[int]]] = [
        (node, None) for node in reversed(prune(structure))
    ]
    while pending:
        node, hint = pending.pop()
        children = node.get("nodes") or []
        idx = anchor_index(node["start_index"])
        if idx is None:
            if _subtree_max_start(node) < flat[0]["start_index"]:
                front.append(node)
            else:
                front.append(dict(node, nodes=[]))
                pending.extend((child, None) for child in reversed(children))
            continue
        idx = _matching_anchor(node, flat, idx, hint)
        target = flat[idx]
        if _subtree_max_start(node) < range_end[idx]:
            if _same_heading(node, target):
                for child in children:
                    insert_by_page(target["nodes"], child)
            else:
                insert_by_page(target["nodes"], node)
            continue
        if _same_heading(node, target):
            pending.extend((child, idx) for child in reversed(children))
        else:
            insert_by_page(target["nodes"], dict(node, nodes=[]))
            pending.extend((child, None) for child in reversed(children))
    return _finalize(front + roots, n_pages)


def apply_embedded_toc(
    structure: list[dict], pdf: Any, n_pages: int,
    page_texts: Optional[list[str]] = None,
    max_bookmarks: Optional[int] = None,
) -> tuple[list[dict], str]:
    """Classify the document's bookmarks and apply the matching tier.

    Returns ``(structure, source)`` with source one of ``"bookmarks"``
    (FULL: bookmark frame with filtered detected grafts), ``"hybrid"``
    (SKELETON re-hang), or ``"detected"`` (IGNORE; input returned
    untouched). ``page_texts`` (extracted text per page, 0-indexed)
    enables the SKELETON-tier title-repair and verified fill-in passes.
    ``pdf`` is the open ``pypdfium2.PdfDocument`` (left open).
    """
    return apply_bookmarks(structure, read_bookmarks(pdf, max_bookmarks), n_pages, page_texts=page_texts)


def apply_bookmarks(
    structure: list[dict], bookmarks: list[dict], n_pages: int,
    page_texts: Optional[list[str]] = None,
) -> tuple[list[dict], str]:
    """``apply_embedded_toc`` on bookmark entries already read with ``read_bookmarks``.

    The orchestrator reads the bookmarks before parsing, so the document is no
    longer needed by the time the outline is merged.
    """
    entries = validate_bookmarks(bookmarks, n_pages)
    tier = classify_bookmarks(entries, n_pages)
    if tier == FULL:
        return merge_bookmark_tree(structure, entries, n_pages), "bookmarks"
    if tier == SKELETON:
        return merge_bookmark_skeleton(structure, entries, n_pages,
                                       page_texts=page_texts), "hybrid"
    return structure, "detected"


__all__ = [
    "IGNORE", "SKELETON", "FULL",
    "copy_tree", "read_bookmarks", "validate_bookmarks", "classify_bookmarks",
    "bookmarks_to_structure", "merge_bookmark_skeleton", "merge_bookmark_tree",
    "apply_embedded_toc", "apply_bookmarks",
]
