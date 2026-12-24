# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Tree refinement: merge and expand driven by worst-case search cost.

Search cost is measured in pages, with a routing cost R(v) = 1 page::

    S(v)          pages to scan linearly if v is collapsed: its whole subtree span
    S_residual(v) pages of v covered by no child
    tree_cost(v)  S(v) for a frontier (childless) node, else
                  R + max(S_residual(v) if > 0, max over children of tree_cost(c))

merge (deterministic, no LLM) collapses, bottom-up, every subtree whose
structure does not beat a linear scan: ``S(v) <= tree_cost(v)`` (ties merge).
The removed titles are kept on the parent as ``key_items``.

merge_same_page collapses frontier siblings that cover exactly the same pages:
retrieval is page-granular, so they cannot be told apart. The keeper is titled
with the union of their titles and flagged ``_same_page`` so the leaf summary
call may rewrite that title (see :mod:`glosa.summarize`).

expand asks the model, for every collapsed node over :data:`TRIGGER_PAGES`
pages, for the subsection headings that begin inside it. Proposals are
strictly validated (types, page range, the heading must be printed on its
page, order, duplicates) and filtered against headings the tree already has.
The level is kept only if it lowers the node's search cost strictly and the
tokens read to reach any page. A node is never expanded past
:data:`glosa.tree.MAX_DEPTH` levels, the depth every tree walk accepts.

:func:`optimize_tree` runs up to :data:`MAX_ROUNDS` rounds of {merge_same_page,
merge, merge_same_page, expand} until nothing changes, then renumbers the
node ids in preorder. Expand calls run on a bounded thread pool and build their
prompts there, ahead of the summaries that may share it (a node's summary can start
as soon as no later step can change its children); all tree mutation happens on the calling thread, one decision at a
time in a fixed order (document order, then each expanded node's children), so the
result never depends on which reply comes back first. Internal maps are keyed by
``id(node)``, and every walk is iterative.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Protocol

from .config import DEFAULT_CONCURRENCY
from .errors import ConfigError, InvalidInputError, LLMError
from .llm.json import parse_json_object
from .summarize import (
    SUMMARY_MAX_WORDS,
    TOKENS_PER_WORD,
    UNTRUSTED_NOTE,
    CallPool,
    Summaries,
    check_page_texts,
    neutralize_tags,
)
from .text import clean_title, estimate_tokens
from .tree import (
    MAX_DEPTH,
    intro_title,
    is_intro,
    iter_nodes,
    iter_with_parent,
    write_node_id,
)

if TYPE_CHECKING:  # pragma: no cover
    from .llm.http import LLMClient
    from .llm.usage import Usage

__all__ = [
    "ENTRY_TOKENS",
    "EXPAND_BUDGET_CHARS",
    "MAX_ROUNDS",
    "PAGE_CHARS",
    "ROUTING_COST",
    "TITLE_MAX_CHARS",
    "TRIGGER_PAGES",
    "S",
    "S_residual",
    "add_intro_nodes",
    "assign_ends",
    "expand_cost",
    "expand_read_tokens",
    "heading_at_page_start",
    "heading_key",
    "merge",
    "merge_same_page",
    "merge_tree",
    "normalize",
    "optimize_tree",
    "own_children",
    "page_lines",
    "same_heading",
    "subtree_end",
    "tree_cost",
    "union_title",
    "validate_proposals",
]

Node = dict[str, Any]


class PageLinesLike(Protocol):
    """Per-page line lists, indexed from 0 (``lines[page - 1]``): a list of lists, or lazy."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Sequence[str]: ...


TRIGGER_PAGES = 5  # only collapsed nodes larger than this are offered to expand
ROUTING_COST = 1  # R(v), in pages
PAGE_CHARS = 6000  # most text of one page an expand prompt carries
EXPAND_BUDGET_CHARS = 96_000  # page text per expand prompt; a longer section takes several
MAX_EXPAND_WINDOWS = 32  # prompts per section; the pages past them are not looked at
TITLE_MAX_CHARS = 200  # a same-page union title longer than this falls back to a page label
PROPOSED_TITLE_MAX_CHARS = 300  # cap on a model-proposed heading (via text.clean_title)
PROPOSED_TITLE_INPUT_MAX = 1000  # a proposed "heading" longer than this is rejected outright
MAX_PROPOSALS = 500  # subsections read from one expand reply
ENTRY_TOKENS = 45  # a node's structure entry less its summary: title, id, pages
MAX_ROUNDS = 3
MIN_GAIN_RATIO = 0.0
_LINE_CACHE_PAGES = 64

OPTIMIZE_MODES = ("full", "merge", "off")

EXPAND_PROMPT = """You are splitting an over-long section of a PDF into its subsections.

Pages: {start}-{end}

{untrusted} The section's title is between <section_title> and </section_title>, and each page's text between <page_N> and </page_N>.

<document>
<section_title>{title}</section_title>
{pages}
</document>

List the subsection headings that BEGIN within these pages, in document order,
each with the page number it begins on. Rules:

- Use only headings printed in the document. Never invent or paraphrase one.
- A running header, a table column label, a table row label, or a cross-reference
  is not a subsection heading.
- If this section is continuous prose, or a single table spanning the pages,
  return an empty list. That is a valid and expected answer.
- Do not include the section's own title.

Reply with JSON only:
{{"subsections": [{{"title": "<verbatim heading>", "page": <int>}}]}}"""


# --------------------------------------------------------------------------- headings

HAN_KANA = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_HAN_GAP = re.compile(f"(?<=[{HAN_KANA}]) (?=[{HAN_KANA}])")
_HAN_SPACE = re.compile(f" (?=[{HAN_KANA}])|(?<=[{HAN_KANA}]) ")
_LEADING_NUMBERS = re.compile(r"^(?:[0-9]+ )+")
_LETTER = re.compile(r"[^\W\d_]")
_LATIN = re.compile("[a-z]")


class _LetterTable(dict):  # type: ignore[type-arg]
    """str.translate table: letters, marks and numbers stay, everything else becomes a space.

    Filled lazily (one unicodedata lookup per distinct code point) and capped so
    adversarial text cannot grow it without bound.
    """

    _CAP = 1 << 16

    def __missing__(self, code: int) -> int:
        value = code if unicodedata.category(chr(code))[0] in "LMN" else 32
        if len(self) < self._CAP:
            self[code] = value
        return value


_LETTERS = _LetterTable()


def normalize(text: Any) -> str:
    """Letters, digits and marks of any script, casefolded; every other run becomes one
    space, and none stays between two Han or kana characters (those scripts put no
    space between words, so one there is layout)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = " ".join(text.translate(_LETTERS).split())
    return _HAN_GAP.sub("", text)


def heading_key(text: Any) -> str:
    """:func:`normalize`, less any space beside a Han or kana character. Expand compares headings by it."""
    return _HAN_SPACE.sub("", normalize(text))


def _forms(text: Any) -> tuple[str, str]:
    norm = normalize(text)
    bare = _LEADING_NUMBERS.sub("", norm)
    return _HAN_SPACE.sub("", norm), _HAN_SPACE.sub("", bare)


def _same_forms(fa: tuple[str, str], fb: tuple[str, str]) -> bool:
    a, bare_a = fa
    b, bare_b = fb
    return bool(a) and (
        a == b
        or (bare_a == bare_b and bool(_LETTER.search(bare_a)) and (a == bare_a or b == bare_b))
    )


def same_heading(a: Any, b: Any) -> bool:
    """Whether two titles name one heading: equal by :func:`heading_key`, or equal but for
    a leading number only one of them prints. A title with no letter never matches by
    that second rule."""
    return _same_forms(_forms(a), _forms(b))


def page_lines(text: str | None) -> list[str]:
    """A page's non-empty lines, stripped, in reading order."""
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def heading_at_page_start(lines: PageLinesLike, page_no: int, heading: Any) -> bool:
    """Whether ``heading`` is the first line of page ``page_no`` (1-based).

    False when that cannot be told: an empty page, a heading with no Latin
    letter, or a first line that a later line repeats (as a running header
    does). Raises IndexError when ``page_no > len(lines)``; callers guard.
    """
    if page_no < 1:
        return False
    page = lines[page_no - 1]
    key = normalize(heading)
    if not page or not _LATIN.search(key):
        return False
    prefix = key + " "

    def opens(line: str) -> bool:
        return (normalize(line) + " ").startswith(prefix)

    if not opens(page[0]):
        return False
    return not any(opens(line) for line in page[1:])


class _PageLines:
    """``lines[i]`` = :func:`page_lines` of page i+1, computed on demand with a small LRU cache."""

    __slots__ = ("_cache", "_lock", "_pages")

    def __init__(self, pages: Sequence[str]) -> None:
        self._pages = pages
        self._cache: OrderedDict[int, list[str]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._pages)

    def __bool__(self) -> bool:
        return len(self._pages) > 0

    def __getitem__(self, index: int) -> list[str]:
        n = len(self._pages)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("page index out of range")
        with self._lock:
            hit = self._cache.get(index)
            if hit is not None:
                self._cache.move_to_end(index)
                return hit
        lines = page_lines(self._pages[index])
        with self._lock:
            self._cache[index] = lines
            if len(self._cache) > _LINE_CACHE_PAGES:
                self._cache.popitem(last=False)
        return lines


# --------------------------------------------------------------------------- geometry


def _kids(node: Node) -> list[Node]:
    return node.get("nodes") or []


def is_frontier(node: Node) -> bool:
    return not node.get("nodes")


def subtree_end(node: Node) -> int:
    """Last page covered by the node or any descendant."""
    end = node["end_index"]
    kids = node.get("nodes")
    if kids:
        for child in iter_nodes(kids):
            if child["end_index"] > end:
                end = child["end_index"]
    return end


def S(node: Node) -> int:
    """Pages to scan linearly if this node were collapsed."""
    return subtree_end(node) - node["start_index"] + 1


def _residual(start: int, end: int, spans: Iterable[tuple[int, int]]) -> int:
    """Pages of ``start..end`` covered by none of ``spans`` (inclusive page intervals)."""
    if end < start:
        return 0
    clipped = sorted((max(a, start), min(b, end)) for a, b in spans)
    covered = 0
    cur_a = cur_b = None
    for a, b in clipped:
        if b < a:
            continue
        if cur_b is None or a > cur_b + 1:
            if cur_b is not None:
                covered += cur_b - cur_a + 1  # type: ignore[operator]
            cur_a, cur_b = a, b
        elif b > cur_b:
            cur_b = b
    if cur_b is not None:
        covered += cur_b - cur_a + 1  # type: ignore[operator]
    return (end - start + 1) - covered


def S_residual(node: Node) -> int:
    """Pages of the node covered by no child."""
    kids = _kids(node)
    if not kids:
        return S(node)
    return _residual(
        node["start_index"], subtree_end(node), ((c["start_index"], subtree_end(c)) for c in kids)
    )


def _cost_of(
    node: Node,
    kids: list[Node],
    end: int,
    costs: dict[int, int],
    ends: dict[int, int],
    routing: int,
) -> int:
    if not kids:
        return end - node["start_index"] + 1
    best = max(costs[id(c)] for c in kids)
    residual = _residual(node["start_index"], end, ((c["start_index"], ends[id(c)]) for c in kids))
    if residual and residual > best:
        best = residual
    return routing + best


def tree_cost(node: Node, routing: int = ROUTING_COST) -> int:
    """Worst-case search cost of the subtree as it currently stands."""
    ends: dict[int, int] = {}
    costs: dict[int, int] = {}
    order = list(iter_nodes(node))
    for n in reversed(order):  # descendants before ancestors
        kids = _kids(n)
        end = n["end_index"]
        for c in kids:
            if ends[id(c)] > end:
                end = ends[id(c)]
        ends[id(n)] = end
        costs[id(n)] = _cost_of(n, kids, end, costs, ends, routing)
    return costs[id(node)]


def page_label(node: Node) -> str:
    """A node's page span, as a title of last resort."""
    start, end = node["start_index"], subtree_end(node)
    return f"p.{start}" if start == end else f"p.{start}-{end}"


def union_title(titles: Iterable[Any], node: Node) -> str:
    """The titles of merged same-page siblings joined with ``"; "``, or a page label
    when that is empty or longer than :data:`TITLE_MAX_CHARS`."""
    joined = "; ".join(t for t in titles if t)
    if not joined or len(joined) > TITLE_MAX_CHARS:
        return page_label(node)
    return joined


def add_intro_nodes(structure: list[Node], lines: PageLinesLike | None = None) -> list[Node]:
    """Give every parent whose first child starts on a later page an intro child for the
    pages before it, titled ``"<parent title> (intro)"``.

    The intro ends where the parent's own pages do, and no later than the first
    child's page: the page before it when that child's heading opens its page
    (needs ``lines``, per page). Mutates and returns ``structure``.
    """
    for node in list(iter_nodes(structure)):
        kids = _kids(node)
        first = kids[0]["start_index"] if kids else None
        if first is None or first <= node["start_index"]:
            continue
        opens = (
            bool(lines)
            and first <= len(lines)  # type: ignore[arg-type]
            and heading_at_page_start(lines, first, kids[0].get("title", ""))  # type: ignore[arg-type]
        )
        end = max(node["start_index"], min(node["end_index"], first - 1 if opens else first))
        node["nodes"] = [
            {
                "title": intro_title(node.get("title")),
                "start_index": node["start_index"],
                "end_index": end,
            },
            *kids,
        ]
    return structure


def assign_ends(node: Node, children: Sequence[Node], lines: PageLinesLike) -> list[Node]:
    """Copies of ``children`` with end_index set for a candidate level (not attached).

    A child ends at ``next.start - 1`` when the next heading opens its page, else
    at ``next.start``; the last ends where the node's subtree does.
    """
    sized = [dict(c) for c in children]
    old_end = subtree_end(node)
    for index, child in enumerate(sized):
        if index + 1 < len(sized):
            nxt = sized[index + 1]
            if heading_at_page_start(lines, nxt["start_index"], nxt["title"]):
                child["end_index"] = max(child["start_index"], nxt["start_index"] - 1)
            else:
                child["end_index"] = nxt["start_index"]
        else:
            child["end_index"] = old_end
    return sized


def expand_cost(
    node: Node, children: list[Node], lines: PageLinesLike, routing: int = ROUTING_COST
) -> tuple[int, int]:
    """(tree_cost, S_residual) after a one-step expansion, priced with the intro node
    attaching the children would add."""
    trial = dict(node, nodes=children)
    residual = S_residual(trial)
    add_intro_nodes([trial], lines)
    return tree_cost(trial, routing), residual


def expand_read_tokens(
    node: Node,
    children: list[Node],
    lines: PageLinesLike,
    page_tokens: Sequence[int],
    summary_words: int,
) -> tuple[int, float]:
    """Tokens read to reach any page of the node: its whole text while collapsed, else
    every child's structure entry plus the largest child's text (a child's summary is
    its text when that is shorter)."""
    trial = dict(node, nodes=children)
    add_intro_nodes([trial], lines)

    def text(n: Node) -> int:
        return sum(page_tokens[n["start_index"] - 1 : subtree_end(n)])

    summary = TOKENS_PER_WORD * summary_words
    kids = trial["nodes"]
    entries = sum(ENTRY_TOKENS + min(text(c), summary) for c in kids)
    return text(node), entries + max(text(c) for c in kids)


# --------------------------------------------------------------------------- merge


class _Stats:
    __slots__ = (
        "expands",
        "kept_collapsed",
        "merges",
        "rounds",
        "same_page_dropped",
        "same_page_merges",
    )

    def __init__(self) -> None:
        self.rounds = 0
        self.merges = 0
        self.same_page_merges = 0
        self.same_page_dropped = 0
        self.expands = 0
        self.kept_collapsed = 0

    def as_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.__slots__}


def _sibling_lists(structure: list[Node]) -> list[list[Node]]:
    lists = [structure]
    for node in iter_nodes(structure):
        kids = node.get("nodes")
        if kids:
            lists.append(kids)
    return lists


def merge_same_page(structure: list[Node], stats: _Stats | None = None) -> bool:
    """Collapse frontier siblings that cover exactly the same pages (in place).

    The first of each group is kept; it gets ``key_items`` (every title of the
    group, in document order, carrying forward earlier key_items), the
    :func:`union_title` and ``_same_page = True``. Returns whether anything changed.
    """
    changed = False
    for nodes in _sibling_lists(structure):
        groups: dict[tuple[int, int], list[Node]] = {}
        for node in nodes:
            if is_frontier(node):
                groups.setdefault((node["start_index"], subtree_end(node)), []).append(node)
        dropped_ids: set[int] = set()
        for group in groups.values():
            if len(group) < 2:
                continue
            keeper = group[0]
            titles: list[Any] = []
            for node in group:  # document order
                titles.append(node.get("title", ""))
                titles.extend(node.get("key_items") or [])
            keeper["key_items"] = titles
            keeper["title"] = union_title(titles, keeper)
            # tells summarize_tree this title was synthesized and may be rewritten
            keeper["_same_page"] = True
            dropped_ids.update(id(n) for n in group[1:])
            if stats is not None:
                stats.same_page_merges += 1
                stats.same_page_dropped += len(group) - 1
            changed = True
        if dropped_ids:
            nodes[:] = [n for n in nodes if id(n) not in dropped_ids]
    return changed


def merge(
    structure: list[Node],
    routing: int = ROUTING_COST,
    frozen: dict[int, Node] | None = None,
    stats: _Stats | None = None,
) -> bool:
    """Collapse, bottom-up, every subtree whose structure does not beat a linear scan.

    A collapsed node gets ``end_index = subtree_end``, loses ``nodes`` and keeps the
    removed titles (intro nodes aside) as ``key_items``. Returns whether anything
    changed. ``frozen`` (id -> node) records the collapsed nodes.
    """
    changed = False
    ends: dict[int, int] = {}
    costs: dict[int, int] = {}
    order = list(iter_nodes(structure))
    for node in reversed(order):  # every subtree is final before its root is decided
        kids = _kids(node)
        end = node["end_index"]
        for c in kids:
            if ends[id(c)] > end:
                end = ends[id(c)]
        ends[id(node)] = end
        span = end - node["start_index"] + 1
        if not kids:
            costs[id(node)] = span
            continue
        cost = _cost_of(node, kids, end, costs, ends, routing)
        if span <= cost:
            titles: list[Any] = []
            for child, parent in iter_with_parent(kids):
                if not is_intro(parent if parent is not None else node, child):
                    titles.append(child.get("title", ""))
                titles.extend(child.get("key_items") or [])
            node["end_index"] = end
            node.pop("nodes", None)
            if titles:
                node["key_items"] = titles
            if frozen is not None:
                frozen[id(node)] = node
            if stats is not None:
                stats.merges += 1
            changed = True
            cost = span
        costs[id(node)] = cost
    return changed


def merge_tree(structure: list[Node]) -> list[Node]:
    """Deterministic merge over a structure, no LLM (one bottom-up pass is a fixpoint)."""
    _check_structure(structure)
    merge(structure, ROUTING_COST)
    return structure


# --------------------------------------------------------------------------- expand


def headings(node: Node) -> list[Any]:
    """The headings printed for a node: a same-page fusion keeps them in key_items."""
    items = node.get("key_items")
    if node.get("_same_page") and isinstance(items, list):
        return items
    return [node.get("title", "")]


def _contains(key: str, line_key: Callable[[str], str]) -> Callable[[str], bool]:
    def test(line: str) -> bool:
        return key in line_key(line)

    return test


def own_children(
    node: Node,
    children: list[Node],
    lines: PageLinesLike,
    known: dict[int, list[Any]],
    ancestors: list[Node],
    nxt: Node | None,
) -> list[Node]:
    """The proposed children printed inside the node's own text.

    Dropped: a heading that already is a node (``known``: page -> headings of the
    tree as expand found it, or the node's own lineage); and on a page the node
    shares, anything printed above its heading (else above the nearest ancestor
    heading found there) or at and below the next node's (else its first
    descendant's found there, including children an earlier expand decision gave it).
    """
    start, end = node["start_index"], subtree_end(node)
    lineage = [n for a in ancestors for n in [a, *_kids(a)]]
    after: list[Node] = []
    while nxt is not None and nxt["start_index"] == end:
        after.append(nxt)
        kids = _kids(nxt)
        nxt = kids[0] if kids else None

    form_cache: dict[str, tuple[str, str]] = {}
    key_cache: dict[str, str] = {}

    def forms(text: Any) -> tuple[str, str]:
        if not isinstance(text, str):
            return _forms(text)
        hit = form_cache.get(text)
        if hit is None:
            hit = form_cache[text] = _forms(text)
        return hit

    def line_key(text: str) -> str:
        hit = key_cache.get(text)
        if hit is None:
            hit = key_cache[text] = heading_key(text)
        return hit

    def found(page: int, matches: Callable[[str], bool]) -> list[int]:
        page_lines_ = lines[page - 1] if page <= len(lines) else []
        return [i for i, line in enumerate(page_lines_) if matches(line)]

    def matches_heading_of(n: Node) -> Callable[[str], bool]:
        targets = [forms(t) for t in headings(n)]
        return lambda line: any(_same_forms(forms(line), t) for t in targets)

    def is_node(page: int, title: Any) -> bool:
        titles = list(known.get(page, []))
        titles.extend(t for n in lineage if n["start_index"] == page for t in headings(n))
        f = forms(title)
        return any(_same_forms(f, forms(t)) for t in titles)

    top: list[int] = []
    for n in [node, *ancestors]:
        if n["start_index"] == start:
            hits = found(start, matches_heading_of(n))
            if hits:
                top = hits
                break
    bottom: list[int] = []
    for n in after:
        hits = found(end, matches_heading_of(n))
        if hits:
            bottom = hits
            break

    kept = []
    for child in children:
        page, key = child["start_index"], heading_key(child["title"])
        printed = found(page, _contains(key, line_key)) if key else []
        if (
            is_node(page, child["title"])
            or (page == start and top and printed and printed[-1] < top[0])
            or (page == end and bottom and printed and printed[0] >= bottom[-1])
        ):
            continue
        kept.append(child)
    return kept


def validate_proposals(
    answer: Any,
    node_title: Any,
    start: int,
    end: int,
    pages: Sequence[str],
    limit: int = MAX_PROPOSALS,
) -> list[Node]:
    """The well-formed subsections of an expand reply, as candidate child nodes.

    Kept: items that are objects with a non-empty string ``title`` and an integer
    (not bool) ``page`` within ``start..end``, whose heading key is non-empty and
    printed on that page, not seen before, not the node's own title, and not
    before the previous accepted item's page. Anything else is dropped, never
    repaired. Titles are cleaned and capped at 300 characters. At most ``limit``
    items are read.
    """
    if not isinstance(answer, dict):
        return []
    items = answer.get("subsections")
    if not isinstance(items, list):
        return []
    own_key = heading_key(node_title)
    accepted: list[Node] = []
    seen: set[str] = set()
    cached_page, cached_key = 0, ""
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        title, page = item.get("title"), item.get("page")
        if type(page) is not int or not start <= page <= end or page > len(pages):
            continue
        if not isinstance(title, str) or not title.strip() or len(title) > PROPOSED_TITLE_INPUT_MAX:
            continue
        key = heading_key(title)
        if not key:
            continue
        if page != cached_page:  # items come in page order: one cached page key suffices
            cached_page, cached_key = page, heading_key(pages[page - 1])
        if key not in cached_key:
            continue  # the heading must be printed on that page
        if key in seen or key == own_key:
            continue
        if accepted and page < accepted[-1]["start_index"]:
            continue
        clean = clean_title(title, PROPOSED_TITLE_MAX_CHARS)
        if not clean:
            continue
        seen.add(key)
        accepted.append({"title": clean, "start_index": page, "end_index": end})
    return accepted


def _expand_prompt(title: Any, start: int, end: int, pages: Sequence[str], per_page: int) -> str:
    blocks = []
    for n in range(start, end + 1):
        text = (pages[n - 1] or "")[:per_page]
        blocks.append(f"<page_{n}>\n{neutralize_tags(text)}\n</page_{n}>")
    title_text = " ".join(str(title or "").split())
    if len(title_text) > PROPOSED_TITLE_MAX_CHARS:  # the budget covers page text only
        title_text = title_text[: PROPOSED_TITLE_MAX_CHARS - 1] + "\u2026"
    title_text = neutralize_tags(title_text)
    return EXPAND_PROMPT.format(
        start=start, end=end, untrusted=UNTRUSTED_NOTE, title=title_text, pages="\n".join(blocks)
    )


class _Expander:
    """One optimize run's expand machinery: the calls, the frozen set and the counters."""

    def __init__(
        self,
        pages: Sequence[str],
        lines: _PageLines,
        *,
        llm: LLMClient,
        model: str,
        usage: Usage | None,
        reasoning_effort: str | None,
        pool: CallPool,
        summaries: Summaries | None,
        budget: int,
        summary_words: int,
        do_merge: bool,
        frozen: dict[int, Node],
        stats: _Stats,
        unread: set[int] | None = None,
    ) -> None:
        self.pages = pages
        self.lines = lines
        self.llm = llm
        self.model = model
        self.usage = usage
        self.reasoning_effort = reasoning_effort
        self.pool = pool
        self.summaries = summaries
        self.budget = budget
        self.summary_words = summary_words
        self.do_merge = do_merge
        self.frozen = frozen
        self.stats = stats
        self.unread = unread
        self._page_tokens: list[int] | None = None

    @property
    def page_tokens(self) -> list[int]:
        if self._page_tokens is None:
            self._page_tokens = [estimate_tokens(p) for p in self.pages]
        return self._page_tokens

    # -- the model half (worker threads)

    def _ask(self, prompt: str) -> list[Any] | None:
        """The subsections the model lists; None when it refuses, or replies with anything
        else (or a list cut short) twice."""
        try:
            for _ in range(2):
                reply = self.llm.complete_text(
                    prompt,
                    model=self.model,
                    usage=self.usage,
                    reasoning_effort=self.reasoning_effort,
                )
                answer = parse_json_object(reply)
                if answer is not None:
                    listed = answer.get("subsections", None if answer else [])
                    if listed is None and "subsections" in answer:
                        listed = []  # null, like {}: none
                    if isinstance(listed, list):
                        return listed
                if self.pool.cancelled.is_set():
                    break
        except LLMError as err:
            if err.fatal:
                raise  # every other prompt would fail the same way
        return None

    def _windows(self, start: int, end: int, per_page: int) -> Iterator[tuple[int, int]]:
        """``start..end`` in runs of pages whose shown text fits the budget together."""
        lo, size = start, 0
        for n in range(start, end + 1):
            shown = min(len(self.pages[n - 1] or ""), per_page)
            if n > lo and size + shown > self.budget:
                yield lo, n - 1
                lo, size = n, 0
            size += shown
        yield lo, end

    def _propose(self, title: Any, start: int, end: int, per_page: int) -> list[Node]:
        found: list[Any] = []
        for asked, (lo, hi) in enumerate(self._windows(start, end, per_page)):
            if self.pool.cancelled.is_set():
                return []
            if asked >= MAX_EXPAND_WINDOWS:
                self._not_read(lo, end)
                break
            listed = self._ask(_expand_prompt(title, lo, hi, self.pages, per_page))
            if listed is not None:
                # only pages the model was shown count
                found.extend(
                    item
                    for item in listed[:MAX_PROPOSALS]
                    if isinstance(item, dict)
                    and type(item.get("page")) is int
                    and lo <= item["page"] <= hi
                )
            else:
                self._not_read(lo, hi)
        return validate_proposals(
            {"subsections": found}, title, start, end, self.pages, limit=len(found)
        )

    def _not_read(self, lo: int, hi: int) -> None:
        if self.unread is not None and not self.pool.cancelled.is_set():
            self.unread.update(range(lo, hi + 1))

    # -- the tree half (calling thread)

    def _job(self, node: Node) -> tuple[int, int, int] | None:
        """(start, end, per_page) for the node's prompt, or None when it cannot be asked."""
        start = node["start_index"]
        end = min(subtree_end(node), len(self.pages))
        if end < start or start < 1:
            return None
        per_page = min(PAGE_CHARS, self.budget)
        if not any((self.pages[i] or "").strip() for i in range(start - 1, end)):
            return None  # no text: nothing could be validated
        return start, end, per_page

    def _decide(
        self,
        node: Node,
        proposed: list[Node],
        ancestors: list[Node],
        nxt: Node | None,
        known: dict[int, list[Any]],
    ) -> list[Node]:
        """Apply one node's expand decision; returns the children to process next."""
        candidates = (
            own_children(node, proposed, self.lines, known, ancestors, nxt) if proposed else []
        )
        self.frozen[id(node)] = node
        if not candidates:
            return []
        span = S(node)
        sized = assign_ends(node, candidates, self.lines)
        cost, _ = expand_cost(node, sized, self.lines, ROUTING_COST)
        gain = span - cost
        ratio = gain / span if span else 0.0
        read_before, read_after = expand_read_tokens(
            node, sized, self.lines, self.page_tokens, self.summary_words
        )
        # strict: at cost == span the next round's merge would fold the node right back
        if not (cost < span and ratio >= MIN_GAIN_RATIO and read_after < read_before):
            self.stats.kept_collapsed += 1
            return []
        node["nodes"] = sized  # union semantics: the node's end_index already covers them
        add_intro_nodes([node], self.lines)
        if self.do_merge:
            merge_same_page([node], self.stats)
        self.stats.expands += 1
        return _kids(node)

    def settled(self, nodes: list[Node]) -> None:
        """Let the summaries start on ``nodes`` and the nodes below them, except the
        collapsed ones over the trigger that expand has not decided yet."""
        if self.summaries is not None:
            self.summaries.final(
                n
                for n in iter_nodes(nodes)
                if not is_frontier(n) or S(n) <= TRIGGER_PAGES or id(n) in self.frozen
            )

    def run(self, structure: list[Node], trigger: int) -> bool:
        """One expand pass over the tree; returns whether any node was expanded.

        Every node of the tree as it stands, in document order, then the children of
        each expanded node, in the order their parents were decided (breadth-first by
        generation). Model calls run ahead on the pool, up to ``concurrency`` at once;
        decisions are applied on this thread strictly in that order, so the result
        does not depend on which call returns first.
        """
        flat = list(iter_with_parent(structure))
        known: dict[int, list[Any]] = {}
        ancestry: dict[int, list[Node]] = {}
        for node, parent in flat:
            known.setdefault(node["start_index"], []).extend(headings(node))
            ancestry[id(node)] = [parent, *ancestry[id(parent)]] if parent is not None else []
        entries: list[_Entry | None] = [
            _Entry(node, ancestry[id(node)], after)
            for (node, _), after in zip(flat, [n for n, _ in flat[1:]] + [None])
        ]
        del flat, ancestry
        window = 4 * self.pool.size  # answers held ahead of the next decision, at most
        head = sub = 0
        changed = False

        while head < len(entries):
            free = self.pool.free()
            # 1. start the model calls of the next entries, in order, while slots are free
            while sub < len(entries) and free > 0 and sub - head < window:
                entry = entries[sub]
                sub += 1
                assert entry is not None
                node = entry.node
                if not is_frontier(node) or id(node) in self.frozen or S(node) <= trigger:
                    entry.state = _SKIP
                    continue
                # children would sit at depth len(ancestors) + 1; every walk stops at MAX_DEPTH
                job = self._job(node) if len(entry.ancestors) + 1 < MAX_DEPTH else None
                if job is None:
                    entry.state = _NO_CALL
                    continue
                entry.future = self.pool.submit(self._propose, node.get("title", ""), *job)
                entry.state = _ASKED
                free -= 1
            # 2. apply every decision at the head whose answer is in
            while head < sub:
                entry = entries[head]
                assert entry is not None
                proposed: list[Node] = []
                if entry.state == _ASKED:
                    fut = entry.future
                    assert fut is not None
                    if not fut.done():
                        break
                    entry.future = None
                    try:
                        proposed = fut.result()
                    except LLMError as err:
                        if err.fatal:
                            raise  # every remaining node would fail the same way
                        proposed = []  # a per-prompt failure: the node stays collapsed
                if entry.state != _SKIP:
                    kids = self._decide(entry.node, proposed, entry.ancestors, entry.nxt, known)
                    self.settled([entry.node])
                    if kids:
                        changed = True
                        lineage = [entry.node, *entry.ancestors]
                        for child, after in zip(kids, [*kids[1:], entry.nxt]):
                            entries.append(_Entry(child, lineage, after))
                entries[head] = None
                head += 1
            # 3. entries within reach get the free slots first, then the summaries
            more = sub < len(entries) and sub - head < window
            if self.summaries is not None and not more:
                self.summaries.start(self.pool.free())
            # 4. the head waits for its answer, or the next entry for a slot: block until
            # some unfinished call ends
            if self.pool.free() <= 0 if more else head < sub:
                for fut in self.pool.ended():
                    if self.summaries is not None and self.summaries.take(fut):
                        continue
                    failure = fut.exception()
                    if isinstance(failure, LLMError) and failure.fatal:
                        raise failure  # no need to wait for the head: the run is over
        return changed


_PENDING, _SKIP, _NO_CALL, _ASKED = range(4)


class _Entry:
    """One node's place in an expand pass."""

    __slots__ = ("ancestors", "future", "node", "nxt", "state")

    def __init__(self, node: Node, ancestors: list[Node], nxt: Node | None) -> None:
        self.node = node
        self.ancestors = ancestors
        self.nxt = nxt
        self.state = _PENDING
        self.future: Future[list[Node]] | None = None


# --------------------------------------------------------------------------- driver


def _check_structure(structure: Any) -> None:
    if not isinstance(structure, list):
        raise InvalidInputError("structure must be a list of nodes")
    for node in iter_nodes(structure):
        start, end = node.get("start_index"), node.get("end_index")
        if type(start) is not int or type(end) is not int:
            raise InvalidInputError("every node needs integer start_index and end_index")


def optimize_tree(
    structure: list[Node],
    page_texts: Sequence[str],
    *,
    mode: str,
    llm: LLMClient | None,
    model: str | None,
    usage: Usage | None,
    concurrency: int = DEFAULT_CONCURRENCY,
    reasoning_effort: str | None = None,
    summary_words: int = SUMMARY_MAX_WORDS,
    max_rounds: int = MAX_ROUNDS,
    expand_budget_chars: int = EXPAND_BUDGET_CHARS,
    stats: dict[str, Any] | None = None,
    unread: set[int] | None = None,
    summaries: Summaries | None = None,
) -> list[Node]:
    """Refine ``structure`` in place and return it.

    ``mode``: ``"full"`` = merge + LLM expand (expand only when some page has
    text; needs ``llm`` and ``model``), ``"merge"`` = deterministic merge and
    same-page fusion only, ``"off"`` = unchanged. Up to ``max_rounds`` rounds,
    stopping after one that changes nothing; node ids are then renumbered in
    preorder. Same-page keepers keep a ``_same_page`` flag for
    :func:`glosa.summarize.summarize_tree`, which removes it.

    A fatal :class:`LLMError` (``err.fatal``) aborts the run; a per-prompt
    failure leaves out the headings of the pages it asked about. ``summary_words``
    prices each child's summary in the read-cost check. ``stats``, when given,
    receives the run's counters (rounds, merges, same_page_merges,
    same_page_dropped, expands, kept_collapsed), and ``unread`` the pages of long
    sections whose headings may be missing: the model refused the prompt, or the
    section is longer than ``MAX_EXPAND_WINDOWS`` prompts.

    With ``summaries`` (a :class:`~glosa.summarize.Summaries` of the same tree) the
    calls run on its pool, whose size replaces ``concurrency``, and the slots the outline
    has no use for start summaries. The caller finishes and closes it.
    """
    if mode not in OPTIMIZE_MODES:
        raise ConfigError("optimize must be 'full', 'merge' or 'off'")
    _check_structure(structure)
    counters = _Stats()
    if mode == "off" or not structure:
        if stats is not None:
            stats.update(counters.as_dict())
        return structure
    check_page_texts(page_texts)
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ConfigError("concurrency must be a positive integer")
    if isinstance(summary_words, bool) or not isinstance(summary_words, int) or summary_words < 0:
        raise ConfigError("summary_words must be a non-negative integer")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ConfigError("max_rounds must be a positive integer")
    if (
        isinstance(expand_budget_chars, bool)
        or not isinstance(expand_budget_chars, int)
        or expand_budget_chars < 1
    ):
        raise ConfigError("expand_budget_chars must be a positive integer")
    do_expand = mode == "full" and any(page_texts)
    if do_expand and (llm is None or not isinstance(model, str) or not model):
        raise ConfigError("optimize='full' needs an LLM client and a model")

    lines = _PageLines(page_texts)
    frozen: dict[int, Node] = {}  # id -> node; holding the node keeps its id from being reused
    pool = expander = None
    if do_expand:
        if summaries is None:
            pool = CallPool(concurrency, llm, "glosa-expand")
        expander = _Expander(
            page_texts,
            lines,
            llm=llm,  # type: ignore[arg-type]
            model=model,  # type: ignore[arg-type]
            usage=usage,
            reasoning_effort=reasoning_effort,
            pool=summaries.pool if summaries is not None else pool,  # type: ignore[arg-type]
            summaries=summaries,
            budget=expand_budget_chars,
            summary_words=summary_words,
            do_merge=True,
            frozen=frozen,
            stats=counters,
            unread=unread,
        )
    try:
        for round_no in range(1, max_rounds + 1):
            counters.rounds = round_no
            fused_before = counters.same_page_merges
            merge_same_page(structure, counters)
            merged = merge(structure, ROUTING_COST, frozen, counters)
            if merged:  # a collapsed subtree can land on a sibling's pages
                merge_same_page(structure, counters)
            expanded = False
            if expander is not None:
                expander.settled(structure)
                expanded = expander.run(structure, TRIGGER_PAGES)
            if not (counters.same_page_merges > fused_before or merged or expanded):
                break
    except BaseException as exc:
        if pool is not None:
            pool.close(exc)  # ends the calls in flight
        raise
    if pool is not None:
        pool.close()
    write_node_id(structure)
    if stats is not None:
        stats.update(counters.as_dict())
    return structure
