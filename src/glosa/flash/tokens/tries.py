# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Keyword tables over token runs, and token trimming utilities.

Two table kinds share one matching API (``trie_prefix_match``,
``trie_full_match``, ``strip_trie_match``):

* :class:`PhraseSet`: prefix matching only. It keeps the normalized token
  tuple of every phrase in a frozenset, plus a sorted array of chained hashes of
  every proper phrase prefix that is only used to stop scanning early. Its
  results are exactly those of a :class:`BuiltTrie` over the same phrases, at a
  fraction of the memory (the 5,904-phrase boilerplate table drops from about
  12 MB of trie nodes to about 1 MB).
* :class:`BuiltTrie`: a node trie with Aho-Corasick failure and
  dictionary-suffix links, kept for the few small tables that are searched
  anywhere inside a token run (``aho_corasick_tokens``).

Both normalize phrase tokens and document tokens alike: optional lowercasing,
then diacritic stripping (NFD, drop U+0300-U+036F, NFC). Either may be wrapped
in a :class:`glosa.flash._lazy.LazyTable` that builds it on first use.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from typing import Any, Iterable, Optional, Union

from .._lazy import LazyTable
from ..model import (
    _strip_diacritics,
    char_category,
)
from .token_types import (
    TokenView,
    can_extend_token,
    enumerate_tokens,
    first_token,
    is_trimmable_token,
    last_token,
    wrap_tokens,
)

# --------------------------------------------------------------------------- #
# Shared normalization and phrase tokenization.
# --------------------------------------------------------------------------- #


def _de_norm(text: str, case_fold: bool) -> str:
    """Normalize a token for table lookup: optional lowercasing, then NFD, combining-mark (U+0300-U+036F) stripping and NFC recomposition. No compatibility normalization."""
    if text.isascii():
        # NFD/NFC are the identity on ASCII and no ASCII char is a combining
        # mark, so only the case fold applies.
        return text.lower() if case_fold else text
    return _strip_diacritics(text.lower() if case_fold else text)


def phrase_tokens(entry: str) -> list[str]:
    """Split a dictionary phrase into tokens with the document tokenizer's category rules.

    Whitespace separates tokens and never belongs to one; a category change that
    ``can_extend_token`` refuses starts a new token. This keeps
    punctuation-attached phrases such as ``vol.`` and ``etc.`` aligned with
    document tokenization.
    """
    tokens: list[str] = []
    current = ""
    previous_category = 0
    for char in entry:
        cat = char_category(char)
        if cat == 10 or (current and not can_extend_token(previous_category, cat, char)):
            if current:
                tokens.append(current)
            current = ""
        if cat != 10:
            current += char
        previous_category = cat
    if current:
        tokens.append(current)
    return tokens


# --------------------------------------------------------------------------- #
# Compact prefix-match table.
# --------------------------------------------------------------------------- #

# Start value of the chained prefix hash; any constant works.
_PREFIX_SEED = 0x51F0


class PhraseSet:
    """Prefix-match keyword table with the results of a trie over the same phrases.

    ``phrases`` holds the normalized token tuple of every non-empty phrase (in
    match direction). ``prefix_hashes`` is a sorted ``array('q')`` of
    ``hash((h, token))`` chains over every PROPER prefix: when the chain of the
    tokens read so far is absent, no phrase extends them and the scan stops
    (the trie's "no child" break). A hash collision can only delay that stop;
    every match is confirmed against ``phrases`` exactly.
    """

    __slots__ = ("case_fold", "max_len", "phrases", "prefix_hashes", "reverse")

    def __init__(self, entries: Iterable[str], case_fold: bool = True, reverse: bool = False):
        interned: dict[str, str] = {}
        phrases: set[tuple[str, ...]] = set()
        prefixes: set[int] = set()
        max_len = 0
        for entry in entries:
            parts = phrase_tokens(entry)
            if not parts:
                continue   # an empty phrase can never match (the trie root is never tested)
            if reverse:
                parts.reverse()
            key = tuple(interned.setdefault(norm, norm) for norm in (_de_norm(part, case_fold) for part in parts))
            phrases.add(key)
            chained = _PREFIX_SEED
            for token in key[:-1]:
                chained = hash((chained, token))
                prefixes.add(chained)
            if len(key) > max_len:
                max_len = len(key)
        self.phrases: frozenset[tuple[str, ...]] = frozenset(phrases)
        self.prefix_hashes = array("q", sorted(prefixes))
        self.max_len = max_len
        self.case_fold = case_fold
        self.reverse = reverse

    def __len__(self) -> int:
        return len(self.phrases)

    def _extends(self, chained: int) -> bool:
        """Whether some phrase may continue past the prefix whose chained hash is ``chained``."""
        hashes = self.prefix_hashes
        index = bisect_left(hashes, chained)
        return index < len(hashes) and hashes[index] == chained

    def match_length(self, tokens: TokenView) -> int:
        """Token count of the longest phrase that ``tokens`` (already in match direction) start with; 0 if none."""
        limit = min(tokens.length, self.max_len)
        if limit <= 0:
            return 0
        phrases = self.phrases
        case_fold = self.case_fold
        sequence = tokens.primary_slot
        cursor = tokens.start
        step = tokens.dir
        key: tuple[str, ...] = ()
        chained = _PREFIX_SEED
        best = 0
        count = 0
        while True:
            norm = _de_norm(sequence[cursor].str, case_fold)
            key += (norm,)
            count += 1
            if key in phrases:
                best = count
            if count >= limit:
                break
            chained = hash((chained, norm))
            if not self._extends(chained):
                break
            cursor += step
        return best


# --------------------------------------------------------------------------- #
# Aho-Corasick token trie.
# --------------------------------------------------------------------------- #


class TrieConfig:
    """Trie configuration: reverse-match mode and case-fold mode."""

    __slots__ = ("primary_slot", "secondary_slot")

    def __init__(self):
        self.primary_slot: bool = False
        self.secondary_slot: bool = False


class BuiltTrie:
    """Built trie wrapper containing the root node and a reverse-match flag."""

    __slots__ = ("secondary_slot", "primary_slot")

    def __init__(self, primary_item: "TrieNode", candidate_flag: bool):
        self.secondary_slot = primary_item   # root node
        self.primary_slot = candidate_flag   # reverse-match flag


KeywordTable = Union[PhraseSet, BuiltTrie, LazyTable]


def resolve_table(table: KeywordTable) -> Union[PhraseSet, BuiltTrie]:
    """The built table behind a lazy proxy (built on first use)."""
    if isinstance(table, LazyTable):
        return table.get()
    return table


def _is_reverse(table: Union[PhraseSet, BuiltTrie]) -> bool:
    return table.reverse if isinstance(table, PhraseSet) else table.primary_slot


def set_reverse(primary_item: TrieConfig) -> TrieConfig:
    """set reverse flag."""
    primary_item.primary_slot = True
    return primary_item


def set_case_fold(primary_item: TrieConfig, other_flag: bool) -> TrieConfig:
    """set case-fold flag."""
    primary_item.secondary_slot = other_flag
    return primary_item


class TrieNode:
    """- trie node."""

    __slots__ = ("str", "depth", "primary_slot", "children", "dict_suffix_link", "failure_link", "is_terminal", "payload")

    def __init__(self, other_text: str, depth: int, case_fold: bool):
        self.str = other_text
        self.depth = depth
        self.primary_slot = case_fold
        self.children: dict[str, "TrieNode"] = {}
        self.dict_suffix_link = None
        self.failure_link: Optional["TrieNode"] = None
        self.is_terminal = False
        self.payload = None

    def normalize(self, other_text: str) -> str:
        return _de_norm(other_text, self.primary_slot)


def trie_insert_step(node: TrieNode, other_text: str) -> TrieNode:
    """walk one child, creating if absent."""
    key = node.normalize(other_text)
    child = node.children.get(key)
    if child is None:
        child = TrieNode(key, node.depth + 1, node.primary_slot)
        node.children[key] = child
    return child


def trie_walk_step(node: TrieNode, other_text: str) -> TrieNode:
    """Walk one child; if absent, fall back through failure links (iteratively; ends at the root)."""
    key = node.normalize(other_text)
    while True:
        child = node.children.get(key)
        if child is not None:
            return child
        if node.failure_link is None:
            return node
        node = node.failure_link


def aho_corasick_match(trie: KeywordTable, tokens) -> Optional[dict]:
    """Aho-Corasick walk over a trie. Returns the shortest earliest terminal match and its payload. Dictionary-suffix matches use the suffix depth for match length while retaining the current node payload, which is load-bearing for edge cases."""
    trie = resolve_table(trie)
    if not isinstance(trie, BuiltTrie):
        raise TypeError("Aho-Corasick search needs a BuiltTrie, not a prefix-only PhraseSet")
    if isinstance(tokens, list):
        tokens = wrap_tokens(tokens)
    if trie.primary_slot:
        tokens = tokens.reverse()
    matched_tokens: Optional[TokenView] = None
    matched_reverse = None
    earliest_start = -1
    node: TrieNode = trie.secondary_slot   # root node
    for entry in enumerate_tokens(tokens):
        index = entry["index"]
        token = entry["token"]
        node = trie_walk_step(node, token.str)
        depth = node.depth if node.is_terminal else 0
        if depth > 0 and (earliest_start < 0 or index - depth + 1 <= earliest_start):
            earliest_start = index - depth + 1
            matched_tokens = tokens.slice(earliest_start, index + 1)
            matched_reverse = node.payload
            if trie.primary_slot:
                matched_tokens = matched_tokens.reverse()
        kb_node = node.dict_suffix_link
        kb_depth = kb_node.depth if kb_node is not None else 0
        if kb_depth > 0 and (earliest_start < 0 or index - kb_depth + 1 <= earliest_start):
            earliest_start = index - kb_depth + 1
            matched_tokens = tokens.slice(earliest_start, index + 1)
            matched_reverse = node.payload

            if trie.primary_slot:
                matched_tokens = matched_tokens.reverse()
        # Once a match exists and the current path start has moved past the
        # earliest match start, no later token can produce an earlier match.
        if earliest_start >= 0 and index - node.depth + 1 > earliest_start:
            break
    if matched_tokens is None:
        return None
    return {"tokens": matched_tokens, "payload": matched_reverse}


def aho_corasick_tokens(trie: KeywordTable, tokens) -> Optional[TokenView]:
    """Return only the matched token view from an Aho-Corasick match."""
    token = aho_corasick_match(trie, tokens)
    return token["tokens"] if token is not None else None


class TrieBuilder:
    """Trie builder context holding the root node and configuration."""

    __slots__ = ("primary_slot", "secondary_slot")

    def __init__(self, query_value: TrieConfig):
        self.primary_slot = TrieNode("", 0, query_value.secondary_slot)   # root node
        self.secondary_slot = query_value                # the config


def _trie_insert_entry(builder: TrieBuilder, entry: str, payload: Optional[Any] = None) -> None:
    """Insert one phrase into the trie after character-by-character tokenization (``phrase_tokens``). The optional payload is stored only on an empty terminal payload slot."""
    node = builder.primary_slot
    tokens = phrase_tokens(entry)
    if builder.secondary_slot.primary_slot:
        tokens.reverse()
    for tok in tokens:
        node = trie_insert_step(node, tok)
    node.is_terminal = True
    # Payload assignment uses truthiness: falsy payloads are skipped, and falsy
    # existing payloads are overwritten. In this package payloads are non-empty
    # dictionary-like objects, so the truthiness contract is stable.
    if payload and not node.payload:
        node.payload = payload


def trie_bulk_insert(builder: TrieBuilder, entries, payload: Optional[Any] = None) -> None:
    """Bulk-insert phrases into ``builder`` with a shared terminal payload."""
    for entry in entries:
        _trie_insert_entry(builder, entry, payload)


def _trie_finalize(builder: TrieBuilder) -> BuiltTrie:
    """Assign Aho-Corasick failure links and dictionary-suffix links with breadth-first traversal, then return a built trie wrapper."""
    from collections import deque

    root = builder.primary_slot
    queue: deque = deque([root])
    while queue:
        node = queue.popleft()
        for child in node.children.values():
            queue.append(child)
            # failure link: longest proper suffix that is a prefix in the trie
            trie = node
            while trie.failure_link is not None:
                child.failure_link = trie.failure_link.children.get(trie.failure_link.normalize(child.str))
                if child.failure_link is not None:
                    break
                trie = trie.failure_link
            if child.failure_link is None:
                child.failure_link = root
            # dictionary-suffix link: nearest failure ancestor that is terminal
            trie = child.failure_link
            while trie is not None:
                if trie.is_terminal:
                    child.dict_suffix_link = trie
                    break
                trie = trie.failure_link

    return BuiltTrie(builder.primary_slot, builder.secondary_slot.primary_slot)


def build_trie(strings: Iterable[str], other_trie: Optional[TrieConfig] = None) -> BuiltTrie:
    """Build an Aho-Corasick trie from a list of phrase strings."""
    if other_trie is None:
        other_trie = TrieConfig()
    builder = TrieBuilder(other_trie)
    for trie in strings:
        _trie_insert_entry(builder, trie)
    return _trie_finalize(builder)


# --------------------------------------------------------------------------- #
# Matching API shared by both table kinds.
# --------------------------------------------------------------------------- #


def trie_prefix_match(trie: KeywordTable, tokens) -> Optional[TokenView]:
    """Return the longest prefix of ``tokens`` that is a phrase of the table (None if none)."""
    table = resolve_table(trie)
    # ``tokens`` may be a TokenView or a list; coerce.
    if isinstance(tokens, list):
        tokens = wrap_tokens(tokens)
    if isinstance(table, PhraseSet):
        if table.reverse:
            tokens = tokens.reverse()
        length = table.match_length(tokens)
        if length <= 0:
            return None
        view = tokens.slice(0, length)
        return view.reverse() if table.reverse else view

    if table.primary_slot:
        tokens = tokens.reverse()
    matched: Optional[TokenView] = None
    node: TrieNode = table.secondary_slot   # root node
    for entry in enumerate_tokens(tokens):
        if not node.children:
            break
        index = entry["index"]
        token = entry["token"]
        next_node = node.children.get(node.normalize(token.str))
        if next_node is None:
            break
        node = next_node
        if node.is_terminal:
            slice_view = tokens.slice(0, index + 1)
            if table.primary_slot:
                slice_view = slice_view.reverse()
            matched = slice_view
    return matched


def _trie_full_match(trie: KeywordTable, tokens) -> bool:
    """full-match check."""
    result = trie_prefix_match(trie, tokens)
    if isinstance(tokens, list):
        tokens_view = wrap_tokens(tokens)
    else:
        tokens_view = tokens
    return result is not None and result.length == tokens_view.length


trie_full_match = _trie_full_match


# --------------------------------------------------------------------------- #
# Token-list strip helpers.
# --------------------------------------------------------------------------- #


def strip_trie_match(tokens: TokenView, other_trie: KeywordTable) -> TokenView:
    """Strip a matching keyword sequence from a token view."""
    trie = trie_prefix_match(other_trie, tokens)
    if trie is None:
        return tokens
    if _is_reverse(resolve_table(other_trie)):
        return tokens.slice(0, tokens.length - trie.length)
    return tokens.slice(trie.length)


def strip_leading_if_in(tokens: TokenView, other_items: set) -> TokenView:
    """Strip the leading token if its text is in the provided set."""
    first = first_token(tokens)
    if tokens.length > 0 and first is not None and first.str in other_items:
        return tokens.slice(1)
    return tokens


# Six comma variants only, not general punctuation.
COMMA_CHARS: set[str] = {",", "﹐", "，", "、", "﹑", "､"}


def strip_trailing_comma(tokens: TokenView) -> TokenView:
    """Strip a trailing comma token."""
    last = last_token(tokens)
    if tokens.length > 0 and last is not None and last.str in COMMA_CHARS:
        return tokens.slice(0, tokens.length - 1)
    return tokens


def is_comma_token(token) -> bool:
    """Return True when the token string is one of the supported comma variants."""
    return token is not None and token.str in COMMA_CHARS


def trim_trailing_punct(tokens: TokenView) -> TokenView:
    """Trim trailing punctuation-like tokens."""
    end = tokens.length
    while end > 0:
        tok = tokens.token_at(end - 1)
        if tok is None or not is_trimmable_token(tok):
            break
        end -= 1
    return tokens.slice(0, end)
