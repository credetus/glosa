# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Dictionary-backed keyword tries and shared regexes."""

from __future__ import annotations

from typing import Optional

from .._lazy import LazyTable, dict_phrases, dict_trie, lazy_phrases, lazy_trie
from ..data import read_json
from ..model import (
    _strip_diacritics,
)
from ..tokens import (
    BuiltTrie,
    TokenView,
)

# --------------------------------------------------------------------------- #
# Dictionary keyword tables (built lazily, on first use) #
# --------------------------------------------------------------------------- #
# The ``*_TRIE`` names are kept from the reference. Tables that are only
# prefix-matched are compact ``PhraseSet``s; COPYRIGHT and VOLUME_WORDS are also
# searched anywhere in a token run (``_search_trie``), so they stay
# Aho-Corasick tries. Tables over the same lists are shared across modules.


def _dict_trie(key: str) -> LazyTable:
    """The shared case-folded prefix-match table over one ``dictionaries.json`` list."""
    return dict_phrases(key)


COPYRIGHT_TRIE = lazy_trie(lambda: ["Copyright", "©"])    # inline list; Aho-Corasick + prefix
VOLUME_WORDS_TRIE = dict_trie("volume_words")             # Aho-Corasick
TOC_TITLES_TRIE = _dict_trie("toc_titles")
FIGURE_KEYWORDS_TRIE = _dict_trie("ai_section_keywords")
_TABLE_KEYWORDS_TRIE = _dict_trie("table_keywords")
TABLE_KEYWORDS_TRIE = _TABLE_KEYWORDS_TRIE

_CHART_KEYWORDS_TRIE = _dict_trie("chart_keywords")
CHART_KEYWORDS_TRIE = _CHART_KEYWORDS_TRIE
APPENDIX_SECTION_TRIE = _dict_trie("appendices_dict")
INTRODUCTION_SECTION_TRIE = _dict_trie("introduction_dict")
BOX_KEYWORD_TRIE = lazy_phrases(lambda: ["box"])            # inline list
KEYWORDS_SECTION_TRIE = _dict_trie("keywords_dict")

# Multilingual boilerplate phrase trie: publisher and proceeding headers plus
# stock acknowledgement openers such as "First of all I would like to thank".
# Used by the body-paragraph gate to reject boilerplate as non-body.
# Phrase list stored as a data asset.
BOILERPLATE_TRIE = lazy_phrases(lambda: read_json("boilerplate_phrases.json"))

# Dot-leader and page-number gates (Unicode \p{Number} by general category; see
# ``_unicode``). The leading class is ASCII 1-9 + fullwidth 1-9 (U+FF11-FF19);
# it does NOT admit fullwidth zero U+FF10.
#   has_dot_leader_row(text)  ==  ([.][WS]*){5,}[WS]*[1-9１-９]\p{Number}*\Z  (search)
#   page_number_only(text)    ==  group 1 of ^[ |]*([1-9１-９]\p{Number}*)[ |]*\Z


def _search_trie(trie: BuiltTrie | LazyTable, tokens) -> Optional[TokenView]:
    """Return the shortest earliest Aho-Corasick trie match for ``tokens``."""
    from ..tokens import aho_corasick_tokens as _real_bh
    return _real_bh(trie, tokens)


def _normalize_text_key(text: str) -> str:
    """Strip diacritics only; callers lowercase first when a case-folded key is needed."""
    return _strip_diacritics(text)
