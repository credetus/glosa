# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Dictionary-backed keyword tries, keyword sets, and numbering tables."""

from __future__ import annotations

import re

from .._lazy import LazySet, dict_phrases, lazy_phrases
from ..data import dictionary
from ..model import (
    _strip_diacritics,
)

# --------------------------------------------------------------------------- #
# Dictionary keyword tables (case-folded, prefix-match ``PhraseSet``s, built on
# first use and shared with the other modules that use the same lists) #
# --------------------------------------------------------------------------- #


SECTION_KEYWORDS_TRIE = dict_phrases("section_keywords")          # general sections
ABSTRACT_KEYWORDS_TRIE = dict_phrases("abstract_keywords")        # abstract
REFERENCES_TRIE = dict_phrases("references")                      # references
APPENDIX_SECTION_TRIE = dict_phrases("appendices_dict")           # appendix
INTRODUCTION_SECTION_TRIE = dict_phrases("introduction_dict")     # introduction
BOX_KEYWORD_TRIE = lazy_phrases(lambda: ["box"])
KEYWORDS_SECTION_TRIE = dict_phrases("keywords_dict")             # keywords
CHAPTER_WORDS_TRIE = dict_phrases("chapter_words")                # chapter
APPENDIX_KEYWORDS_TRIE = dict_phrases("appendix_keywords")        # appendix (hi)

# Whole-text lookup sets use normalized lowercase strings. The normalization is
# NFD -> strip combining marks (U+0300-U+036F) -> NFC; it is diacritic stripping,
# not compatibility folding.
def _normalize_text_key(text: str) -> str:
    return _strip_diacritics(text)

# Whole-text lookup sets for abstract and references headings.
# Abstract headings are matched diacritic-insensitively; references are not.
ABSTRACT_KEYWORDS_SET = LazySet(lambda: frozenset(_strip_diacritics(text_value.lower()) for text_value in dictionary("abstract_keywords")))
REFERENCES_SET = LazySet(lambda: frozenset(text_value.lower() for text_value in dictionary("references")))


# Numbered heading prefix: leading ASCII/fullwidth 1-9, followed by Unicode
# numeric code points, punctuation, and whitespace or an uppercase letter. The
# leading class deliberately excludes fullwidth zero (U+FF10).
#   numbered_prefix(text) == group 1 of ^([1-9１-９]\p{Number}*)[ .-](?:[WS]|\p{Lu})

# Equation separator fallback. This intentionally matches only the literal
# string pattern around ``p{Number}``, so the branch remains inert for ordinary
# numeric text.
DEAD_DIGIT_RE = re.compile(r"^.p\{Number\}+.$")

# Trie of equation-like keywords ("equation", "eqn", "eq", plus multilingual
# variants).
EQUATION_KEYWORDS_TRIE = lazy_phrases(lambda: [
        "equation", "equation.", "eqn", "eqn.", "eq", "eq.",
        "ecuación", "equação", "gleichung", "equazione", "ekvation",
        "yhtälö", "ligning", "persamaan", "denklem", "ecuația",
        "equació", "rovnica", "rovnice", "równanie", "vergelijking",
        "jednadžba", "jöfnu", "võrrand", "vienādojums", "lygtis",
        "enačba", "egyenlet", "phương trình", "εξίσωση",
        "方程", "방정식", "уравнение", "рівняння", "раўнанне", "једначина",
])


# Roman and English number words used by heading numbering detectors.
ENGLISH_WORD_TO_NUMBER = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
ROMAN_NUMERAL_MAP = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7,
    "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13,
    "XIV": 14, "XV": 15, "XVI": 16, "XVII": 17, "XVIII": 18, "XIX": 19, "XX": 20,
}


# Special-character weights used by equation-content scoring.
FORMULA_CHAR_WEIGHTS = {
    "=": 10, "{": 5, "}": 5, "+": 5, "/": 3, "*": 3,
    "-": 1, "~": 1, "[": 1, "]": 1, "(": 1, ")": 1,
}
