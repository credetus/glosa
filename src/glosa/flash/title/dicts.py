# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Dictionary tables for title detection."""

from __future__ import annotations

import unicodedata

from .._lazy import LazySet, dict_phrases
from ..data import dictionary

# --------------------------------------------------------------------------- #
# Load title-label and institution dictionaries #
# --------------------------------------------------------------------------- #


def _normalize_text_key(text: str) -> str:
    """NFKC + strip + collapse-whitespace + lowercase."""
    return " ".join(unicodedata.normalize("NFKC", text).strip().split()).lower()


# The title-label dictionary is a token phrase table because it handles the multi-token
# "Title:" match; institution words are single-token, so they use set
# membership on the normalized token. Both are built on first use.
TITLE_LABEL_TRIE = dict_phrases("title")
INSTITUTION_WORDS = LazySet(lambda: frozenset(dictionary("institution_words")))
