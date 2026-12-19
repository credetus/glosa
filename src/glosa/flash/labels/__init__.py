# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Keyword-labeled section and caption-region detection. This module finds blocks that look like figure/table/chart labels or named
sections, then extends each label forward or backward to claim the associated
body blocks. The resulting regions are used by classification and outline
assembly to avoid treating captions or labeled content as ordinary headings.
"""


from .caption_regions import (
    CaptionContext,
    CaptionedRegion,
    CaptionEntry,
    build_caption_regions,
    dedupe_caption_entries,
    detect_captions,
    extend_caption_region,
    iter_page_blocks,
)
from .caption_text import (
    PERIOD_CHARS,
    REFERENCE_PHRASE_TRIE,
    advance_past_line,
    caption_outranks,
    extract_structural_number,
    format_caption_label,
    is_number_separator,
    is_structural_number,
    is_uppercase_dominant,
    skip_bracketed_word,
    token_case_signal,
    trie_matches_all,
)

__all__ = [
    "PERIOD_CHARS", "is_structural_number", "is_number_separator", "extract_structural_number", "format_caption_label", "REFERENCE_PHRASE_TRIE",
    "is_uppercase_dominant", "trie_matches_all", "advance_past_line", "skip_bracketed_word", "token_case_signal", "caption_outranks",
    "CaptionEntry", "CaptionedRegion", "CaptionContext", "iter_page_blocks", "detect_captions", "dedupe_caption_entries", "extend_caption_region", "build_caption_regions",
]
