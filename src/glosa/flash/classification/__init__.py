# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""
Block classification for header/footer, watermark, boilerplate, TOC-page, and
reference-list marking. The module combines recurrence hashes, page-number
patterns, body-paragraph gates, cross-page geometry, and numeric-column
clustering. The dot-leader and page-number gates intentionally use Unicode
number properties so fullwidth and non-Latin digits are handled consistently.
"""


from .body_text import (
    is_body_paragraph,
    longest_word_and_number,
    normalized_block_text,
    record_recurring_text,
    span_page_number,
    span_style_text_key,
)
from .header_footer import (
    EditBudget,
    HeaderFooterContext,
    PageMarkState,
    bounded_edit_distance,
    detect_header_footer,
    find_cross_page_match,
    has_adjacent_page_numbers,
    is_header_positioned,
    mark_header_footer,
    record_marked_block,
    walk_from_page_edge,
)
from .keyword_tables import (
    APPENDIX_SECTION_TRIE,
    BOX_KEYWORD_TRIE,
    CHART_KEYWORDS_TRIE,
    COPYRIGHT_TRIE,
    FIGURE_KEYWORDS_TRIE,
    INTRODUCTION_SECTION_TRIE,
    KEYWORDS_SECTION_TRIE,
    TABLE_KEYWORDS_TRIE,
    TOC_TITLES_TRIE,
    VOLUME_WORDS_TRIE,
    _normalize_text_key,
)
from .toc_boilerplate import (
    NumberColumnCluster,
    detect_toc_range,
    extract_number_column,
    is_boilerplate_block,
    mark_build_steps,
    mark_toc_and_boilerplate,
    mark_watermarks,
    pick_nearer_cluster,
    running_contents_links,
)

__all__ = [
    "is_body_paragraph", "record_recurring_text", "span_style_text_key", "normalized_block_text", "span_page_number", "longest_word_and_number", "record_marked_block", "PageMarkState", "is_header_positioned", "has_adjacent_page_numbers", "mark_header_footer", "walk_from_page_edge", "find_cross_page_match",
    "HeaderFooterContext", "detect_header_footer", "mark_watermarks",
    "is_boilerplate_block", "NumberColumnCluster", "extract_number_column", "pick_nearer_cluster", "detect_toc_range", "running_contents_links", "mark_build_steps", "mark_toc_and_boilerplate",
    "EditBudget", "bounded_edit_distance",
    "COPYRIGHT_TRIE", "VOLUME_WORDS_TRIE", "TOC_TITLES_TRIE", "FIGURE_KEYWORDS_TRIE", "TABLE_KEYWORDS_TRIE", "CHART_KEYWORDS_TRIE", "APPENDIX_SECTION_TRIE", "INTRODUCTION_SECTION_TRIE", "BOX_KEYWORD_TRIE", "KEYWORDS_SECTION_TRIE",
    "_normalize_text_key",
]
