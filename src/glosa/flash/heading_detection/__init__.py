# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Per-page heading-candidate detection. This module builds and filters heading candidates from page blocks. It combines
numbering recognition, chapter/appendix keywords, local neighbor geometry,
font/style signals, cross-page rejection, and page-level candidate filtering
before handing candidates to outline assembly.
"""


from .candidates import (
    PageScanState,
    make_body_heading_candidate,
    make_heading_candidate,
    make_numbered_candidate,
    make_plain_candidate,
    push_candidate,
)
from .detectors import (
    classify_heading,
    detect_box_heading,
    detect_chapter_appendix,
    detect_labeled_heading,
    detect_numbered_heading,
    has_competing_labeled_heading,
    is_acceptable_heading,
    is_too_wide_for_heading,
    passes_neighbor_check,
    try_classify_heading,
)
from .keyword_tables import (
    ABSTRACT_KEYWORDS_SET,
    ABSTRACT_KEYWORDS_TRIE,
    APPENDIX_KEYWORDS_TRIE,
    APPENDIX_SECTION_TRIE,
    BOX_KEYWORD_TRIE,
    CHAPTER_WORDS_TRIE,
    DEAD_DIGIT_RE,
    ENGLISH_WORD_TO_NUMBER,
    FORMULA_CHAR_WEIGHTS,
    INTRODUCTION_SECTION_TRIE,
    KEYWORDS_SECTION_TRIE,
    REFERENCES_SET,
    REFERENCES_TRIE,
    ROMAN_NUMERAL_MAP,
    SECTION_KEYWORDS_TRIE,
)
from .neighbors import (
    BlockNeighborCache,
    PageNeighborMap,
    body_neighbor_above,
    closest_body_neighbor_above,
    compute_bucket_span,
    neighbor_above,
    neighbor_right,
)
from .page_scan import (
    DocCandidateCollector,
    build_doc_heading_candidates,
    filter_page_candidates,
    find_section_openers,
    scan_page_headings,
)
from .style_detectors import (
    detect_font_heading,
    detect_heading_with_body,
)
from .text_checks import (
    has_substantive_content,
    is_cover_page,
    is_equation_adjacent_line,
    is_heading_continuation,
    letter_to_ordinal,
    matches_abstract,
    matches_references,
    similar_style,
    token_to_number,
    vertically_close,
)

__all__ = [
    "SECTION_KEYWORDS_TRIE", "ABSTRACT_KEYWORDS_TRIE", "ABSTRACT_KEYWORDS_SET", "REFERENCES_TRIE", "REFERENCES_SET", "APPENDIX_SECTION_TRIE", "INTRODUCTION_SECTION_TRIE", "BOX_KEYWORD_TRIE", "KEYWORDS_SECTION_TRIE", "CHAPTER_WORDS_TRIE", "APPENDIX_KEYWORDS_TRIE",
    "ROMAN_NUMERAL_MAP", "ENGLISH_WORD_TO_NUMBER", "FORMULA_CHAR_WEIGHTS", "DEAD_DIGIT_RE",
    "is_heading_continuation", "similar_style", "matches_abstract", "matches_references", "vertically_close", "is_equation_adjacent_line", "has_substantive_content", "is_cover_page", "token_to_number", "letter_to_ordinal",
    "BlockNeighborCache", "compute_bucket_span", "neighbor_above", "body_neighbor_above", "neighbor_right", "closest_body_neighbor_above",
    "PageNeighborMap", "PageScanState", "DocCandidateCollector", "filter_page_candidates",
    "classify_heading", "is_acceptable_heading", "try_classify_heading", "push_candidate", "detect_numbered_heading", "make_heading_candidate", "detect_labeled_heading", "make_body_heading_candidate", "detect_heading_with_body", "detect_chapter_appendix",
    "is_too_wide_for_heading", "passes_neighbor_check", "make_plain_candidate", "make_numbered_candidate", "has_competing_labeled_heading", "detect_font_heading", "scan_page_headings", "detect_box_heading",
    "build_doc_heading_candidates",
    "find_section_openers",
]
