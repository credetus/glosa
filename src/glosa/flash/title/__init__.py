# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Document-title detection. The scoring formula is the heart of title detection: score is a product of layout, recurrence, label, script, width, numbering, punctuation, alignment, and page-position factors. Each factor is in roughly ``[0.1, 3.0]-- the product can grow to a few
thousand for a strong title candidate. The factors are documented in the
scoring body. The multilingual title-keyword and institution-word sets are stored in
``data/dictionaries.json`` as ``title`` and ``institution_words``.
"""


from .detect import (
    TitleSearchState,
    detect_title,
)
from .dicts import (
    INSTITUTION_WORDS,
    TITLE_LABEL_TRIE,
)
from .scoring import (
    TitleCandidate,
    is_cover_like_page,
    is_title_candidate_block,
    score_title_candidate,
)

__all__ = ["is_title_candidate_block", "score_title_candidate", "TitleSearchState", "TitleCandidate", "detect_title", "is_cover_like_page", "TITLE_LABEL_TRIE", "INSTITUTION_WORDS"]
