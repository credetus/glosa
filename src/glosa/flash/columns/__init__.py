# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""
Column detection via sweep-line gutter scoring and recursive page splitting.

The detector builds horizontal and vertical sweep events, scores candidate
gutters, assigns column indexes to lines, and returns column rectangles used by
the second line-clustering pass. Direction code 0 scans vertical positions to
find row breaks; direction code 1 scans horizontal positions to find column
breaks.
"""




# Detect TOC dot leaders ("... 5", "....3"). Gutter scoring rejects a split
# candidate when too many dot-leader lines straddle the gap, because a TOC page
# should remain in one reading region (``_unicode.ends_with_dot_leader``).

from .gutters import (
    ColumnDetectionContext,
    SplitCandidate,
    SweepEvent,
    collect_gutter_candidates,
)
from .splitting import (
    assign_column_index,
    columns_to_x_bounds,
    detect_columns,
    recursive_split,
)

__all__ = [
    "SweepEvent",
    "SplitCandidate",
    "ColumnDetectionContext",
    "collect_gutter_candidates",
    "assign_column_index",
    "recursive_split",
    "detect_columns",
    "columns_to_x_bounds",
]
