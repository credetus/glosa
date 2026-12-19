# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Line clustering pipeline.

The initial pass walks spans in document order and groups them into lines using
an in-line continuation test, while also collapsing overstrike duplicates
(artificial-bold rendering where the same glyph is painted twice). The merge
pass inserts lines into a sorted structure keyed by top-desc reading order,
looks up predecessor/successor neighbors, and either merges the new line into a
neighbor or keeps it separate. Neighbor lookup is inclusive of an exact
reading-order key match, so the successor uses ``bisect_left`` and the
predecessor uses ``bisect_right - 1``.
"""




from .build import (
    LinesContainer,
    build_initial_lines,
    cluster_lines,
)
from .merge_rules import (
    pick_closer_neighbor,
    should_merge_lines,
    span_continues_line,
    vertical_distance_in_line_heights,
)

# --------------------------------------------------------------------------- #
# Combined helper #
# --------------------------------------------------------------------------- #


__all__ = [
    "span_continues_line",
    "vertical_distance_in_line_heights",
    "pick_closer_neighbor",
    "should_merge_lines",
    "build_initial_lines",
    "cluster_lines",
    "LinesContainer",
]
