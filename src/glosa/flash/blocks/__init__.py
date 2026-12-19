# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Block clustering. This module walks page lines in reading order, extends nearby compatible
blocks, starts a new block when no neighbor fits, and then splits simple
"heading + body" two-line blocks where the first line is a standalone section
heading. The clustering pass must return blocks, not raw lines. Reading-order assignment
then uses each block's first line to find the column index; doing that on raw
lines would read an unrelated first-span flag.
"""


from .build import (
    cluster_lines_into_blocks,
    split_heading_body_blocks,
)
from .join_rules import (
    SECTION_HEADING_TABLES,
    BlockClusterContext,
    should_join_line_to_block,
)

__all__ = ["BlockClusterContext", "should_join_line_to_block", "cluster_lines_into_blocks", "split_heading_body_blocks", "SECTION_HEADING_TABLES"]
