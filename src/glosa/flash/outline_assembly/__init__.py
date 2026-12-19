# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Outline assembly chain. This module turns heading candidates and labeled section regions into the final
nested outline tree. It groups candidates by numbering depth, style signature,
script compatibility, document order, and local clusters, then serializes the
tree into nested dicts.
"""




# --------------------------------------------------------------------------- #
# Numbering-pattern clique selection.
# --------------------------------------------------------------------------- #



from .assembly import (
    assemble_outline,
    build_heading_from_block,
    compute_max_heading_gap,
    has_table_or_prominent,
    mark_outline_block_types,
    outline_to_dict_tree,
)
from .candidates import (
    HeadingCandidate,
    OutlineNode,
    cached_signature,
    compare_heading_order,
    has_style_neighbor,
    heading_order_key,
    heading_signature,
    is_in_oo_range,
    parent_signature,
)
from .cliques import (
    CliqueFilterContext,
    detect_body_headings,
    find_keyword_clique,
    interleave_clusters,
    partition_candidates,
)
from .selection import (
    HierarchyStack,
    extract_sub_headings,
    extract_top_level_headings,
    find_parent_heading,
    is_chapter_outline_valid,
    is_outline_valid,
    min_font_distance,
    push_heading_to_state,
    should_reject_heading,
)
from .style_context import (
    NumberingTrie,
    OutlineContext,
    OutlineState,
    StyleCluster,
    compare_heading_depth,
    count_sibling_numberings,
    has_conflict_in_context,
    insert_numbering,
    is_compatible_with_context,
    pick_style_bucket,
)

__all__ = [
    "HeadingCandidate", "OutlineNode",
    "compare_heading_order", "heading_order_key", "compare_heading_depth",
    "heading_signature", "parent_signature", "cached_signature", "is_in_oo_range", "has_style_neighbor", "pick_style_bucket", "has_conflict_in_context", "is_compatible_with_context",
    "StyleCluster", "OutlineContext", "NumberingTrie", "insert_numbering", "count_sibling_numberings",
    "OutlineState",
    "find_keyword_clique", "detect_body_headings", "CliqueFilterContext",
    "partition_candidates", "interleave_clusters", "push_heading_to_state", "should_reject_heading", "find_parent_heading", "HierarchyStack", "extract_sub_headings", "min_font_distance",
    "extract_top_level_headings", "is_outline_valid", "is_chapter_outline_valid", "mark_outline_block_types", "compute_max_heading_gap", "has_table_or_prominent",
    "build_heading_from_block",
    "assemble_outline",
    "outline_to_dict_tree",
]
