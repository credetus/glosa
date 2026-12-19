# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Per-page pipeline orchestration. For each page, the extractor builds initial lines, computes page statistics,
detects columns, reclusters lines with column awareness, removes line-number
artifacts, recomputes statistics, and assigns reading order.
"""




from .line_numbers import (
    LineNumberCluster,
    init_line_number_cluster,
    nearest_cluster,
    strip_line_numbers,
    validate_line_number_cluster,
)
from .page_view import (
    PageView,
    assign_reading_order,
    process_page,
)

__all__ = [
    "assign_reading_order",
    "LineNumberCluster",
    "init_line_number_cluster",
    "nearest_cluster",
    "validate_line_number_cluster",
    "strip_line_numbers",
    "PageView",
    "process_page",
]
