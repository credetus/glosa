# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""PDFium-backed text-item reconstruction from textpage chars and font handles.

The parser rebuilds content-stream text items from rendered characters while
keeping the geometry that line clustering and heading detection need. The merge
thresholds work on glyph advance, font size, text matrix scale, and the spacing
that char spacing, text-position operators and ``TJ`` adjustments introduce.

Per page, the reconstruction uses rendered character origins, glyph widths,
font bbox containment, effective font size, text-item merging and
baseline-anchored character boxes. Those calibrations keep small caps, math
glyphs, ligatures, Type 3 fonts and rotated text stable enough for layout
statistics. Glyph Unicode is PDFium's; vertical writing (WMode 1) is merged as
horizontal text because PDFium does not expose it.
"""

from .pipeline import parse_charlevel, parse_charlevel_meta

__all__ = ["parse_charlevel", "parse_charlevel_meta"]
