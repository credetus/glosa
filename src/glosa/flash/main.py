# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""End-to-end orchestrator for the layout-based outline extraction.

Pipeline order:

1. parse character-level spans and page viewport metadata;
2. cluster spans into lines;
3. compute page statistics;
4. detect columns and recluster lines with column awareness;
5. remove line-number artifacts and recompute statistics;
6. compute document-level statistics;
7. cluster lines into blocks and assign reading order;
8. classify headers, footers, watermarks, TOC-like pages, captions and body paragraphs;
9. detect the document title;
10. collect heading candidates and assemble the final outline.

The ordering is load-bearing: title selection, labeled-section detection,
heading candidate collection and outline assembly each consume annotations
from the previous stages. ``outline_to_dict_tree`` serializes the final
outline into nested ``{title, start_index, end_index, nodes}`` dicts.

Failures are contained: a page that fails to parse or lay out has no blocks
(see ``pages.build_pages``) and only its plain text; a failure anywhere in classification, title, heading
or outline detection gives an empty structure (the caller then builds page
nodes); a page text that fails is the page's plain text, or the other way
round, and "" when both fail; a failing bookmark merge keeps the
detected outline. Each is logged as a warning without document content.

The one failure that is never contained is the document-wide ``ParseBudget``
(characters read, wall-clock deadline), checked within every page's char
loop, before every page of each per-page pass and between the stages:
``ParseBudgetExceeded`` abandons the whole extraction.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from ..errors import is_foreign
from ._guard import page_failed, stage_failed
from ._limits import ParseBudgetExceeded, cap_title
from .classification import (
    EditBudget,
    HeaderFooterContext,
    _normalize_text_key,
    bounded_edit_distance,
    detect_header_footer,
    is_body_paragraph,
    mark_build_steps,
    mark_toc_and_boilerplate,
    mark_watermarks,
)
from .heading_detection import find_section_openers
from .labels import CaptionContext, build_caption_regions, detect_captions
from .model import block_text, deaccented_text
from .model import dominant_style_of as span_style_hash
from .outline_assembly import (
    assemble_outline,
    compute_max_heading_gap,
    has_table_or_prominent,
    is_chapter_outline_valid,
    is_outline_valid,
    mark_outline_block_types,
    outline_to_dict_tree,
)
from .pages import build_pages
from .phases import PageView
from .title import detect_title
from .tokens.tokenizer import shared_token_strings

# --------------------------------------------------------------------------- #
# Document container #
# --------------------------------------------------------------------------- #


class DocumentState:
    """Document-level extraction state: pages, document statistics, and recurring-text frequency map. """

    __slots__ = ("primary_slot", "secondary_slot", "tertiary_slot")

    def __init__(self, pages: list[PageView]):
        self.primary_slot = pages
        self.secondary_slot = None      # set after document statistics are computed
        self.tertiary_slot: dict = {}


# --------------------------------------------------------------------------- #
# End-to-end entry point #
# --------------------------------------------------------------------------- #


def extract_toc(
    pdf: Any,
    use_embedded_toc: bool = True,
    max_bookmarks: Optional[int] = None,
    release_document: Optional[Callable[[], None]] = None,
    *,
    max_page_chars: Optional[int] = None,
    max_title_chars: Optional[int] = None,
    budget: Any = None,
    plain_texts: Any = None,
) -> dict:
    """Run the full pipeline on an open ``pypdfium2.PdfDocument``.

    Returns ``{"doc_title", "structure", "has_abstract_or_references_section",
    "page_texts", "toc_source"}``: plain dicts, lists, strings and bools only,
    with no reference into the layout graph. ``structure`` is a list of
    ``{"title", "node_id", "start_index", "end_index", "nodes"?}`` dicts
    (1-based pages). ``has_abstract_or_references_section`` is True when any
    TOP-LEVEL outline entry is an abstract-keyword heading or carries the
    prominent-heading flag (a references-keyword heading, plain or numbered);
    the valid-outline branch reports False. ``use_embedded_toc`` consumes the
    PDF's embedded bookmarks when trustworthy: deep bookmarks become the frame
    with the detected sections they lack grafted back in, coarse ones become
    the chapter frame with detected nodes re-hung under them, garbage ones are
    ignored. ``toc_source`` is ``"detected"``, ``"bookmarks"`` or ``"hybrid"``.

    The document is only read: bookmarks first, then every page once. After
    the last page, nothing touches ``pdf`` again, and ``release_document``
    (when given) is called so a caller that owns the document can close it
    before the layout stages, which frees PDFium's per-document caches early.
    Otherwise the document is left open.

    Caps (None: none): ``max_bookmarks`` outline items are read,
    ``max_page_chars`` glyphs per page, and every title (detected or bookmark)
    longer than ``max_title_chars`` is cut to that length, ending in "…".
    ``budget`` (a ``_limits.ParseBudget``, optional) bounds the characters
    read over the whole document and the wall-clock time of the whole call;
    when it runs out, ``ParseBudgetExceeded`` propagates.
    """
    check = budget.check if budget is not None else _no_check
    bookmarks: Optional[list[dict]] = None
    if use_embedded_toc:
        from .embedded_toc import read_bookmarks

        bookmarks = read_bookmarks(pdf, max_bookmarks, max_title_chars)
    with shared_token_strings():
        pages, doc_stats = build_pages(pdf, release_document, max_page_chars, budget, plain_texts)
        n_pages = len(pages)
        # The layout graph (pages, blocks, lines, spans, tokens) lives only
        # inside _detect; it is released when _detect returns, before the
        # bookmark merge.
        doc_title, structure, has_abstract_or_references, page_texts = _detect(
            pages, doc_stats, max_title_chars, check
        )
        del pages, doc_stats
    if plain_texts is not None:
        # Where one of the two readings failed, or the layout has no block, the other stands in.
        for index, text in enumerate(page_texts):
            if not text.strip():
                page_texts[index] = plain_texts[index]
            elif plain_texts.notes.get(index + 1) == "failed" and any(map(str.isalnum, text)):
                plain_texts[index] = text.replace("\x00", "")
                del plain_texts.notes[index + 1]
    check()

    result = {
        "doc_title": doc_title,
        "structure": structure,
        "has_abstract_or_references_section": has_abstract_or_references,
        "page_texts": page_texts,
        "toc_source": "detected",
    }
    if bookmarks:
        from .embedded_toc import apply_bookmarks, copy_tree

        # The merge rebuilds the tree in place; the copy is what a failed
        # merge falls back to (a few hundred small dicts at most).
        detected = copy_tree(structure)
        try:
            result["structure"], result["toc_source"] = apply_bookmarks(
                structure, bookmarks, n_pages, page_texts=page_texts
            )
        except Exception as exc:
            if is_foreign(exc):
                raise
            stage_failed("bookmark merge", exc, "the detected outline is kept")
            result["structure"], result["toc_source"] = detected, "detected"
        check()
    return result


def _no_check() -> None:
    """The budget check of an extraction without a budget."""


def _detect(
    pages: list[PageView], doc_stats: Any, max_title_chars: Optional[int] = None,
    check: Callable[[], None] = _no_check,
) -> tuple[Optional[str], list[dict], bool, list[str]]:
    """Classification, title, headings and outline over the laid-out pages, then the page texts.

    Returns ``(doc_title, structure, has_abstract_or_references_section,
    page_texts)``. ``pages`` is consumed: the caller drops its reference, so
    the whole graph is freed when this returns. A failure in the outline
    stages gives ``(None, [], False)`` for the first three; a page whose text
    fails gives "". ``check`` (the parse budget's) runs between the stages and
    before every page; its ``ParseBudgetExceeded`` propagates.
    """
    try:
        doc_title, structure, has_abstract_or_references = _outline(pages, doc_stats, max_title_chars, check)
    except ParseBudgetExceeded:
        raise
    except Exception as exc:
        if is_foreign(exc):
            raise
        stage_failed("outline detection", exc, "no outline is returned")
        doc_title, structure, has_abstract_or_references = None, [], False

    # ----- 12) Output ---------------------------------------------------
    # Page by page: the page text is built from its blocks, then the page's
    # token caches (by far the largest per-block data) are dropped.
    page_texts = []
    for page in pages:
        check()
        blocks = page.secondary_slot or []
        try:
            text = "\n".join([block_text(block) for block in blocks])
        except Exception as exc:
            if is_foreign(exc):
                raise
            page_failed(page.page_index, "text output", exc)
            text = ""
        for block in blocks:
            block.tokens_cache = None
        page_texts.append(text)
    return doc_title, structure, has_abstract_or_references, page_texts


def _outline(
    pages: list[PageView], doc_stats: Any, max_title_chars: Optional[int],
    check: Callable[[], None] = _no_check,
) -> tuple[Optional[str], list[dict], bool]:
    """Stages 5-11: ``(doc_title, structure, has_abstract_or_references_section)``.

    ``check`` (the parse budget's) runs before every stage.
    """
    doc = DocumentState(pages)
    doc.secondary_slot = doc_stats

    # ----- 5) Classification: header / footer / watermark / TOC pages ---
    check()
    detect_header_footer(HeaderFooterContext(doc, 1))                              # HEADER
    check()
    detect_header_footer(HeaderFooterContext(doc, 2))                              # FOOTER
    check()
    mark_watermarks(doc)
    check()
    mark_toc_and_boilerplate(doc)
    check()
    mark_build_steps(doc)
    check()

    # ----- 6) Body-paragraph flagging (post-classification) -------------
    # Populates body-paragraph flags, page substantive-body flags,
    # and per-page body-style hashes.
    for page in pages:
        for block in (page.output_slot or []):
            if block.type == 0:
                block.is_body_paragraph = is_body_paragraph(doc.secondary_slot, page, block)
                if block.is_body_paragraph:
                    # Text repeated from the page before is no new body text
                    page.state_slot = page.state_slot or block.repeat_of is None
                    # The empty style hash is significant for later page-level
                    # membership checks, so it must be retained.
                    page.style_slot.add(span_style_hash(block))

    # ----- 7) Title selection ------------------------------------------
    # Title selection and title-echo marking must run before labeled-section
    # detection and heading collection so title blocks are excluded from both.
    check()
    doc_title: Optional[str] = None
    title_winner = detect_title(doc)
    check()
    if title_winner is not None:
        # Emit the full joined title string, preserving inter-block spaces.
        doc_title = cap_title(title_winner.to_string(), max_title_chars)
        title_winner.page.auxiliary_slot = True
        for block in title_winner.output_slot:
            block.type = 3
        title_norm = _normalize_text_key(title_winner.to_string()).lower()
        # One fuzzy-compare budget for the whole scan (see EditBudget).
        echo_budget = EditBudget()
        # The body-paragraph break exits only the inner block loop; later
        # pages are still scanned for title-echo headers.
        for candidate_page in doc.primary_slot:
            for candidate_block in (candidate_page.output_slot or []):
                if candidate_block.type != 0:
                    continue
                normalized = deaccented_text(candidate_block).lower()
                if (len(normalized) > 20 and len(title_norm) > 20 and (
                        normalized.startswith(title_norm)
                        or title_norm.startswith(normalized)
                        or title_norm.endswith(normalized))):
                    candidate_page.auxiliary_slot = True
                    candidate_block.type = 3
                    continue
                threshold = 0.2 * min(len(normalized), len(title_norm))
                if bounded_edit_distance(normalized, title_norm, threshold, echo_budget) < threshold:
                    candidate_page.auxiliary_slot = True
                    candidate_block.type = 3
                elif candidate_block.is_body_paragraph:
                    break

    # ----- 8) Keyword-labeled section detection -------------------------
    # Labeled section regions are built here but extended after heading collection.
    check()
    caption_context = CaptionContext(doc)
    detect_captions(caption_context)
    check()

    # ----- 9) General heading collection --------------------------------
    # Heading collection runs before labeled regions claim their body blocks.
    # The start page skips the title page when a title was found.
    title_page_idx = title_winner.page.page_index if title_winner is not None else 0
    section_openers = find_section_openers(doc, title_page_idx)
    check()

    # ----- 10) Extend labeled sections and claim body blocks ------------
    # Each labeled heading keeps its label type; body blocks are marked with
    # the used-as-heading flag so heading collection skips claimed caption/section bodies.
    # The head block type is preserved; claimed body blocks are not retyped.
    caption_regions = build_caption_regions(caption_context)
    for caption_region in caption_regions:
        head_block = caption_region.primary_slot
        head_block.state_slot = head_block.marker_slot
        for body_block in caption_region.output_slot:
            body_block.measure_slot = True

    # NOTE: References-section detection -- intentionally absent ---------
    # Bulk-marking everything after a references heading would hide later
    # appendix headings in some documents, so references detection is off.

    # NOTE: Ghost-text histogram -- intentionally absent -----------------
    # Recurring text is counted during header/footer/watermark marking. A
    # second doc-wide pass would double-count headers and pollute title scoring.

    # ----- 11) Outline assembly and validation gate ---------------------
    check()
    outline_nodes = assemble_outline(doc, section_openers)
    check()
    # Validate the assembled outline. Structured outlines must cover enough
    # chapters; unstructured outlines are filtered by density gap.
    # The abstract/references signal rides along with this gate: it is False on
    # the valid-outline branch, and on the other branch it is read off the
    # possibly-emptied list once the density filter has run.
    if is_outline_valid(doc, outline_nodes):
        if not is_chapter_outline_valid(doc, outline_nodes):
            outline_nodes = []
        has_abstract_or_references = False
    else:
        mark_outline_block_types(outline_nodes)
        page_count = len(doc.primary_slot)
        if (
            page_count >= 3
            and compute_max_heading_gap(outline_nodes, 1)["max_gap"] > 0.85 * page_count
        ):
            outline_nodes = []
        has_abstract_or_references = has_table_or_prominent(outline_nodes)
    if outline_nodes:
        structure = outline_to_dict_tree(outline_nodes, total_pages=len(pages), max_title_chars=max_title_chars)
    else:
        structure = []
    del outline_nodes, section_openers, caption_regions, caption_context, title_winner
    return doc_title, structure, has_abstract_or_references


__all__ = ["DocumentState", "extract_toc"]
