"""Unit tests for glosa.flash.embedded_toc: matching detected headings to bookmarks.

Synthetic outlines, no PDFs. Several bookmarks often start on one page; a
detected heading must merge into the bookmark it repeats, not the last one on
the page (pageindex 0.8.13 compared it with the last one only, filing it there
as a duplicate; see tests/golden/README.md, "Deliberate deviations").
"""

from __future__ import annotations

import time
from typing import Any

import glosa.flash.embedded_toc as et
from glosa.flash.embedded_toc import FULL, SKELETON, apply_bookmarks, classify_bookmarks


def node(title: str, start: int, end: int, *children: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"title": title, "node_id": "", "start_index": start, "end_index": end}
    if children:
        out["nodes"] = list(children)
    return out


def bookmark(title: str, level: int, page: int) -> dict[str, Any]:
    return {"title": title, "level": level, "page": page}


def shape(nodes: list[dict[str, Any]]) -> list[Any]:
    """Titles only: ``[(title, [children...]), ...]``."""
    return [(n["title"], shape(n.get("nodes") or [])) for n in nodes]


def merge(structure: list[dict[str, Any]], entries: list[dict[str, Any]], n_pages: int, tier: int):
    assert classify_bookmarks(entries, n_pages) == tier
    merged, _ = apply_bookmarks(structure, entries, n_pages)
    return merged


# The bookmarks of a paper whose sections share pages (as in "Attention Is All You Need").
PAPER = [
    bookmark("Introduction", 1, 2),
    bookmark("Background", 1, 2),
    bookmark("Model Architecture", 1, 2),
    bookmark("Attention", 2, 3),
    bookmark("Scaled Dot-Product Attention", 3, 4),
    bookmark("Multi-Head Attention", 3, 4),
    bookmark("Training", 1, 7),
    bookmark("Optimizer", 2, 7),
]


def test_headings_merge_into_the_bookmark_they_repeat_on_a_shared_page():
    detected = [
        node("1 Introduction", 2, 2),
        node("2 Background", 2, 2),
        node(
            "3 Model Architecture", 2, 6,
            node(
                "3.1 Attention", 3, 5,
                node("3.1.1 Scaled Dot-Product Attention", 4, 4),
                node("3.1.2 Multi-Head Attention", 4, 5),
            ),
        ),
        node("4 Training", 7, 8, node("4.1 Optimizer", 7, 7)),
    ]
    merged = merge(detected, PAPER, 10, FULL)
    # pageindex filed "1 Introduction" and "2 Background" under "Model Architecture"
    # (the last bookmark on page 2) and "4 Training" under "Optimizer".
    assert shape(merged) == [
        ("Introduction", []),
        ("Background", []),
        (
            "Model Architecture",
            [("Attention", [("Scaled Dot-Product Attention", []), ("Multi-Head Attention", [])])],
        ),
        ("Training", [("Optimizer", [])]),
    ]
    assert [n["node_id"] for n in et._preorder(merged)] == [f"{i:04d}" for i in range(len(PAPER))]


def test_the_closest_of_several_matching_bookmarks_wins():
    entries = [
        bookmark("Methods", 1, 2),
        bookmark("Scaled Dot-Product Attention", 2, 3),
        bookmark("Attention", 2, 3),  # also a suffix of the heading, and last on the page
        bookmark("Results", 1, 6),
        bookmark("Ablations", 2, 6),
        bookmark("Conclusion", 1, 8),
    ]
    detected = [
        node(
            "Methods", 2, 5,
            node("3.2.1 Scaled Dot-Product Attention", 3, 3, node("Scaling factor", 3, 3)),
        ),
    ]
    merged = merge(detected, entries, 9, FULL)
    # the subsection shows which bookmark the heading merged into
    assert shape(merged) == [
        ("Methods", [("Scaled Dot-Product Attention", [("Scaling factor", [])]), ("Attention", [])]),
        ("Results", [("Ablations", [])]),
        ("Conclusion", []),
    ]


def test_a_bookmark_on_the_page_before_its_numbered_heading_is_matched():
    # Bookmarks often target the page before the printed heading (as in the
    # DeepSeek-V3 report). pageindex required the exact title there, so
    # "4.4. Evaluations" and "5.4. Discussion" were nested as duplicates.
    entries = [
        bookmark("Pre-Training", 1, 20),
        bookmark("Evaluations", 2, 23),
        bookmark("Evaluation Benchmarks", 3, 24),
        bookmark("Evaluation Results", 3, 24),
        bookmark("Post-Training", 1, 28),
        bookmark("Discussion", 2, 33),
    ]
    detected = [
        node(
            "4. Pre-Training", 20, 27,
            node(
                "4.4. Evaluations", 24, 26,
                node("4.4.1. Evaluation Benchmarks", 24, 24),
                node("4.4.2. Evaluation Results", 24, 26),
            ),
        ),
        node(
            "5. Post-Training", 28, 35,
            node("5.4. Discussion", 34, 35),
            node("Further discussion", 34, 35),  # not the same heading across pages: kept
        ),
    ]
    merged = merge(detected, entries, 40, FULL)
    assert shape(merged) == [
        ("Pre-Training", [("Evaluations", [("Evaluation Benchmarks", []), ("Evaluation Results", [])])]),
        ("Post-Training", [("Discussion", [("Further discussion", [])])]),
    ]


def test_section_numbers_are_recognized_only_in_front_of_the_title():
    assert et._numbered("54discussion", "discussion")  # "5.4. Discussion"
    assert et._numbered("btrainingdetails", "trainingdetails")  # "B. Training Details"
    assert et._numbered("a1setup", "setup")  # "A.1 Setup"
    assert not et._numbered("furtherdiscussion", "discussion")
    assert not et._numbered("discussion", "discussion")  # no number at all
    assert not et._numbered("discussionof54", "discussion")


def test_a_heading_without_a_bookmark_keeps_its_place():
    detected = [node("Methods", 2, 2), node("A heading with no bookmark", 3, 3)]
    entries = [
        bookmark("Methods", 1, 2),
        bookmark("Setup", 2, 3),
        bookmark("Data", 2, 3),
        bookmark("Results", 1, 6),
        bookmark("Tables", 2, 6),
        bookmark("Conclusion", 1, 8),
    ]
    merged = merge(detected, entries, 9, FULL)
    # as before: under the last bookmark that starts on or before its page
    assert shape(merged)[0] == (
        "Methods", [("Setup", []), ("Data", [("A heading with no bookmark", [])])],
    )


def test_subsections_follow_their_parents_bookmark_only_on_its_page():
    entries = [
        bookmark("Rights", 1, 4),
        bookmark("Foreword", 1, 4),
        bookmark("Introduction", 1, 4),
        bookmark("Scope", 1, 6),
    ]
    detected = [
        node(
            "Rights", 4, 5,
            node("Patents", 4, 4),
            node("Trademarks", 4, 4),
            node("A note continued overleaf", 5, 5),
        ),
        node("Foreword", 4, 4),
        node("Introduction", 4, 5),
        node("1 Scope", 6, 7),
    ]
    merged = merge(detected, entries, 8, SKELETON)
    # pageindex put the whole "Rights" subtree under "Introduction", the last
    # chapter starting on page 4. Its subsections on page 4 stay with "Rights";
    # the one on page 5 is placed as any other heading on that page.
    assert shape(merged) == [
        ("Rights", [("Patents", []), ("Trademarks", [])]),
        ("Foreword", []),
        ("Introduction", [("A note continued overleaf", [])]),
        ("Scope", []),
    ]


def test_full_tier_subsections_follow_their_parents_bookmark():
    entries = [
        bookmark("Rights", 1, 4),
        bookmark("Foreword", 1, 4),
        bookmark("Introduction", 1, 4),
        bookmark("Scope", 1, 6),
        bookmark("Terms", 2, 6),
        bookmark("Annex", 1, 8),
    ]
    detected = [node("Rights", 4, 4, node("Patents", 4, 4), node("Trademarks", 4, 4))]
    merged = merge(detected, entries, 9, FULL)
    assert shape(merged)[:3] == [
        ("Rights", [("Patents", []), ("Trademarks", [])]),
        ("Foreword", []),
        ("Introduction", []),
    ]


def test_a_page_with_thousands_of_bookmarks_stays_linear(monkeypatch):
    # Titles without digits or roman numerals, so the set is not an enumeration.
    letters = "abefghjknoprstuwyz"

    def word(i: int) -> str:
        out = ""
        while True:
            out = letters[i % len(letters)] + out
            i //= len(letters)
            if not i:
                return "Topic " + out

    entries = [bookmark(word(i), 2 if i % 10 else 1, 1) for i in range(20_000)]
    detected = [node("Heading " + word(i).lower(), 1, 1) for i in range(2_000)]
    calls = 0
    same_heading = et._same_heading

    def counting(a: dict[str, Any], b: dict[str, Any]) -> bool:
        nonlocal calls
        calls += 1
        return same_heading(a, b)

    monkeypatch.setattr(et, "_same_heading", counting)
    t0 = time.perf_counter()
    merged = merge(detected, entries, 2, FULL)
    elapsed = time.perf_counter() - t0
    assert len(et._preorder(merged)) == len(entries) + len(detected)
    # each heading is compared with at most the nearest _SAME_PAGE_SCAN bookmarks
    assert calls <= len(detected) * (et._SAME_PAGE_SCAN + 2)
    assert elapsed < 30, elapsed
