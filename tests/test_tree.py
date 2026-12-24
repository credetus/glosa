"""Tests for glosa.tree: walks, node ids, page ranges, output shaping, outlines, printing.

Expected strings marked "reference" were produced by pageindex 0.8.13 on the same
input; the random-corpus cross-check lives in test_tree_cases.py.
"""

from __future__ import annotations

import io
import json

import pytest

from glosa import tree as T
from glosa.errors import GlosaError, InvalidInputError


def hand() -> list[dict]:
    return [
        {
            "title": "Preface",
            "start_index": 1,
            "end_index": 1,
            "summary": "A short preface about the report and its scope, written by the editors of this volume.",
        },
        {
            "title": "Methods  and\nData",
            "start_index": 2,
            "end_index": 9,
            "nodes": [
                {"title": "Methods  and\nData (intro)", "start_index": 2, "end_index": 3},
                {"title": "Sampling", "start_index": 3, "end_index": 5, "summary": "short"},
                {
                    "title": "Models",
                    "start_index": 5,
                    "end_index": 9,
                    "nodes": [
                        {"title": "Linear", "start_index": 5, "end_index": 7},
                        {"title": "Trees", "start_index": 7, "end_index": 9, "key_items": ["CART"]},
                    ],
                },
            ],
        },
        {"title": "Appendix", "start_index": 9, "end_index": 12},
    ]


def chain(depth: int) -> list[dict]:
    root: dict = {"title": "n0", "start_index": 1, "end_index": 1}
    node = root
    for i in range(1, depth):
        child = {"title": f"n{i}", "start_index": 1, "end_index": 1}
        node["nodes"] = [child]
        node = child
    return [root]


# --------------------------------------------------------------------------- walks and ids


def test_node_ids_are_preorder():
    t = hand()
    assert T.write_node_id(t) == 8
    assert [n["node_id"] for n in T.iter_nodes(t)] == [f"{i:04d}" for i in range(8)]
    assert [n["title"] for n in T.iter_nodes(t)] == [
        "Preface",
        "Methods  and\nData",
        "Methods  and\nData (intro)",
        "Sampling",
        "Models",
        "Linear",
        "Trees",
        "Appendix",
    ]
    assert T.write_node_id(t, start=10) == 18
    assert t[2]["node_id"] == "0017"


def test_iterators_depth_parent_count():
    t = hand()
    assert [d for _, d in T.iter_with_depth(t)] == [0, 0, 1, 1, 1, 2, 2, 0]
    parents = [(n["title"], p["title"] if p else None) for n, p in T.iter_with_parent(t)]
    assert parents[5] == ("Linear", "Models") and parents[0] == ("Preface", None)
    assert T.node_count(t) == 8 and T.max_depth(t) == 3
    assert T.node_count([]) == 0 and T.max_depth([]) == 0
    # a single node dict is accepted as a tree
    assert T.node_count(t[1]) == 6


def test_depth_cap_and_malformed_nodes():
    assert T.node_count(chain(T.MAX_DEPTH)) == T.MAX_DEPTH
    with pytest.raises(InvalidInputError):
        T.node_count(chain(T.MAX_DEPTH + 1))
    with pytest.raises(InvalidInputError):
        list(T.iter_nodes([{"title": "a", "nodes": "oops"}]))
    with pytest.raises(InvalidInputError):
        list(T.iter_nodes([1, 2]))
    with pytest.raises(InvalidInputError):
        T.structure_for_output(chain(T.MAX_DEPTH + 1), summary=True)


def test_chain_at_depth_cap():
    # a chain at the depth cap walks, ids and looks up end to end
    deep = chain(T.MAX_DEPTH)
    assert T.max_depth(deep) == T.MAX_DEPTH
    assert len(T.get_node_path(deep, "x")) == 0
    T.write_node_id(deep)
    assert len(T.get_node_path(deep, f"{T.MAX_DEPTH - 1:04d}")) == T.MAX_DEPTH


# --------------------------------------------------------------------------- intro and pages


def test_intro_title_and_is_intro():
    assert T.intro_title("Methods") == "Methods (intro)"
    assert T.intro_title("Methods (intro)") == "Methods (intro)"
    assert T.intro_title("  ") == "Intro" and T.intro_title(None) == "Intro"
    parent = {"title": "Methods", "start_index": 2}
    assert T.is_intro(parent, {"title": "Methods (intro)", "start_index": 2})
    assert not T.is_intro(parent, {"title": "Methods (intro)", "start_index": 3})
    assert not T.is_intro(parent, {"title": "Sampling", "start_index": 2})


def test_own_pages():
    t = hand()
    # leaf: its whole range
    assert T.own_pages(t[0]) == (1, 1)
    # a parent whose first child is its intro node owns nothing
    assert T.own_pages(t[1]) is None
    # a parent owns its pages up to and including its first child's start page
    assert T.own_pages(t[1]["nodes"][2]) == (5, 5)
    assert T.own_pages({"start_index": 3, "end_index": 9, "nodes": [{"start_index": 6}]}) == (3, 6)
    # legacy end (stops before the first child): its own end wins
    assert T.own_pages({"start_index": 3, "end_index": 4, "nodes": [{"start_index": 6}]}) == (3, 4)
    assert T.own_pages({"start_index": "3", "end_index": 4}) is None
    assert T.own_pages({"start_index": True, "end_index": 4}) is None
    assert T.own_pages({"start_index": 5, "end_index": 4}) is None


def test_own_text_and_join_pages():
    pages = ["p1 ", "p2 ", "p3 ", "p4 "]
    assert T.join_pages(pages, 2, 3) == "p2 \np3 "
    assert T.join_pages(pages, 0, 9) == "p1 \np2 \np3 \np4 "
    assert T.join_pages(["a\n", "", "b", "c"], 1, 4) == "a\nb\nc"
    assert T.join_pages(pages, 5, 9) == ""
    assert T.own_text({"start_index": 2, "end_index": 4, "nodes": [{"start_index": 3}]}, pages) == (
        "p2 \np3 "
    )
    assert (
        T.own_text(
            {
                "title": "x",
                "start_index": 1,
                "end_index": 2,
                "nodes": [{"title": "x (intro)", "start_index": 1}],
            },
            pages,
        )
        == ""
    )


def test_check_page_bounds():
    T.check_page_bounds(hand(), 12)
    with pytest.raises(GlosaError) as err:
        T.check_page_bounds(hand(), 11)
    assert err.value.code == "BAD_STRUCTURE"
    with pytest.raises(GlosaError):
        T.check_page_bounds([{"start_index": 0, "end_index": 1}], 5)
    with pytest.raises(GlosaError):
        T.check_page_bounds([{"start_index": 1, "end_index": None}], 5)
    with pytest.raises(InvalidInputError):
        T.check_page_bounds(hand(), -1)
    T.check_page_bounds([], 0)


def test_cover_subtree_ranges_and_strip_internal_keys():
    t = [
        {
            "start_index": 3,
            "end_index": 3,
            "_same_page": True,
            "nodes": [
                {"start_index": 3, "end_index": 8, "nodes": [{"start_index": 2, "end_index": 12}]}
            ],
        }
    ]
    T.cover_subtree_ranges(t)
    assert (t[0]["start_index"], t[0]["end_index"]) == (2, 12)
    assert (t[0]["nodes"][0]["start_index"], t[0]["nodes"][0]["end_index"]) == (2, 12)
    T.strip_internal_keys(t)
    assert "_same_page" not in t[0]


# --------------------------------------------------------------------------- output


def test_structure_for_output_key_order_and_options():
    t = hand()
    T.write_node_id(t)
    t[0]["_same_page"] = True
    t[0]["text"] = "stale"
    t[2]["key_items"] = []
    before = json.dumps(t, sort_keys=True)
    out = T.structure_for_output(t, summary=True)
    assert json.dumps(t, sort_keys=True) == before  # input untouched
    assert list(out[0]) == ["title", "node_id", "start_index", "end_index", "summary"]
    assert list(out[1]) == ["title", "node_id", "start_index", "end_index", "nodes"]
    trees = out[1]["nodes"][2]["nodes"][1]
    assert list(trees) == ["title", "node_id", "start_index", "end_index", "key_items"]
    assert list(out[2]) == [
        "title",
        "node_id",
        "start_index",
        "end_index",
    ]  # empty key_items dropped
    assert out[1]["nodes"][1]["summary"] == "short"

    no_summary = T.structure_for_output(t, summary=False)
    assert all("summary" not in n for n in T.iter_nodes(no_summary))

    seen: list[str] = []

    def text_for(node):
        seen.append(node["node_id"])
        return f"text of {node['node_id']}"

    with_text = T.structure_for_output(t, summary=False, text_for=text_for)
    assert seen == [f"{i:04d}" for i in range(8)]
    assert list(with_text[1]) == ["title", "node_id", "start_index", "end_index", "text", "nodes"]
    assert with_text[1]["nodes"][2]["nodes"][1]["text"] == "text of 0006"
    full = T.structure_for_output(t, summary=True, text_for=text_for)
    assert list(full[0]) == ["title", "node_id", "start_index", "end_index", "summary", "text"]


def test_remove_fields_matches_reference():
    # reference: utils.remove_fields(hand(), ["summary"], max_len=6)
    assert T.remove_fields(hand(), ["summary"], max_len=6) == [
        {"title": "Prefac...", "start_index": 1, "end_index": 1},
        {
            "title": "Method...",
            "start_index": 2,
            "end_index": 9,
            "nodes": [
                {"title": "Method...", "start_index": 2, "end_index": 3},
                {"title": "Sampli...", "start_index": 3, "end_index": 5},
                {
                    "title": "Models",
                    "start_index": 5,
                    "end_index": 9,
                    "nodes": [
                        {"title": "Linear", "start_index": 5, "end_index": 7},
                        {"title": "Trees", "start_index": 7, "end_index": 9, "key_items": ["CART"]},
                    ],
                },
            ],
        },
        {"title": "Append...", "start_index": 9, "end_index": 12},
    ]
    # a str is one field name, not a set of characters
    assert T.remove_fields({"text": 1, "t": 2}, "text") == {"t": 2}
    assert T.remove_fields([{"a": [{"text": "x", "b": "y"}]}]) == [{"a": [{"b": "y"}]}]
    assert T.remove_fields("abcdef", max_len=2) == "ab..."


def test_node_lookup():
    t = hand()
    T.write_node_id(t)
    assert T.get_node(t, "0005")["title"] == "Linear"
    assert T.get_node(t, "9999") is None
    assert [n["node_id"] for n in T.get_node_path(t, "0006")] == ["0001", "0004", "0006"]
    assert T.get_node_parent(t, "0006")["title"] == "Models"
    assert T.get_node_parent(t, "0000") is None
    assert sorted(T.get_node_map(t)) == [f"{i:04d}" for i in range(8)]
    with pytest.raises(TypeError):
        T.get_node(t, 5)
    with pytest.raises(TypeError):
        T.get_node("not a tree", "0001")


# --------------------------------------------------------------------------- outlines and printing

REF_OUTLINE = (
    "Preface p.1\nMethods and Data p.2\n    Methods and Data (intro) p.2\n    Sampling p.3\n"
    "    Models p.5\n        Linear p.5\n        Trees p.7\nAppendix p.9"
)
REF_FLAT = (
    "p.1 Preface\np.2 Methods and Data|Methods and Data (intro)\np.3 Sampling\n"
    "p.5 Models|Linear\np.7 Trees\np.9 Appendix"
)
REF_PRINT = (
    "[0000] Preface  \u2014  A short preface about the report and its scope, written by t...\n"
    "[0001] Methods  and\nData\n  [0002] Methods  and\nData (intro)\n  [0003] Sampling  \u2014  short...\n"
    "  [0004] Models\n    [0005] Linear\n    [0006] Trees\n[0007] Appendix\n"
)
REF_PRINT_EXCL = (
    "[{'title': 'Preface', 'start_index': 1, 'end_index': 1, 'node_id': '0000'},\n"
    " {'title': 'Methods  and\\nData',\n  'start_index': 2,\n  'end_index': 9,\n"
    "  'nodes': [{'title': 'Methods  and\\nData (intro)',\n             'start_index': 2,\n"
    "             'end_index': 3,\n             'node_id': '0002'},\n"
    "            {'title': 'Sampling', 'start_index': 3, 'end_index': 5, 'node_id': '0003'},\n"
    "            {'title': 'Models',\n             'start_index': 5,\n             'end_index': 9,\n"
    "             'nodes': [{'title': 'Linear', 'start_index': 5, 'end_index': 7, 'node_id': '0005'},\n"
    "                       {'title': 'Trees',\n                        'start_index': 7,\n"
    "                        'end_index': 9,\n                        'key_items': ['CART'],\n"
    "                        'node_id': '0006'}],\n             'node_id': '0004'}],\n"
    "  'node_id': '0001'},\n {'title': 'Appendix', 'start_index': 9, 'end_index': 12, 'node_id': '0007'}]\n"
)


def test_outline_headings_and_text_match_reference():
    t = hand()
    heads = T.outline_headings(t)
    assert heads[2] == {"title": "Methods  and\nData (intro)", "level": 2, "page": 2}
    assert [h["level"] for h in heads] == [1, 1, 2, 2, 2, 3, 3, 1]
    assert T.outline_text(heads) == REF_OUTLINE
    assert T.outline_text(heads, flat=True) == REF_FLAT
    assert T.flat_outline_text(heads) == REF_FLAT
    assert T.outline_text([]) == "" and T.flat_outline_text([]) == ""


def test_print_tree_matches_reference():
    t = hand()
    T.write_node_id(t)
    buf = io.StringIO()
    T.print_tree(t, file=buf)
    assert buf.getvalue() == REF_PRINT
    buf = io.StringIO()
    T.print_tree(t, exclude_fields=["summary"], file=buf)
    assert buf.getvalue() == REF_PRINT_EXCL
    buf = io.StringIO()
    T.print_tree([{"title": "x"}], indent=2, file=buf)
    assert buf.getvalue() == "    [?] x\n"


def test_print_tree_defaults_to_stdout(capsys):
    T.print_tree([{"title": "only", "node_id": "0000"}])
    assert capsys.readouterr().out == "[0000] only\n"


def test_print_wrapped():
    buf = io.StringIO()
    T.print_wrapped("word " * 30 + "\nshort", width=40, file=buf)
    lines = buf.getvalue().splitlines()
    assert max(len(line) for line in lines) <= 40 and lines[-1] == "short"


def test_remove_fields_bounds_nesting():
    data: list = []
    cursor = data
    for _ in range(300):  # deeper than remove_fields' cap, and no recursion involved
        nxt: list = []
        cursor.append(nxt)
        cursor = nxt
    with pytest.raises(InvalidInputError):
        T.remove_fields(data)
