"""Tests for glosa.llm.json: tolerant JSON extraction from model replies."""

from __future__ import annotations

import time

import pytest

from glosa.llm import parse_json, parse_json_object
from glosa.llm.json import loads_bounded, nesting_exceeds


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ("[1, 2, 3]", [1, 2, 3]),
        ('  \n {"a": [1, {"b": null}]}\n ', {"a": [1, {"b": None}]}),
        (
            '{"nested": {"deep": {"deeper": [1, [2, [3]]]}}}',
            {"nested": {"deep": {"deeper": [1, [2, [3]]]}}},
        ),
        (
            '[{"title": "A", "page": 1}, {"title": "B", "page": 2}]',
            [{"title": "A", "page": 1}, {"title": "B", "page": 2}],
        ),
    ],
)
def test_plain_json(text, expected):
    assert parse_json(text) == expected


def test_code_fences():
    assert parse_json('```json\n{"summary": "x"}\n```') == {"summary": "x"}
    assert parse_json("```\n[1, 2]\n```") == [1, 2]
    assert parse_json('Here you go:\n```JSON\n{"a": true}\n```\nThanks!') == {"a": True}
    # unterminated fence (truncated reply)
    assert parse_json('```json\n{"a": 1}') == {"a": 1}
    # fence label on the same line, no newline
    assert parse_json('```json {"a": 2}```') == {"a": 2}


def test_prose_around_json():
    assert parse_json('Sure! The answer is {"summary": "hello"} as requested.') == {
        "summary": "hello"
    }
    assert parse_json("The list: [1, 2, 3]. Done.") == [1, 2, 3]
    # a bracketed note before the real object is skipped
    assert parse_json('[note] here it is: {"a": 1}') == {"a": 1}
    # braces inside strings do not confuse the slicer
    assert parse_json('x {"a": "}{][", "b": 2} y') == {"a": "}{][", "b": 2}
    # escaped quotes inside strings
    assert parse_json(r'pre {"a": "say \"hi\" }"} post') == {"a": 'say "hi" }'}


def test_first_balanced_value_wins():
    assert parse_json('{"a": 1} and then {"b": 2}') == {"a": 1}


def test_trailing_commas():
    assert parse_json('{"a": 1, "b": [1, 2, ],}') == {"a": 1, "b": [1, 2]}
    assert parse_json('[\n  {"x": 1},\n  {"x": 2},\n]') == [{"x": 1}, {"x": 2}]
    # a comma before a closer inside a string is kept
    assert parse_json('{"a": "x,}", "b": 1,}') == {"a": "x,}", "b": 1}


def test_python_literals_outside_strings_only():
    assert parse_json('{"a": None, "b": True, "c": False}') == {"a": None, "b": True, "c": False}
    got = parse_json('{"answer": "None of the above", "flag": None, "t": "True story", "v": True}')
    assert got == {"answer": "None of the above", "flag": None, "t": "True story", "v": True}
    # identifiers that merely contain the words are left alone
    assert parse_json('{"NoneType": "False positive", "x": False}') == {
        "NoneType": "False positive",
        "x": False,
    }


def test_string_contents_never_rewritten():
    text = '{"a": "None, True, False,]", "b": "trailing,}"}'
    assert parse_json(text) == {"a": "None, True, False,]", "b": "trailing,}"}
    # repairs elsewhere in the value must not touch the strings
    text = '{"a": "None,}", "b": None,}'
    assert parse_json(text) == {"a": "None,}", "b": None}


def test_raw_newlines_inside_strings():
    assert parse_json('{"summary": "line one\nline two"}') == {"summary": "line one\nline two"}


def test_scalars():
    assert parse_json("42") == 42
    assert parse_json('"yes"') == "yes"
    assert parse_json("True") is True
    # scalars are only accepted when the whole reply is one
    assert parse_json("the answer is 42") is None


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        "no json here",
        "{not json}",
        "{'a': 1",
        '{"a": 1',
        "[1, 2",
        "}{",
        12,
        b'{"a": 1}',
        ["x"],
    ],
)
def test_garbage_returns_none(text):
    assert parse_json(text) is None


def test_parse_json_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object("[1, 2]") is None
    # skips an array that comes first and finds the object
    assert parse_json_object('[1] then {"summary": "s"}') == {"summary": "s"}
    assert parse_json_object('```json\n{"title": "T", "summary": None}\n```') == {
        "title": "T",
        "summary": None,
    }
    assert parse_json_object("garbage") is None
    assert parse_json_object('"just a string"') is None


def test_deep_nesting_is_bounded():
    deep = "[" * 100_000 + "]" * 100_000
    assert parse_json(deep) is None  # no RecursionError, just failure
    ok = "[" * 50 + "1" + "]" * 50
    assert parse_json(ok) is not None


def _nested(depth: int, kind: str) -> str:
    opener, closer = ("[", "]") if kind == "array" else ('{"a": ', "}")
    return opener * depth + "1" + closer * depth


def _depth(value: object) -> int:
    deepest, stack = 0, [(value, 1)]
    while stack:
        v, d = stack.pop()
        if isinstance(v, (list, dict)):
            deepest = max(deepest, d)
            stack.extend((c, d + 1) for c in (v.values() if isinstance(v, dict) else v))
    return deepest


@pytest.mark.parametrize("kind", ["array", "object"])
def test_nesting_limit_is_explicit(kind: str) -> None:
    # From Python 3.14 a RecursionError depends on the stack size (with a large
    # stack 100,000 levels parse), so the 512-level limit is checked by glosa.
    assert not nesting_exceeds(_nested(512, kind))
    assert nesting_exceeds(_nested(513, kind))
    assert _depth(loads_bounded(_nested(512, kind))) == 512
    with pytest.raises(ValueError, match="nested deeper than 512"):
        loads_bounded(_nested(513, kind))
    with pytest.raises(ValueError, match="nested deeper than 512"):
        loads_bounded(_nested(513, kind).encode())  # bytes, as a response body arrives
    assert _depth(parse_json(_nested(512, kind))) == 512
    for depth in (513, 600, 5000):
        # parse_json may return a value found inside the reply, never one deeper than 512
        found = parse_json(_nested(depth, kind))
        assert found is None or _depth(found) <= 512
    assert parse_json(_nested(600, kind)) is None


def test_nesting_ignores_brackets_inside_strings() -> None:
    text = '{"a": "' + "[" * 2000 + '", "b": "\\"' + "{" * 2000 + '"}'
    assert not nesting_exceeds(text)
    assert parse_json(text) == {"a": "[" * 2000, "b": '"' + "{" * 2000}
    assert loads_bounded(text.encode("utf-16")) == parse_json(text)  # any encoding json.loads detects
    assert nesting_exceeds("]" * 600 + "[" * 600)  # stray closers cannot buy extra depth


def test_loads_bounded_matches_json_loads() -> None:
    assert loads_bounded('{"a": [1, {"b": null}]}') == {"a": [1, {"b": None}]}
    assert loads_bounded(bytearray(b"[1, 2]")) == [1, 2]
    with pytest.raises(ValueError):
        loads_bounded("{not json")
    with pytest.raises(ValueError):
        loads_bounded(b"\xff\xfe\xff")


def test_large_garbage_is_fast():
    text = ("lorem ipsum { [ " * 50_000) + '{"a": 1}'
    t0 = time.perf_counter()
    parse_json(text)  # result may be None (bounded candidates); must not hang
    assert time.perf_counter() - t0 < 5


def test_large_valid_reply():
    items = [{"title": f"Section {i}", "page": i, "note": None} for i in range(5000)]
    import json

    text = "Result:\n```json\n" + json.dumps(items).replace("null", "None") + ",\n```"
    assert parse_json(text) == items


# --------------------------------------------------------------------------- hostile replies


def test_repair_is_linear_on_unterminated_strings_with_escaped_quotes():
    # Each escaped quote used to start a new full-length scan: a 32 KB reply took
    # ~7 s and a 1 MB one would take hours. A True enables the repair pass.
    import time

    from glosa.llm.json import parse_json

    reply = '{"summary": True, "x": "' + '\\"' * 400_000
    start = time.perf_counter()
    parse_json(reply)  # no valid object: the result does not matter, the time does
    assert time.perf_counter() - start < 2.0


def test_repair_leaves_unterminated_string_contents_alone():
    from glosa.llm.json import _repair

    text = '{"a": True, "b": "keep True, None ,]'
    assert _repair(text) == '{"a": true, "b": "keep True, None ,]'
