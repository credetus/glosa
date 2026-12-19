"""Unit tests for glosa.llm.sse: SSE parsing and response assembly (no network)."""

from __future__ import annotations

import json
import logging
import time
import tracemalloc

import pytest

from glosa.errors import LLMError
from glosa.llm.sse import (
    _MAX_EXTRA_KEYS,
    _NODE_COST,
    DONE,
    MAX_TOOL_CALLS,
    ResponseError,
    SSEParser,
    StreamAssembler,
    _extra_cost,
    iter_sse_events,
    iter_sse_json,
    parse_completion,
    result_events,
)


def events_of(*chunks: bytes, cap: int = 1 << 20):
    return list(iter_sse_events(chunks, max_line_bytes=cap))


# --------------------------------------------------------------------------- SSEParser


def test_basic_events():
    assert events_of(b"data: a\n\ndata: b\n\n") == [("message", "a"), ("message", "b")]


@pytest.mark.parametrize("eol", [b"\n", b"\r\n", b"\r"])
def test_line_endings(eol):
    raw = b"data: one" + eol + eol + b"data: two" + eol + eol
    assert events_of(raw) == [("message", "one"), ("message", "two")]


def test_crlf_split_across_chunks():
    # the CR ends one chunk and the LF starts the next: still one line ending
    assert events_of(b"data: x\r", b"\n\r", b"\ndata: y\r\n\r\n") == [
        ("message", "x"),
        ("message", "y"),
    ]


def test_byte_by_byte_feeding():
    raw = b': comment\r\nevent: delta\r\ndata: {"a":\r\ndata: 1}\r\n\r\ndata: [DONE]\r\n\r\n'
    chunks = [raw[i : i + 1] for i in range(len(raw))]
    assert events_of(*chunks) == [("delta", '{"a":\n1}'), ("message", "[DONE]")]


def test_comments_and_unknown_fields_ignored():
    raw = b": keep-alive\n\nid: 7\nretry: 100\nfoo: bar\ndata: x\n\n: OPENROUTER PROCESSING\n\n"
    assert events_of(raw) == [("message", "x")]


def test_multiline_data_and_space_handling():
    raw = b"data:no-space\ndata:  two-spaces\ndata\n\n"
    assert events_of(raw) == [("message", "no-space\n two-spaces\n")]


def test_event_name_resets_after_dispatch():
    raw = b"event: error\ndata: e\n\ndata: m\n\n"
    assert events_of(raw) == [("error", "e"), ("message", "m")]


def test_blank_lines_without_data_dispatch_nothing():
    assert events_of(b"\n\n\nevent: x\n\n") == []


def test_unterminated_final_event_is_flushed():
    assert events_of(b"data: last") == [("message", "last")]
    assert events_of(b"data: a\n") == [("message", "a")]


def test_utf8_split_across_chunks_and_bom():
    text = "data: héllo ✓\n\n".encode()
    chunks = [b"\xef\xbb\xbf" + text[:8], text[8:]]
    assert events_of(*chunks) == [("message", "héllo ✓")]


def test_line_cap_complete_and_partial():
    with pytest.raises(ResponseError) as ei:
        events_of(b"data: " + b"x" * 200 + b"\n\n", cap=100)
    assert isinstance(ei.value, LLMError) and not ei.value.retryable
    # a partial line that keeps growing without a newline is cut off early
    parser = SSEParser(max_line_bytes=100)
    parser.feed(b"data: " + b"y" * 50)
    with pytest.raises(ResponseError):
        parser.feed(b"y" * 100)


def test_event_cap_on_multiline_data():
    parser = SSEParser(max_line_bytes=100, max_event_bytes=150)
    with pytest.raises(ResponseError, match="event too large"):
        parser.feed(
            b"data: "
            + b"a" * 60
            + b"\n"
            + b"data: "
            + b"b" * 60
            + b"\n"
            + b"data: "
            + b"c" * 60
            + b"\n"
        )


def test_total_cap():
    parser = SSEParser(max_line_bytes=100, max_total_bytes=50)
    parser.feed(b": " + b"k" * 20 + b"\n")
    with pytest.raises(ResponseError, match="stream too large"):
        parser.feed(b": " + b"k" * 40 + b"\n")


def test_long_line_in_small_chunks_is_linear():
    # 2 MB line fed in 1 KB chunks must not rescan the buffer quadratically
    import time

    parser = SSEParser(max_line_bytes=4 << 20)
    piece = b"z" * 1024
    t0 = time.perf_counter()
    parser.feed(b"data: ")
    for _ in range(2048):
        parser.feed(piece)
    out = parser.feed(b"\n\n")
    assert time.perf_counter() - t0 < 5
    assert len(out) == 1 and len(out[0][1]) == 2048 * 1024


# --------------------------------------------------------------------------- iter_sse_json


def test_iter_sse_json_done_and_bad_chunks(caplog):
    raw = b'data: {"a": 1}\n\ndata: {not json\n\ndata: \n\ndata: [DONE]\n\ndata: {"after": 1}\n\n'
    with caplog.at_level(logging.DEBUG, logger="glosa.llm"):
        items = list(iter_sse_json([raw], max_line_bytes=1000))
    assert items == [{"a": 1}, DONE]
    assert "malformed" in caplog.text
    assert "{not json" not in caplog.text  # the data itself is never logged


def test_iter_sse_json_skips_too_deep_chunks(caplog):
    deep = b"[" * 600 + b"1" + b"]" * 600
    raw = b'data: {"a": 1}\n\ndata: ' + deep + b"\n\ndata: [DONE]\n\n"
    with caplog.at_level(logging.DEBUG, logger="glosa.llm"):
        assert list(iter_sse_json([raw], max_line_bytes=10_000)) == [{"a": 1}, DONE]
    # joined events decoded line by line take the same path
    raw = b'data: {"a": 1}\ndata: ' + deep + b'\ndata: {"b": 2}\n\n'
    assert list(iter_sse_json([raw], max_line_bytes=10_000)) == [{"a": 1}, {"b": 2}]
    assert "malformed" in caplog.text


def test_iter_sse_json_done_with_spaces():
    assert list(iter_sse_json([b"data:  [DONE] \n\n"], max_line_bytes=100)) == [DONE]


def test_iter_sse_json_joined_events_decoded_per_line(caplog):
    # several data lines with no blank line between them form one event; when the
    # joined text is not JSON, each line is decoded on its own
    raw = b'data: {"a": 1}\ndata: {"b": 2}\ndata: {bad\ndata: 7\ndata: [DONE]\ndata: {"c": 3}\n\n'
    with caplog.at_level(logging.DEBUG, logger="glosa.llm"):
        items = list(iter_sse_json([raw], max_line_bytes=1000))
    assert items == [{"a": 1}, {"b": 2}, DONE]  # scalars dropped, nothing after [DONE]
    assert "{bad" not in caplog.text
    # a genuine multi-line JSON event still decodes as one value
    raw = b'data: {"a":\ndata: [1,\ndata: 2]}\n\n'
    assert list(iter_sse_json([raw], max_line_bytes=1000)) == [{"a": [1, 2]}]
    # a multi-line event where no line is JSON is skipped
    assert list(iter_sse_json([b"data: {x\ndata: y}\n\ndata: {}\n\n"], max_line_bytes=100)) == [{}]


def test_iter_sse_json_error_event():
    raw = b'event: error\ndata: {"error": {"message": "overloaded", "code": 503}}\n\n'
    with pytest.raises(ResponseError) as ei:
        list(iter_sse_json([raw], max_line_bytes=1000))
    assert ei.value.status_code == 503 and ei.value.retryable
    with pytest.raises(ResponseError) as ei:
        list(iter_sse_json([b"event: error\ndata: plain text\n\n"], max_line_bytes=1000))
    assert ei.value.detail == "plain text"


# --------------------------------------------------------------------------- StreamAssembler


def chunk(delta=None, finish=None, **extra):
    obj = {"id": "c", "object": "chat.completion.chunk", "model": "served-model"}
    obj["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    obj.update(extra)
    return obj


def asm(**kw):
    kw.setdefault("model", "requested")
    kw.setdefault("max_text_bytes", 1 << 20)
    kw.setdefault("max_tool_args_bytes", 1 << 16)
    return StreamAssembler(**kw)


def test_assembler_content_reasoning_usage_model():
    a = asm()
    evs = []
    evs += a.feed(chunk({"role": "assistant", "content": ""}))
    evs += a.feed(chunk({"reasoning_content": "think "}))
    evs += a.feed(chunk({"reasoning_content": "more"}))
    evs += a.feed(chunk({"content": "Hel", "refusal": None}))
    evs += a.feed(chunk({"content": "lo"}))
    evs += a.feed(chunk({}, finish="stop"))
    evs += a.feed(
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}
    )
    assert evs == [
        {"type": "reasoning", "text": "think "},
        {"type": "reasoning", "text": "more"},
        {"type": "content", "text": "Hel"},
        {"type": "content", "text": "lo"},
    ]
    r = a.finish(done=True)
    assert r.content == "Hello" and r.reasoning == "think more"
    assert r.finish_reason == "stop" and r.model == "served-model"
    assert r.usage["total_tokens"] == 7 and r.usage["prompt_tokens"] == 3
    assert r.message == {"role": "assistant", "content": "Hello", "reasoning_content": "think more"}
    assert "refusal" not in r.message


def test_assembler_reasoning_key_variant():
    a = asm()
    assert a.feed(chunk({"reasoning": "r1"})) == [{"type": "reasoning", "text": "r1"}]
    # both keys in one delta: reported once
    assert a.feed(chunk({"reasoning_content": "r2", "reasoning": "r2"})) == [
        {"type": "reasoning", "text": "r2"}
    ]
    a.feed(chunk({}, finish="stop"))
    r = a.finish(done=False)
    assert r.reasoning == "r1r2"
    assert r.message["reasoning"] == "r1r2" and "reasoning_content" not in r.message


def test_assembler_tool_calls_by_index():
    a = asm()
    evs = []
    evs += a.feed(
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "get_page", "arguments": ""},
                    }
                ]
            }
        )
    )
    evs += a.feed(
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "call_b",
                        "function": {"name": "browse", "arguments": '{"q"'},
                    }
                ]
            }
        )
    )
    evs += a.feed(chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"pages": '}}]}))
    # a server that repeats id/name on every fragment: reported once only
    evs += a.feed(
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_a",
                        "function": {"name": "get_page", "arguments": '"1-2"}'},
                    }
                ]
            }
        )
    )
    evs += a.feed(chunk({"tool_calls": [{"index": 1, "function": {"arguments": ': "x"}'}}]}))
    evs += a.feed(chunk({}, finish="tool_calls"))
    assert evs == [
        {
            "type": "tool_call_delta",
            "index": 0,
            "id": "call_a",
            "name": "get_page",
            "arguments": "",
        },
        {
            "type": "tool_call_delta",
            "index": 1,
            "id": "call_b",
            "name": "browse",
            "arguments": '{"q"',
        },
        {
            "type": "tool_call_delta",
            "index": 0,
            "id": None,
            "name": None,
            "arguments": '{"pages": ',
        },
        {"type": "tool_call_delta", "index": 0, "id": None, "name": None, "arguments": '"1-2"}'},
        {"type": "tool_call_delta", "index": 1, "id": None, "name": None, "arguments": ': "x"}'},
    ]
    r = a.finish(done=True)
    assert r.tool_calls == [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "get_page", "arguments": '{"pages": "1-2"}'},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "browse", "arguments": '{"q": "x"}'},
        },
    ]
    assert r.message["tool_calls"] == r.tool_calls
    assert r.message["content"] is None  # no text with tool calls


def test_assembler_tool_calls_without_index_or_id():
    a = asm()
    a.feed(chunk({"tool_calls": [{"id": "x1", "function": {"name": "f", "arguments": "{"}}]}))
    a.feed(chunk({"tool_calls": [{"function": {"arguments": "}"}}]}))  # continues the last call
    a.feed(
        chunk({"tool_calls": [{"id": "x2", "function": {"name": "g", "arguments": "{}"}}]})
    )  # new id: new call
    a.feed(
        chunk({"tool_calls": [{"id": "x1", "function": {"arguments": ""}}]})
    )  # known id maps back
    a.feed(
        chunk(
            {"tool_calls": [{"index": 0, "function": {"name": "nameless-later", "arguments": ""}}]}
        )
    )
    a.feed(chunk({}, finish="tool_calls"))
    r = a.finish(done=True)
    assert [(t["id"], t["function"]["name"], t["function"]["arguments"]) for t in r.tool_calls] == [
        ("x1", "f", "{}"),
        ("x2", "g", "{}"),
    ]


def test_assembler_reused_index_with_new_id_is_a_new_call():
    a = asm()
    a.feed(
        chunk(
            {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "f", "arguments": "{}"}}]}
        )
    )
    a.feed(
        chunk(
            {"tool_calls": [{"index": 0, "id": "b", "function": {"name": "g", "arguments": "{}"}}]}
        )
    )
    a.feed(chunk({}, finish="tool_calls"))
    r = a.finish(done=True)
    assert [(t["id"], t["function"]["name"]) for t in r.tool_calls] == [("a", "f"), ("b", "g")]


def test_assembler_synthesizes_missing_ids_and_dict_arguments():
    a = asm()
    a.feed(
        chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": {"k": "v"}}}]})
    )
    a.feed(chunk({}, finish="tool_calls"))
    r = a.finish(done=True)
    tc = r.tool_calls[0]
    assert tc["id"].startswith("call_") and len(tc["id"]) > 10
    assert json.loads(tc["function"]["arguments"]) == {"k": "v"}


def test_assembler_tool_args_cap():
    a = asm(max_tool_args_bytes=10)
    a.feed(
        chunk(
            {
                "tool_calls": [
                    {"index": 0, "id": "a", "function": {"name": "f", "arguments": "123456"}}
                ]
            }
        )
    )
    with pytest.raises(ResponseError, match="tool call too large") as ei:
        a.feed(
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": "7890é"}}]})
        )  # 11 bytes total
    assert not ei.value.retryable


def test_assembler_tool_call_count_cap():
    a = asm()
    for i in range(MAX_TOOL_CALLS):
        a.feed(
            chunk(
                {
                    "tool_calls": [
                        {"index": i, "id": f"c{i}", "function": {"name": "f", "arguments": "{}"}}
                    ]
                }
            )
        )
    with pytest.raises(ResponseError, match="too many tool calls"):
        a.feed(chunk({"tool_calls": [{"index": 10**9, "id": "big", "function": {"name": "f"}}]}))


def test_assembler_text_cap():
    a = asm(max_text_bytes=10)
    a.feed(chunk({"content": "12345"}))
    with pytest.raises(ResponseError, match="response too large"):
        a.feed(chunk({"reasoning_content": "678901"}))


def test_assembler_error_chunk_raises():
    a = asm()
    a.feed(chunk({"content": "partial"}))
    err = {"message": "upstream overloaded", "code": 502}
    with pytest.raises(ResponseError) as ei:
        a.feed({"error": err, "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}]})
    assert ei.value.status_code == 502 and ei.value.retryable
    assert "upstream overloaded" in str(ei.value)
    with pytest.raises(ResponseError) as ei:
        asm().feed({"error": {"message": "bad request", "code": 400}})
    assert ei.value.status_code == 400 and not ei.value.retryable


def test_assembler_ignores_junk_and_other_choices():
    a = asm()
    assert a.feed("not a dict") == []
    assert a.feed({"choices": "nope"}) == []
    assert a.feed({"choices": [{"index": 1, "delta": {"content": "other choice"}}]}) == []
    assert a.feed({"choices": [{"index": 0, "delta": "junk"}]}) == []
    assert a.feed(
        {"choices": [{"delta": {"content": "x", "tool_calls": ["junk", {"index": "z"}]}}]}
    ) == [{"type": "content", "text": "x"}]


def test_assembler_message_in_final_chunk():
    # some servers send a "message" instead of a "delta"
    a = asm()
    evs = a.feed(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "whole"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    assert evs == [{"type": "content", "text": "whole"}]
    assert a.finish(done=False).content == "whole"


def test_assembler_extra_fields_for_replay():
    a = asm()
    a.feed(
        chunk(
            {
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "ab", "index": 0, "format": "f1"}
                ]
            }
        )
    )
    a.feed(chunk({"reasoning_details": [{"type": "reasoning.text", "text": "cd", "index": 0}]}))
    a.feed(
        chunk({"reasoning_details": [{"type": "reasoning.text", "signature": "sig", "index": 0}]})
    )
    a.feed(
        chunk({"reasoning_details": [{"type": "reasoning.encrypted", "data": "xyz", "index": 1}]})
    )
    a.feed(chunk({"custom_trace": "p1"}))
    a.feed(chunk({"custom_trace": "p2", "audio": None, "annotations": []}))
    a.feed(chunk({"content": "ok"}, finish="stop"))
    m = a.finish(done=True).message
    assert m["reasoning_details"] == [
        {"type": "reasoning.text", "text": "abcd", "index": 0, "format": "f1", "signature": "sig"},
        {"type": "reasoning.encrypted", "data": "xyz", "index": 1},
    ]
    assert m["custom_trace"] == "p1p2"
    assert "audio" not in m and "annotations" not in m


def test_assembler_finish_rules():
    with pytest.raises(ResponseError) as ei:
        asm().finish(done=True)  # no choices at all
    assert ei.value.retryable and ei.value.status_code == 200 and "no choices" in str(ei.value)
    a = asm()
    a.feed({"choices": [], "usage": {"prompt_tokens": 1}})
    with pytest.raises(ResponseError, match="no choices"):
        a.finish(done=True)
    a = asm()
    a.feed(chunk({"content": "trunc"}))
    with pytest.raises(ResponseError, match="ended early") as ei:
        a.finish(done=False)
    assert ei.value.retryable
    # [DONE] without a finish reason is a normal end
    a = asm()
    a.feed(chunk({"content": "x"}))
    r = a.finish(done=True)
    assert r.content == "x" and r.finish_reason is None and r.model == "served-model"


def test_assembler_empty_reply_keeps_empty_content():
    a = asm()
    a.feed(chunk({"role": "assistant"}, finish="stop"))
    r = a.finish(done=True)
    assert (
        r.content == ""
        and r.message == {"role": "assistant", "content": ""}
        and r.reasoning is None
    )


# --------------------------------------------------------------------------- parse_completion


def body(message, finish="stop", **extra):
    out = {
        "id": "x",
        "object": "chat.completion",
        "model": "served",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
    }
    out.update(extra)
    return out


def pc(b, **kw):
    kw.setdefault("model", "requested")
    kw.setdefault("max_tool_args_bytes", 1 << 16)
    return parse_completion(b, **kw)


def test_parse_completion_message_normalization():
    msg = {
        "role": "assistant",
        "content": "answer",
        "refusal": None,
        "annotations": [],
        "audio": None,
        "function_call": None,
        "tool_calls": [],
        "reasoning_content": "why",
        "reasoning_details": [{"type": "reasoning.text", "text": "why"}],
        "provider_field": {"k": 1},
    }
    r = pc(body(msg, usage={"prompt_tokens": 2, "completion_tokens": 3}))
    assert r.content == "answer" and r.reasoning == "why" and r.tool_calls == []
    assert r.message == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "why",
        "reasoning_details": [{"type": "reasoning.text", "text": "why"}],
        "provider_field": {"k": 1},
    }
    assert r.usage["total_tokens"] == 5 and r.model == "served" and r.finish_reason == "stop"


def test_parse_completion_null_content_and_tool_calls():
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
            {"type": "function", "function": {"name": "g", "arguments": {"b": 2}}},
            "junk",
        ],
    }
    r = pc(body(msg, finish="tool_calls"))
    assert r.content == ""
    assert r.message["content"] is None
    assert [t["function"]["name"] for t in r.tool_calls] == ["f", "g"]
    assert r.tool_calls[0]["id"] == "c1" and r.tool_calls[1]["id"].startswith("call_")
    assert json.loads(r.tool_calls[1]["function"]["arguments"]) == {"b": 2}
    assert r.message["tool_calls"] == r.tool_calls
    # null content without tool calls becomes "" (a valid replay message)
    assert pc(body({"role": "assistant", "content": None})).message["content"] == ""


def test_parse_completion_list_content_and_reasoning_variant():
    msg = {
        "role": "assistant",
        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        "reasoning": "r",
    }
    r = pc(body(msg))
    assert r.content == "ab" and r.reasoning == "r"
    assert r.message["content"] == msg["content"] and r.message["reasoning"] == "r"


def test_parse_completion_model_fallback_and_missing_usage():
    b = body({"role": "assistant", "content": "x"})
    del b["model"]
    r = pc(b)
    assert r.model == "requested" and r.usage["total_tokens"] == 0


@pytest.mark.parametrize(
    "b",
    [
        {"choices": []},
        {"object": "chat.completion"},
        {"choices": None},
        {"choices": ["junk"]},
        {"choices": [{"index": 0, "finish_reason": "stop"}]},
    ],
)
def test_parse_completion_empty_choices_retryable(b):
    with pytest.raises(ResponseError) as ei:
        pc(b)
    assert ei.value.retryable and ei.value.status_code == 200


def test_parse_completion_error_in_body():
    with pytest.raises(ResponseError) as ei:
        pc({"error": {"message": "Upstream error", "code": 502}})
    assert ei.value.status_code == 502 and ei.value.retryable
    with pytest.raises(ResponseError) as ei:
        pc({"error": {"message": "context too long", "code": 400}})
    assert ei.value.status_code == 400 and not ei.value.retryable
    with pytest.raises(ResponseError) as ei:
        pc({"error": "no code"})
    assert ei.value.status_code is None and ei.value.retryable


def test_parse_completion_rejects_non_object_and_big_args():
    with pytest.raises(ResponseError) as ei:
        pc([1, 2])
    assert not ei.value.retryable
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "x" * 100}}],
    }
    with pytest.raises(ResponseError, match="tool call too large"):
        pc(body(msg), max_tool_args_bytes=50)
    many = {
        "role": "assistant",
        "tool_calls": [
            {"id": str(i), "function": {"name": "f"}} for i in range(MAX_TOOL_CALLS + 1)
        ],
    }
    with pytest.raises(ResponseError, match="too many"):
        pc(body(many))


def test_result_events():
    msg = {
        "role": "assistant",
        "content": "hi",
        "reasoning_content": "r",
        "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"}}],
    }
    evs = list(result_events(pc(body(msg))))
    assert evs == [
        {"type": "reasoning", "text": "r"},
        {"type": "content", "text": "hi"},
        {"type": "tool_call_delta", "index": 0, "id": "a", "name": "f", "arguments": "{}"},
    ]


# --------------------------------------------------------------------------- extra-field bounds


def test_extra_cost_counts_objects_not_json_bytes():
    wide = [[] for _ in range(1000)]
    assert len(json.dumps(wide, separators=(",", ":"))) < 3 * 1000 + 2  # 3 bytes of JSON each
    assert _extra_cost(wide, 10**9) >= 1000 * _NODE_COST  # but a Python object each
    assert _extra_cost("abc", 10**9) == _NODE_COST + 3
    four = {"a": {"b": {"c": {"d": 1}}}}
    assert _extra_cost(four, 10**9) > 0
    assert _extra_cost({"x": four}, 10**9) == -1  # five container levels
    assert _extra_cost({"x": four}, 10**9, depth=5) > 0
    # the walk stops as soon as the limit is passed
    assert _extra_cost(wide, 100) < 1000 * _NODE_COST


def test_deeply_nested_extra_items_are_dropped():
    # the reviewer's flood: items nested past the depth bound used to cost 8 bytes each
    inner = [[] for _ in range(2000)]
    a = asm()
    for i in range(50):
        a.feed(chunk({"x_extra": [{"index": i, "a": {"b": {"c": {"d": {"e": inner}}}}}]}))
    a.feed(chunk({"content": "ok"}, finish="stop"))
    r = a.finish(done=True)
    assert "x_extra" not in r.message and r.content == "ok"
    assert a._size < 1000


def test_wide_extra_items_are_charged_by_memory():
    a = asm(max_text_bytes=1 << 20)
    fed = 0
    with pytest.raises(ResponseError, match="response too large"):
        for i in range(100):
            a.feed(chunk({"x_extra": [{"index": i, "e": [[] for _ in range(5000)]}]}))
            fed += 1
    assert fed < 8  # about 280 KB each, not the 40 KB the JSON-ish estimate gave


def test_extras_flood_memory_is_bounded_by_the_cap():
    cap = 2 << 20

    def lines():
        for i in range(200):
            item = {"index": i, "e": [[] for _ in range(20_000)]}
            delta = {"choices": [{"index": 0, "delta": {"x_extra": [item]}}]}
            yield b"data: " + json.dumps(delta).encode() + b"\n\n"

    tracemalloc.start()
    try:
        a = asm(max_text_bytes=cap)
        with pytest.raises(ResponseError, match="too large"):
            for obj in iter_sse_json(lines(), max_line_bytes=1 << 20):
                a.feed(obj)
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert held < 3 * cap, held  # the assembler plus the last parsed line


def test_extra_fields_are_capped_in_number_and_name_length():
    a = asm()
    for i in range(100):
        a.feed(chunk({f"x_field_{i:03d}": f"v{i}"}))
    a.feed(chunk({"x_field_000": "+more"}))  # a kept field keeps growing
    a.feed(chunk({"content": "ok"}, finish="stop"))
    m = a.finish(done=True).message
    assert sorted(k for k in m if k.startswith("x_field_")) == [
        f"x_field_{i:03d}" for i in range(_MAX_EXTRA_KEYS)
    ]
    assert m["x_field_000"] == "v0+more"
    b = asm()
    b.feed(chunk({"y" * 500: "v", "content": "ok"}, finish="stop"))
    assert "y" * 500 not in b.finish(done=True).message


def test_many_reasoning_details_fragments_merge_exactly_and_quickly():
    a = asm()
    t0 = time.perf_counter()
    for i in range(3000):
        a.feed(
            chunk(
                {"reasoning_details": [{"type": "reasoning.text", "index": 0, "text": str(i % 10)}]}
            )
        )
    a.feed(chunk({"reasoning_details": [{"type": "reasoning.text", "index": 0, "signature": "s"}]}))
    a.feed(chunk({"content": "ok"}, finish="stop"))
    (entry,) = a.finish(done=True).message["reasoning_details"]
    assert entry["text"] == "".join(str(i % 10) for i in range(3000))
    assert entry["signature"] == "s" and time.perf_counter() - t0 < 5


def test_many_small_fragments_assemble_exactly():
    a = asm()
    letters = [chr(97 + i % 26) for i in range(1000)]
    for c in letters:
        a.feed(chunk({"content": c, "reasoning_content": c.upper(), "x_trace": c}))
    a.feed(chunk({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f"}}]}))
    for _ in range(700):
        a.feed(chunk({"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}))
    a.feed(chunk({}, finish="tool_calls"))
    r = a.finish(done=True)
    assert r.content == "".join(letters) and r.reasoning == "".join(letters).upper()
    assert r.message["x_trace"] == "".join(letters)
    assert r.tool_calls[0]["function"] == {"name": "f", "arguments": "x" * 700}


def test_tool_call_ids_and_names_count_against_the_cap():
    with pytest.raises(ResponseError, match="response too large"):
        asm(max_text_bytes=1000).feed(
            chunk({"tool_calls": [{"index": 0, "id": "i" * 2000, "function": {"name": "f"}}]})
        )
    with pytest.raises(ResponseError, match="response too large"):
        asm(max_text_bytes=1000).feed(
            chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "n" * 2000}}]})
        )


def test_parse_completion_bounds_extra_fields():
    six = {"a": {"b": {"c": {"d": {"e": {"f": 1}}}}}}  # six container levels
    msg = {
        "role": "assistant",
        "content": "x",
        "too_deep": six,
        "annotations": [{"type": "url_citation", "url_citation": {"url": "u"}}],
        **{f"f{i:02d}": i + 1 for i in range(60)},
    }
    m = pc(body(msg)).message
    assert "too_deep" not in m and m["annotations"] == msg["annotations"]
    assert sorted(k for k in m if k[0] == "f" and k[1:].isdigit()) == [
        f"f{i:02d}" for i in range(_MAX_EXTRA_KEYS - 1)
    ]
    wide = {"role": "assistant", "content": "x", "wide": [[] for _ in range(1000)]}
    with pytest.raises(ResponseError, match="too large") as ei:
        pc(body(wide), max_extra_bytes=10_000)
    assert not ei.value.retryable
    assert len(pc(body(wide)).message["wide"]) == 1000  # no budget given
