"""Integration tests for glosa.llm.LLMClient against the scriptable mock server."""

from __future__ import annotations

import dataclasses
import functools
import gc
import gzip
import json
import logging
import re
import socket
import subprocess
import sys
import threading
import time
import tracemalloc
import weakref
import zlib

import httpx
import pytest

from glosa.config import DEFAULT_LIMITS, Backend
from glosa.errors import ConfigError, InvalidInputError, LLMError
from glosa.llm import ChatResult, LLMClient, StreamHandle, Usage
from glosa.llm import retry as retry_mod
from glosa.llm.http import DECODE_STEP, _Inflater
from glosa.llm.retry import LEAST_EFFORT, OwnValue
from glosa.llm.sse import ResponseError
from mock_llm import chat_response, sse_chunks

SECRET = "sk-test-SECRET"
MSGS = [{"role": "user", "content": "hello"}]


@pytest.fixture(autouse=True)
def _fresh_memo():
    retry_mod.clear_refused()
    yield
    retry_mod.clear_refused()


class Sleeps(list):
    def __call__(self, seconds: float) -> None:
        self.append(seconds)


def make(mock_llm, *, backend=None, **kw):
    sleeps = Sleeps()
    kw.setdefault("sleep", sleeps)
    b = Backend.from_value(backend if backend is not None else mock_llm.backend())
    client = LLMClient(b, **kw)
    return client, sleeps


def err_json(message, status):
    return {"status": status, "json": {"error": {"message": message, "type": "x", "code": status}}}


# --------------------------------------------------------------------------- basics


def test_complete_basic_request_shape(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("hi there"))
    r = client.complete(MSGS, model="my-model")
    assert isinstance(r, ChatResult)
    assert r.content == "hi there" and r.finish_reason == "stop" and r.model == "mock-model"
    req = mock_llm.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["json"] == {"model": "my-model", "messages": MSGS}  # optional fields only when set
    h = req["headers"]
    assert h["authorization"] == f"Bearer {SECRET}"
    assert h["content-type"] == "application/json"
    assert h["accept"] == "application/json"
    assert h["user-agent"].startswith("glosa/")
    client.close()


def test_optional_fields_sent_when_set(mock_llm):
    client, _ = make(mock_llm, backend=mock_llm.backend(reasoning_effort="low"))
    mock_llm.enqueue(chat_response("x"), chat_response("y"))
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    client.complete(
        MSGS,
        model="m",
        tools=tools,
        tool_choice="auto",
        response_format={"type": "json_object"},
        temperature=0.0,
        top_p=0.5,
        max_tokens=64,
    )
    body = mock_llm.requests[0]["json"]
    assert body["tools"] == tools and body["tool_choice"] == "auto"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.0 and body["top_p"] == 0.5 and body["max_tokens"] == 64
    assert body["reasoning_effort"] == "low"  # backend default
    client.complete(MSGS, model="m", reasoning_effort="high")
    assert mock_llm.requests[1]["json"]["reasoning_effort"] == "high"


def test_complete_text_and_null_content(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("plain"), chat_response(None))
    assert client.complete_text("q", model="m") == "plain"
    assert mock_llm.requests[0]["json"]["messages"] == [{"role": "user", "content": "q"}]
    assert client.complete_text("q", model="m") == ""
    with pytest.raises(InvalidInputError):
        client.complete_text(123, model="m")  # type: ignore[arg-type]


def test_lazy_http_client_and_reuse_after_close(mock_llm):
    client, _ = make(mock_llm)
    assert client._http_client is None
    mock_llm.default = lambda req: chat_response("ok")
    client.complete(MSGS, model="m")
    first = client._http_client
    assert first is not None
    client.complete(MSGS, model="m")
    assert client._http_client is first
    client.close()
    assert client._http_client is None
    client.close()  # idempotent
    assert client.complete(MSGS, model="m").content == "ok"
    with client:
        pass
    assert client._http_client is None


def test_lane_defaults_and_validation(mock_llm):
    b = Backend.from_value(mock_llm.backend())
    idx = LLMClient(b)
    chat = LLMClient(b, lane="chat")
    assert (idx.max_retries, idx.retry_cap) == (9, 30.0)
    assert (chat.max_retries, chat.retry_cap) == (3, 8.0)
    custom = LLMClient(b, lane="chat", max_retries=0, retry_cap=0.01)
    assert (custom.max_retries, custom.retry_cap) == (0, 0.01)
    for bad in (
        {"lane": "other"},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": True},
        {"retry_cap": -1},
        {"retry_cap": float("nan")},
        {"sleep": 3},
    ):
        with pytest.raises(ConfigError):
            LLMClient(b, **bad)
    with pytest.raises(ConfigError):
        LLMClient("http://x")  # type: ignore[arg-type]
    # a dict backend is accepted
    assert LLMClient(mock_llm.backend()).base_url == mock_llm.base_url


def test_input_validation(mock_llm):
    client, _ = make(mock_llm)
    with pytest.raises(ConfigError):
        client.complete(MSGS, model="")
    with pytest.raises(ConfigError):
        client.complete(MSGS, model=None)  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        client.complete([], model="m")
    with pytest.raises(InvalidInputError):
        client.complete(["not a dict"], model="m")  # type: ignore[list-item]
    with pytest.raises(InvalidInputError):
        client.complete(MSGS, model="m", tools={"a": 1})  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        client.complete([{"role": "user", "content": {1, 2}}], model="m")
    with pytest.raises(InvalidInputError):
        client.complete(MSGS, model="m", temperature=float("nan"))
    assert mock_llm.requests == []


def test_lone_surrogates_are_scrubbed(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("ok"))
    client.complete([{"role": "user", "content": "bad \ud800 text"}], model="m")
    assert mock_llm.requests[0]["json"]["messages"][0]["content"] == "bad \ufffd text"


def test_non_ascii_content_is_sent_as_utf8(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("ok"))
    client.complete([{"role": "user", "content": "日本語 ✓"}], model="m")
    assert mock_llm.requests[0]["json"]["messages"][0]["content"] == "日本語 ✓"


# --------------------------------------------------------------------------- retry matrix


def test_429_retry_after_seconds(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(
        {"status": 429, "headers": {"retry-after": "2"}, "json": {"error": {"message": "slow"}}},
        chat_response("ok"),
    )
    assert client.complete(MSGS, model="m").content == "ok"
    assert sleeps == [2.0] and len(mock_llm.requests) == 2


def test_429_retry_after_ms(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(
        {"status": 429, "headers": {"retry-after-ms": "1500"}, "json": {}}, chat_response("ok")
    )
    client.complete(MSGS, model="m")
    assert sleeps == [1.5]


def test_429_out_of_range_retry_after_uses_backoff(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(
        {"status": 429, "headers": {"retry-after": "3600"}, "json": {}},
        {"status": 429, "json": {}},
        chat_response("ok"),
    )
    client.complete(MSGS, model="m")
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 1.0 and 1.0 <= sleeps[1] <= 2.0  # min(cap, 2**i) * U(0.5, 1)


@pytest.mark.parametrize("status", [500, 502, 503, 504, 408, 409])
def test_retryable_statuses(mock_llm, status):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(err_json("transient", status), chat_response("ok"))
    assert client.complete(MSGS, model="m").content == "ok"
    assert len(mock_llm.requests) == 2 and len(sleeps) == 1


def test_connection_drop_is_retried(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue({"close": True}, {"close": True}, chat_response("ok"))
    assert client.complete(MSGS, model="m").content == "ok"
    assert len(mock_llm.requests) == 3 and len(sleeps) == 2


def test_read_timeout_is_retried(mock_llm):
    client, sleeps = make(mock_llm, backend=mock_llm.backend(timeout=0.5))
    mock_llm.enqueue({"delay": 2.0, **chat_response("late")}, chat_response("fast"))
    assert client.complete(MSGS, model="m").content == "fast"
    assert len(sleeps) == 1


def test_x_should_retry_true_and_false(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        {"status": 418, "headers": {"x-should-retry": "true"}, "json": {}}, chat_response("ok")
    )
    assert client.complete(MSGS, model="m").content == "ok"
    assert len(mock_llm.requests) == 2
    mock_llm.reset()
    mock_llm.enqueue(
        {
            "status": 503,
            "headers": {"x-should-retry": "false"},
            "json": {"error": {"message": "nope"}},
        }
    )
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code == 503 and not e.retryable and not e.exhausted and not e.fatal
    assert len(mock_llm.requests) == 1


@pytest.mark.parametrize("payload", [{"choices": []}, {"id": "x", "object": "chat.completion"}])
def test_empty_choices_retried(mock_llm, payload):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue({"status": 200, "json": payload}, chat_response("finally"))
    assert client.complete(MSGS, model="m").content == "finally"
    assert len(mock_llm.requests) == 2 and len(sleeps) == 1


def test_error_object_in_200_body(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        {"status": 200, "json": {"error": {"message": "Upstream down", "code": 502}}},
        chat_response("ok"),
    )
    assert client.complete(MSGS, model="m").content == "ok"
    mock_llm.reset()
    mock_llm.enqueue(
        {"status": 200, "json": {"error": {"message": "context too long", "code": 400}}}
    )
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.status_code == 400 and not ei.value.retryable and len(mock_llm.requests) == 1
    assert "context too long" in str(ei.value)


@pytest.mark.parametrize(
    "error, status",
    [
        ({"message": "too long", "code": "context_length_exceeded"}, 400),
        ({"message": "too long", "type": "invalid_request_error", "code": None}, 400),
        ({"message": "slow down", "type": "rate_limit_error"}, 429),
        ({"message": "busy", "type": "overloaded_error"}, 503),
        ({"message": "x", "code": 502, "type": "invalid_request_error"}, 502),  # numeric wins
        ({"message": "x", "code": "something_else"}, None),
        ({"message": "x", "code": "context_length_exceeded" * 10}, None),  # absurd: ignored
        ("plain text error", None),
    ],
)
def test_error_info_maps_string_codes(error, status):
    assert retry_mod.error_info(error)[1] == status


def test_body_error_with_string_code_is_a_plain_400(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(
        {"json": {"error": {"message": "prompt too long", "code": "context_length_exceeded"}}}
    )
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code == 400 and not e.retryable and not e.fatal
    assert len(mock_llm.requests) == 1 and not sleeps


def test_body_error_without_status_is_soft(mock_llm):
    client, sleeps = make(mock_llm)  # index lane: 9 retries for ordinary transient errors
    mock_llm.enqueue(*[{"json": {"error": "Prompt is too long"}}] * 6)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code is None and e.retryable and not e.exhausted and not e.fatal
    assert len(mock_llm.requests) == 1 + retry_mod.SOFT_RETRIES
    assert len(sleeps) == retry_mod.SOFT_RETRIES


def test_body_error_without_status_can_recover(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue({"json": {"error": {"message": "upstream hiccup"}}}, chat_response("fine"))
    assert client.complete(MSGS, model="m").content == "fine"
    assert len(mock_llm.requests) == 2 and len(sleeps) == 1


def test_stream_error_chunk_without_status_is_soft(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(*[{"sse": [{"error": {"message": "boom"}}], "done": False}] * 6)
    with pytest.raises(LLMError) as ei:
        list(client.stream(MSGS, model="m"))
    assert not ei.value.fatal and not ei.value.exhausted
    assert len(mock_llm.requests) == 1 + retry_mod.SOFT_RETRIES


def test_transport_errors_keep_the_full_ladder_and_stay_fatal():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    b = Backend.from_value({"base_url": f"http://127.0.0.1:{port}/v1", "connect_timeout": 0.5})
    sleeps = Sleeps()
    client = LLMClient(b, max_retries=4, sleep=sleeps)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.exhausted and ei.value.fatal and len(sleeps) == 4


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 413])
def test_non_retryable_statuses(mock_llm, status):
    client, sleeps = make(mock_llm)
    mock_llm.enqueue(err_json(f"error {status}", status))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code == status and not e.retryable and not e.exhausted
    assert e.fatal is (status in (401, 403, 404))
    assert len(mock_llm.requests) == 1 and sleeps == []
    assert str(e) == f"LLM request failed: HTTP {status} (attempt 1/10): error {status}"


def test_exhaustion_attributes(mock_llm):
    client, sleeps = make(mock_llm, max_retries=2)
    mock_llm.default = lambda req: err_json("overloaded", 503)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert len(mock_llm.requests) == 3 and len(sleeps) == 2
    assert e.status_code == 503 and e.retryable and e.exhausted and e.fatal
    assert str(e) == "LLM request failed: HTTP 503 (attempt 3/3): overloaded"


def test_index_lane_makes_ten_attempts(mock_llm):
    client, sleeps = make(mock_llm)
    mock_llm.default = lambda req: {
        "status": 500,
        "raw": b"<html>oops</html>",
        "content_type": "text/html",
    }
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert len(mock_llm.requests) == 10 and len(sleeps) == 9
    assert "(attempt 10/10)" in str(ei.value) and "oops" not in str(ei.value)
    assert all(s <= 30.0 for s in sleeps)


def test_chat_lane_makes_four_attempts(mock_llm):
    client, sleeps = make(mock_llm, lane="chat")
    mock_llm.default = lambda req: {"close": True}
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert len(mock_llm.requests) == 4 and len(sleeps) == 3
    assert e.status_code is None and e.exhausted and e.retryable and e.fatal
    assert "(attempt 4/4)" in str(e)
    assert all(s <= 8.0 for s in sleeps)


def test_empty_choices_exhaustion(mock_llm):
    client, _ = make(mock_llm, max_retries=1)
    mock_llm.default = lambda req: {"status": 200, "json": {"choices": []}}
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code == 200 and e.exhausted and e.fatal
    assert "no choices" in str(e)


def test_connect_error_exhaustion():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    b = Backend.from_value(
        {"base_url": f"http://127.0.0.1:{port}/v1", "api_key": SECRET, "connect_timeout": 0.5}
    )
    sleeps = Sleeps()
    client = LLMClient(b, max_retries=1, sleep=sleeps)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.exhausted and e.retryable and e.status_code is None
    assert "Connect" in str(e) and len(sleeps) == 1


def test_invalid_json_body_not_retried(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"status": 200, "raw": b"{not json", "content_type": "application/json"})
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert not ei.value.retryable and len(mock_llm.requests) == 1
    assert "not valid JSON" in str(ei.value)


def test_too_deep_json_body_is_invalid(mock_llm):
    # 600 levels parse with Python's own limits; glosa's 512-level limit refuses them
    client, _ = make(mock_llm)
    deep = b'{"choices": ' + b"[" * 600 + b"]" * 600 + b"}"
    mock_llm.enqueue({"status": 200, "raw": deep, "content_type": "application/json"})
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert not ei.value.retryable and len(mock_llm.requests) == 1
    assert "not valid JSON" in str(ei.value)
    # an error body that deep is not decoded either, so its message is not reported
    body = b'{"error": {"message": "decoded-marker"}, "x": ' + b"[" * 600 + b"]" * 600 + b"}"
    mock_llm.enqueue({"status": 400, "raw": body, "content_type": "application/json"})
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.status_code == 400 and "decoded-marker" not in str(ei.value)


# --------------------------------------------------------------------------- refused-field memo


REFUSE_EFFORT = {
    "status": 400,
    "json": {
        "error": {
            "message": "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
            "type": "invalid_request_error",
            "param": "reasoning_effort",
            "code": "unsupported_parameter",
        }
    },
}


def test_refused_field_resent_once_and_remembered(mock_llm):
    client, sleeps = make(mock_llm, max_retries=0)  # the resend must not need the ladder
    mock_llm.enqueue(REFUSE_EFFORT, chat_response("ok"))
    assert client.complete(MSGS, model="m", reasoning_effort="low").content == "ok"
    first, second = (r["json"] for r in mock_llm.requests)
    assert first["reasoning_effort"] == "low"
    assert "reasoning_effort" not in second
    assert sleeps == []
    # never sent again to this model on this server ...
    mock_llm.enqueue(chat_response("again"))
    client.complete(MSGS, model="m", reasoning_effort="high")
    assert "reasoning_effort" not in mock_llm.requests[2]["json"]
    # ... also from another client instance on the same server
    other, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("again"))
    other.complete(MSGS, model="m", reasoning_effort="high")
    assert "reasoning_effort" not in mock_llm.requests[3]["json"]
    # ... but still sent to another model
    mock_llm.enqueue(chat_response("other model"))
    client.complete(MSGS, model="m2", reasoning_effort="high")
    assert mock_llm.requests[4]["json"]["reasoning_effort"] == "high"


def test_refusal_of_unsent_field_raises(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(REFUSE_EFFORT)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")  # no reasoning_effort was sent
    assert ei.value.status_code == 400 and len(mock_llm.requests) == 1


def test_refusal_not_remembered_when_resend_fails(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(REFUSE_EFFORT, err_json("context length exceeded", 400))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m", reasoning_effort="low")
    assert "context length" in str(ei.value) and len(mock_llm.requests) == 2
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m", reasoning_effort="low")
    assert mock_llm.requests[2]["json"]["reasoning_effort"] == "low"


def test_refused_replayed_reasoning_content_422(mock_llm):
    client, _ = make(mock_llm)
    history = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "thoughts",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]
    mock_llm.enqueue(
        {
            "status": 422,
            "json": {
                "detail": [
                    {
                        "loc": ["body", "messages", 1, "reasoning_content"],
                        "msg": "Extra inputs are not permitted",
                    }
                ]
            },
        },
        chat_response("ok"),
    )
    client.complete(history, model="m")
    sent = mock_llm.requests[1]["json"]["messages"]
    assert "reasoning_content" not in sent[1] and sent[1]["tool_calls"][0]["id"] == "c1"
    assert history[1]["reasoning_content"] == "thoughts"  # the caller's messages are untouched
    mock_llm.enqueue(chat_response("ok"))
    client.complete(history, model="m")
    assert "reasoning_content" not in mock_llm.requests[2]["json"]["messages"][1]


def test_refused_field_from_extra_body_and_stream_options(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        err_json("Unrecognized request arguments supplied: prompt_cache_key, stream_options", 400),
        {"sse": sse_chunks("streamed")},
    )
    h = client.stream(MSGS, model="m", extra_body={"prompt_cache_key": "k1", "custom": 1})
    assert "".join(e["text"] for e in h if e["type"] == "content") == "streamed"
    first, second = (r["json"] for r in mock_llm.requests)
    assert first["prompt_cache_key"] == "k1" and first["stream_options"] == {"include_usage": True}
    assert "prompt_cache_key" not in second and "stream_options" not in second
    assert second["stream"] is True and second["custom"] == 1


# Fields glosa adds itself


def _own(client, mock_llm, *replies, **kw):
    """Send one request with glosa's own effort; returns the efforts of all attempts."""
    before = len(mock_llm.requests)
    mock_llm.enqueue(*replies)
    client.complete(MSGS, model="m", reasoning_effort=LEAST_EFFORT, **kw)
    return [r["json"].get("reasoning_effort") for r in mock_llm.requests[before:]]


OK = chat_response("ok")


def test_own_effort_moves_to_the_least_one_the_server_lists(mock_llm):
    client, _ = make(mock_llm)
    refusal = err_json(
        "Unsupported value: 'reasoning_effort' does not support 'none' with this model. "
        "Supported values are: 'minimal', 'low', 'medium', and 'high'.",
        400,
    )
    assert _own(client, mock_llm, refusal, OK) == ["none", "minimal"]
    assert _own(client, mock_llm, OK) == ["minimal"]  # remembered
    literal = {"loc": ["body", "reasoning_effort"], "msg": "Input should be 'low' or 'high'"}
    other, _ = make(mock_llm, backend=mock_llm.backend(api_key="another-key"))
    assert _own(other, mock_llm, {"status": 422, "json": {"detail": [literal]}}, OK) == [
        "minimal",
        "low",
    ]


NAMED = "Unrecognized request argument supplied: reasoning_effort"
METADATA = {"message": "Provider returned error", "code": 400, "metadata": {"raw": NAMED}}


@pytest.mark.parametrize(
    ("refusal", "named"),
    [
        (err_json(NAMED, 400), True),
        (err_json(NAMED, 403), True),
        (err_json(NAMED, 500), True),
        ({"json": {"error": NAMED}}, True),
        ({"json": {"error": METADATA}}, True),
        (err_json("Budget 0 is invalid. This model only works in thinking mode.", 400), False),
        (err_json("Invalid model parameters", 400), False),
        ({"json": {"error": {"message": "Thinking cannot be turned off", "code": 400}}}, False),
        (err_json("No endpoints found that can handle the requested parameters.", 404), False),
    ],
)
def test_own_effort_is_left_out_when_refused(mock_llm, refusal, named):
    client, _ = make(mock_llm)
    assert _own(client, mock_llm, refusal, OK) == ["none", None]
    if not named:  # once may be chance
        assert _own(client, mock_llm, refusal, OK) == ["none", None]
    assert _own(client, mock_llm, OK) == [None]
    mock_llm.enqueue(OK)  # an effort the caller sets is still sent
    client.complete(MSGS, model="m", reasoning_effort="high")
    assert mock_llm.requests[-1]["json"]["reasoning_effort"] == "high"


def test_a_refused_prompt_is_not_blamed_on_glosas_own_field(mock_llm):
    client, _ = make(mock_llm)
    for n, text in enumerate(
        (
            "This model's maximum context length is 8192 tokens",
            "The response was filtered due to the prompt triggering our content management policy",
            "The model `m` does not exist",
        ),
        1,
    ):
        with pytest.raises(LLMError, match=re.escape(text[:20])):
            _own(client, mock_llm, err_json(text, 400))
        assert len(mock_llm.requests) == n  # not asked again
    with pytest.raises(LLMError, match="odd"):
        _own(client, mock_llm, err_json("odd", 400), err_json("odd", 400))
    assert len(mock_llm.requests) == 5  # asked again once, without the field
    assert _own(client, mock_llm, OK) == ["none"]


def test_a_later_refusal_without_a_name_is_understood_too(mock_llm):
    client, _ = make(mock_llm)  # a router with a second upstream, or a restarted server
    refusal = err_json("Provider returned error", 400)
    assert _own(client, mock_llm, OK) == ["none"]
    assert _own(client, mock_llm, refusal, OK) == ["none", None]
    assert _own(client, mock_llm, OK) == ["none"]
    assert _own(client, mock_llm, refusal, OK) == ["none", None]
    assert _own(client, mock_llm, OK) == [None]


def test_a_server_error_over_glosas_own_field(mock_llm):
    client, sleeps = make(mock_llm)
    fault = err_json("internal error", 500)
    assert _own(client, mock_llm, fault, OK) == ["none", "none"]  # a fault that passed
    retry_mod.clear_refused()
    for _ in range(2):
        assert _own(client, mock_llm, fault, fault, OK) == ["none", "none", None]
    assert _own(client, mock_llm, OK) == [None]
    retry_mod.clear_refused()
    assert _own(client, mock_llm, OK) == ["none"]
    # The server is known to take it, so this is an outage.
    assert _own(client, mock_llm, fault, fault, fault, OK) == ["none"] * 4


def test_glosas_own_field_goes_before_the_callers(mock_llm):
    client, _ = make(mock_llm)
    both = err_json("'temperature' cannot be combined with 'reasoning_effort'", 400)
    assert _own(client, mock_llm, both, OK, temperature=0) == ["none", None]
    assert _own(client, mock_llm, OK, temperature=0) == [None]
    assert [r["json"].get("temperature") for r in mock_llm.requests] == [0, 0, 0]


def test_the_callers_value_refused_in_a_200_body_is_an_error(mock_llm, caplog):
    client, _ = make(mock_llm)
    body = {"error": {"message": "reasoning_effort 'xhigh' is not supported", "code": 400}}
    own_key = {"prompt_cache_key": OwnValue("k1")}
    mock_llm.enqueue({"json": body}, OK)
    with pytest.raises(LLMError, match="xhigh"):
        client.complete(MSGS, model="m", reasoning_effort="xhigh", extra_body=own_key)
    client.complete(MSGS, model="m", reasoning_effort="high")
    assert [r["json"]["reasoning_effort"] for r in mock_llm.requests] == ["xhigh", "high"]
    assert not caplog.records
    mock_llm.enqueue(err_json("reasoning_effort is not supported", 400), OK)
    client.complete(MSGS, model="m", reasoning_effort="high")
    assert "refused reasoning_effort" in caplog.text  # dropped, and said so


@pytest.mark.parametrize(
    ("backend", "sent"),
    [
        ({"reasoning_effort": "high"}, "high"),
        ({"extra_body": {"reasoning_effort": "low"}}, "low"),
        ({"extra_body": {"reasoning_effort": None}}, None),
        ({"extra_body": {"reasoning": {"effort": "low"}}}, None),
        ({"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}, None),
        ({"extra_body": {"thinking_budget": 500}}, None),
        ({"extra_body": {"google": {"thinking_config": {"thinking_budget": 1024}}}}, None),
        ({"extra_body": {"output_config": {"effort": "high"}}}, None),
        ({"extra_body": {"seed": 1, "provider": {"order": ["a"]}}}, "none"),
    ],
)
def test_the_callers_effort_beats_glosas_own(mock_llm, backend, sent):
    client, _ = make(mock_llm, backend=mock_llm.backend(**backend))
    assert _own(client, mock_llm, OK) == [sent]


def test_own_field_refused_in_a_stream(mock_llm):
    client, _ = make(mock_llm)
    body = {"prompt_cache_key": OwnValue("k1")}
    in_stream = {"sse": [{"error": {"message": "bad request", "code": 400}}]}
    one, two, three = ({"sse": sse_chunks(text)} for text in ("one", "two", "three"))
    mock_llm.enqueue(in_stream, one, in_stream, two, three)
    for text in ("one", "two", "three"):
        events = client.stream(MSGS, model="m", extra_body=body)
        assert "".join(e["text"] for e in events if e["type"] == "content") == text
    keys = [r["json"].get("prompt_cache_key") for r in mock_llm.requests]
    assert keys == ["k1", None, "k1", None, None]


def test_echoed_input_does_not_drop_fields(mock_llm):
    client, _ = make(mock_llm)
    echo = {
        "status": 422,
        "json": {
            "detail": [
                {
                    "loc": ["body", "messages", 0],
                    "msg": "bad message",
                    "input": "set the temperature to 5",
                }
            ]
        },
    }
    mock_llm.enqueue(echo)
    with pytest.raises(LLMError):
        client.complete(MSGS, model="m", temperature=0.2)
    assert len(mock_llm.requests) == 1


# --------------------------------------------------------------------------- redirects, caps, URLs


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirect_not_followed(mock_llm, status):
    client, _ = make(mock_llm)
    target = mock_llm.base_url + "/elsewhere/chat/completions"
    mock_llm.enqueue({"status": status, "headers": {"location": target}, "json": {}})
    mock_llm.default = lambda req: chat_response("should never be reached")
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert e.status_code == status and not e.retryable and not e.exhausted
    assert "redirect" in str(e) and "elsewhere" not in str(e)
    assert [r["path"] for r in mock_llm.requests] == ["/v1/chat/completions"]


def test_response_size_cap(mock_llm):
    limits = dataclasses.replace(DEFAULT_LIMITS, max_response_bytes=2000)
    client, _ = make(mock_llm, limits=limits)
    mock_llm.enqueue(chat_response("x" * 5000))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert "too large" in str(ei.value) and not ei.value.retryable
    assert len(mock_llm.requests) == 1
    # without a content-length the body is cut off while reading
    mock_llm.enqueue({"sse": sse_chunks("y" * 5000)})
    with pytest.raises(LLMError, match="too large"):
        client.complete(MSGS, model="m")
    mock_llm.enqueue(chat_response("small"))
    assert client.complete(MSGS, model="m").content == "small"


def test_tool_args_cap_non_stream(mock_llm):
    limits = dataclasses.replace(DEFAULT_LIMITS, max_tool_args_bytes=100)
    client, _ = make(mock_llm, limits=limits)
    mock_llm.enqueue(chat_response(None, tool_calls=[{"name": "f", "arguments": "a" * 500}]))
    with pytest.raises(LLMError, match="tool call too large"):
        client.complete(MSGS, model="m")


def test_base_url_with_query_string(mock_llm):
    b = mock_llm.backend()
    b["base_url"] = mock_llm.base_url + "?api-version=2024-06-01"
    client, _ = make(mock_llm, backend=b)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m")
    assert mock_llm.requests[0]["path"] == "/v1/chat/completions?api-version=2024-06-01"
    assert "api-version" not in repr(client)


def test_base_url_with_trailing_slash(mock_llm):
    b = mock_llm.backend()
    b["base_url"] = mock_llm.base_url + "/"
    client, _ = make(mock_llm, backend=b)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m")
    assert mock_llm.requests[0]["path"] == "/v1/chat/completions"


def test_unsafe_base_url_rejected():
    for url in ("ftp://host/v1", "file:///etc/passwd", "http://user:pw@host/v1"):
        with pytest.raises(ConfigError):
            LLMClient(Backend(base_url=url))


# --------------------------------------------------------------------------- headers and extra_body


def test_header_merge_order(mock_llm):
    b = mock_llm.backend(
        headers={
            "X-Custom": "backend",
            "X-Backend-Only": "b",
            "Authorization": "Bearer from-headers",
        }
    )
    client, _ = make(mock_llm, backend=b)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m", extra_headers={"x-custom": "call", "X-Call-Only": "c"})
    h = mock_llm.requests[0]["headers"]
    assert h["authorization"] == "Bearer from-headers"  # backend headers beat the key
    assert h["x-custom"] == "call"  # per-call headers beat backend headers
    assert h["x-backend-only"] == "b" and h["x-call-only"] == "c"


def test_per_call_header_overrides_authorization(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m", extra_headers={"Authorization": "Bearer per-call"})
    assert mock_llm.requests[0]["headers"]["authorization"] == "Bearer per-call"


def test_no_api_key_no_authorization(mock_llm):
    client, _ = make(mock_llm, backend={"base_url": mock_llm.base_url, "api_key": None})
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m")
    assert "authorization" not in mock_llm.requests[0]["headers"]


def test_bad_headers_rejected(mock_llm):
    client, _ = make(mock_llm)
    for bad in ({"X-A": "v\r\nInjected: 1"}, {"Bad Name": "v"}, {"X-A": "café"}, {"X-A": 1}):
        with pytest.raises(ConfigError):
            client.complete(MSGS, model="m", extra_headers=bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigError) as ei:
        LLMClient(Backend(base_url=mock_llm.base_url, api_key="sk-é-SECRET"))
    assert "SECRET" not in str(ei.value)
    assert mock_llm.requests == []


@pytest.mark.parametrize(
    "name", ["Content-Length", "transfer-encoding", "Connection", "Upgrade", "TE", "Keep-Alive"]
)
def test_framing_headers_rejected(mock_llm, name):
    # httpx keeps a caller's Content-Length even when the body differs, which
    # would desync the connection: framing and hop-by-hop headers are refused.
    with pytest.raises(ConfigError, match="managed"):
        LLMClient(Backend(base_url=mock_llm.base_url, headers=((name, "2"),)))
    client, _ = make(mock_llm)
    with pytest.raises(ConfigError, match="managed"):
        client.complete(MSGS, model="m", extra_headers={name: "2"})
    with pytest.raises(ConfigError, match="managed"):
        client.stream(MSGS, model="m", extra_headers={name: "2"})
    assert mock_llm.requests == []
    # an ordinary header with a similar name is still fine
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m", extra_headers={"X-Content-Length-Hint": "2"})
    assert mock_llm.requests[0]["headers"]["x-content-length-hint"] == "2"


@pytest.mark.parametrize(
    "key", ["model", "messages", "stream", "tools", "tool_choice", "stream_options", "n", "api_key"]
)
def test_reserved_extra_body_keys(mock_llm, key):
    client, _ = make(mock_llm)
    with pytest.raises(ConfigError):
        client.complete(MSGS, model="m", extra_body={key: "x"})
    with pytest.raises(ConfigError):
        client.stream(MSGS, model="m", extra_body={key: "x"})
    # a Backend built directly (bypassing from_value) is checked at call time too
    raw = LLMClient(Backend(base_url=mock_llm.base_url, extra_body={key: "x"}))
    with pytest.raises(ConfigError):
        raw.complete(MSGS, model="m")
    assert mock_llm.requests == []


def test_extra_body_merge_order(mock_llm):
    b = mock_llm.backend(extra_body={"seed": 1, "top_k": 5}, reasoning_effort="low")
    client, _ = make(mock_llm, backend=b)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(
        MSGS,
        model="m",
        temperature=0.1,
        extra_body={"seed": 2, "temperature": 0.9, "reasoning_effort": None},
    )
    body = mock_llm.requests[0]["json"]
    assert body["seed"] == 2 and body["top_k"] == 5
    assert body["temperature"] == 0.9  # extra_body merges last
    assert "reasoning_effort" not in body  # None removes the backend default


# --------------------------------------------------------------------------- usage


def test_usage_accumulation(mock_llm):
    client, _ = make(mock_llm)
    usage = Usage(keep_entries=True)
    mock_llm.enqueue(
        chat_response(
            "a",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        ),
        {"status": 503, "json": {}},  # failed attempts add nothing
        chat_response(
            "b",
            usage={
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
            model="other",
        ),
        {
            "sse": sse_chunks(
                "c", usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
            )
        },
    )
    client.complete(MSGS, model="m", usage=usage)
    client.complete(MSGS, model="m", usage=usage)
    h = client.stream(MSGS, model="m", usage=usage)
    list(h)
    d = usage.to_dict()
    assert d["prompt_tokens"] == 22 and d["completion_tokens"] == 6 and d["total_tokens"] == 28
    assert d["prompt_tokens_details"]["cached_tokens"] == 4
    assert d["completion_tokens_details"]["reasoning_tokens"] == 1
    assert usage.requests == 3
    assert [e["model"] for e in d["request_usage_entries"]] == ["mock-model", "other", "mock-model"]


def test_usage_not_added_on_failure_or_early_close(mock_llm):
    client, _ = make(mock_llm, max_retries=0)
    usage = Usage()
    mock_llm.enqueue(err_json("bad", 400))
    with pytest.raises(LLMError):
        client.complete(MSGS, model="m", usage=usage)
    mock_llm.enqueue({"sse": sse_chunks("a", "b", "c")})
    h = client.stream(MSGS, model="m", usage=usage)
    next(h)
    h.close()
    assert usage.requests == 0


# --------------------------------------------------------------------------- message replay


def test_message_keeps_extras_without_refusal_noise(mock_llm):
    client, _ = make(mock_llm)
    body = chat_response("answer", reasoning="why")["json"]
    msg = body["choices"][0]["message"]
    msg.update(
        {
            "refusal": None,
            "annotations": [],
            "reasoning_details": [{"type": "reasoning.text", "text": "why"}],
        }
    )
    mock_llm.enqueue({"status": 200, "json": body})
    r = client.complete(MSGS, model="m")
    assert r.message == {
        "role": "assistant",
        "content": "answer",
        "reasoning_content": "why",
        "reasoning_details": [{"type": "reasoning.text", "text": "why"}],
    }
    assert r.reasoning == "why"


def test_tool_call_result(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        chat_response(
            None, tool_calls=[{"id": "t1", "name": "get_page", "arguments": {"pages": "1"}}]
        )
    )
    r = client.complete(MSGS, model="m")
    assert r.finish_reason == "tool_calls" and r.content == ""
    assert r.tool_calls == [
        {
            "id": "t1",
            "type": "function",
            "function": {"name": "get_page", "arguments": '{"pages": "1"}'},
        }
    ]
    assert r.message["content"] is None and r.message["tool_calls"] == r.tool_calls


# --------------------------------------------------------------------------- streaming


def collect(h):
    return list(h)


def test_stream_events_and_result(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                "Hel",
                "lo",
                reasoning=["r1", "r2"],
                tool_calls=[{"id": "c9", "name": "f", "arguments": {"x": 1}}],
            )
        }
    )
    h = client.stream(MSGS, model="m")
    assert isinstance(h, StreamHandle)
    assert mock_llm.requests == []  # lazy: nothing sent before the first next()
    evs = collect(h)
    assert [e["type"] for e in evs] == [
        "reasoning",
        "reasoning",
        "content",
        "content",
        "tool_call_delta",
        "tool_call_delta",
    ]
    assert evs[4] == {
        "type": "tool_call_delta",
        "index": 0,
        "id": "c9",
        "name": "f",
        "arguments": '{"x"',
    }
    assert evs[5] == {
        "type": "tool_call_delta",
        "index": 0,
        "id": None,
        "name": None,
        "arguments": ": 1}",
    }
    r = h.result
    assert r is not None and r.content == "Hello" and r.reasoning == "r1r2"
    assert r.tool_calls[0]["function"] == {"name": "f", "arguments": '{"x": 1}'}
    assert r.finish_reason == "tool_calls" and r.usage["total_tokens"] == 15
    body = mock_llm.requests[0]["json"]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert mock_llm.requests[0]["headers"]["accept"] == "text/event-stream"
    assert list(h) == []  # exhausted
    h.close()


def test_stream_raw_sse_edge_cases(mock_llm):
    client, _ = make(mock_llm)

    def c(d, f=None):
        return json.dumps(
            {"model": "srv", "choices": [{"index": 0, "delta": d, "finish_reason": f}]}
        )

    raw = (
        ": keep-alive\r\n\r\n"
        "event: message\r\n"
        f"data: {c({'role': 'assistant', 'content': 'A'})}\r\n\r\n"
        "data: {broken json\r\n\r\n"
        'data: {"choices": [{"index": 0,\r\n'
        'data:  "delta": {"content": "B"}}]}\r\n\r\n'
        f"data: {c({}, 'stop')}\n\n"
        'data: {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}\r\r'
        "data: [DONE]\n\n"
    ).encode()
    mock_llm.enqueue({"raw": raw, "content_type": "text/event-stream"})
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["A", "B"]
    assert (
        h.result.content == "AB" and h.result.model == "srv" and h.result.usage["total_tokens"] == 3
    )


def test_stream_events_without_blank_line_separators(mock_llm):
    # a non-compliant server that never ends its events with a blank line
    client, _ = make(mock_llm)

    def c(d, f=None):
        return json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": f}]})

    raw = (
        f"data: {c({'content': 'one '})}\n"
        f"data: {c({'content': 'two'})}\n"
        "data: {garbage\n"
        f"data: {c({}, 'stop')}\n"
        "data: [DONE]\n"
    ).encode()
    mock_llm.enqueue({"raw": raw, "content_type": "text/event-stream"})
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["one ", "two"]
    assert h.result.content == "one two" and h.result.finish_reason == "stop"


def test_stream_without_done_but_with_finish(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": sse_chunks("ok"), "done": False})
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["ok"]
    assert h.result.finish_reason == "stop"


def test_stream_close_midway(mock_llm):
    client, _ = make(mock_llm)
    usage = Usage()
    pieces = [f"p{i} " for i in range(50)]
    mock_llm.enqueue({"sse": sse_chunks(*pieces), "chunk_delay": 0.01})
    h = client.stream(MSGS, model="m", usage=usage)
    first = next(h)
    assert first == {"type": "content", "text": "p0 "}
    h.close()
    assert h._response is None and h.result is None
    with pytest.raises(StopIteration):
        next(h)
    h.close()  # idempotent
    assert usage.requests == 0
    # the client stays usable
    mock_llm.enqueue(chat_response("after"))
    assert client.complete(MSGS, model="m").content == "after"


def test_stream_close_before_start_sends_nothing(mock_llm):
    client, _ = make(mock_llm)
    h = client.stream(MSGS, model="m")
    h.close()
    assert list(h) == [] and mock_llm.requests == []


def test_stream_context_manager(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": sse_chunks("a", "b")})
    with client.stream(MSGS, model="m") as h:
        assert next(h)["text"] == "a"
    assert h.result is None
    with pytest.raises(StopIteration):
        next(h)


def test_stream_close_from_another_thread(mock_llm):
    client, _ = make(mock_llm)
    # drop the role-only chunk so "first" arrives at once; the server then pauses 3 s per chunk
    mock_llm.enqueue({"sse": sse_chunks("first", "second", "third")[1:], "chunk_delay": 3.0})
    h = client.stream(MSGS, model="m")
    assert next(h)["text"] == "first"
    timer = threading.Timer(0.3, h.close)
    timer.start()
    t0 = time.perf_counter()
    rest = list(h)  # blocked in a read until close() aborts it
    elapsed = time.perf_counter() - t0
    timer.join()
    assert elapsed < 2.5, elapsed
    assert h.result is None
    assert all(e["text"] != "third" for e in rest)


def test_stream_retry_before_first_event(mock_llm):
    client, sleeps = make(mock_llm)
    error_chunk = {"error": {"message": "overloaded", "code": 503}}
    role_only = {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    mock_llm.enqueue(
        err_json("busy", 503),  # HTTP error before the stream starts
        {"sse": [error_chunk], "done": False},  # an error chunk before any event
        {"sse": [role_only], "done": False},  # truncated before any event
        {"sse": [], "done": True},  # [DONE] with no choices at all
        {"sse": sse_chunks("ok")},
    )
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["ok"]
    assert len(mock_llm.requests) == 5 and len(sleeps) == 4


def test_stream_read_timeout_before_first_event_is_retried(mock_llm):
    client, sleeps = make(mock_llm, backend=mock_llm.backend(timeout=0.4))
    role_only = sse_chunks("late")[:1]  # carries no event, then the server stalls
    mock_llm.enqueue({"sse": [*role_only, *sse_chunks("late")[1:]], "chunk_delay": 1.5})
    mock_llm.enqueue({"sse": sse_chunks("fast")})
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["fast"]
    assert len(mock_llm.requests) == 2 and len(sleeps) == 1


def test_stream_read_timeout_after_first_event_raises(mock_llm):
    client, sleeps = make(mock_llm, backend=mock_llm.backend(timeout=1.0))  # also for the first
    pieces = sse_chunks("a", "b")[1:]  # the first item is already a content event
    mock_llm.enqueue({"sse": pieces, "chunk_delay": 2.5})
    h = client.stream(MSGS, model="m")
    assert next(h)["text"] == "a"
    with pytest.raises(LLMError) as ei:
        next(h)
    e = ei.value
    assert "Timeout" in str(e) and e.retryable and not e.exhausted and e.status_code is None
    assert len(mock_llm.requests) == 1 and sleeps == []


def test_stream_no_retry_after_first_event(mock_llm):
    client, sleeps = make(mock_llm)
    content = sse_chunks("partial")[:2]  # role chunk + one content chunk
    mock_llm.enqueue(
        {"sse": [*content, {"error": {"message": "upstream died", "code": 502}}], "done": False}
    )
    mock_llm.default = lambda req: {"sse": sse_chunks("should not be fetched")}
    h = client.stream(MSGS, model="m")
    assert next(h) == {"type": "content", "text": "partial"}
    with pytest.raises(LLMError) as ei:
        next(h)
    e = ei.value
    assert e.status_code == 502 and e.retryable and not e.exhausted and not e.fatal
    assert "upstream died" in str(e)
    assert len(mock_llm.requests) == 1 and sleeps == []
    with pytest.raises(StopIteration):
        next(h)
    assert h.result is None


def test_stream_truncated_after_first_event_raises(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": sse_chunks("partial")[:2], "done": False})
    h = client.stream(MSGS, model="m")
    assert next(h)["text"] == "partial"
    with pytest.raises(LLMError, match="ended early"):
        next(h)
    assert len(mock_llm.requests) == 1


def test_stream_non_retryable_error_chunk(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": [{"error": {"message": "bad", "code": 400}}], "done": False})
    h = client.stream(MSGS, model="m")
    with pytest.raises(LLMError) as ei:
        next(h)
    assert ei.value.status_code == 400 and len(mock_llm.requests) == 1


def test_stream_exhaustion(mock_llm):
    client, sleeps = make(mock_llm, lane="chat")
    mock_llm.default = lambda req: {"sse": [], "done": True}
    h = client.stream(MSGS, model="m")
    with pytest.raises(LLMError) as ei:
        next(h)
    assert ei.value.exhausted and ei.value.fatal and len(mock_llm.requests) == 4


def test_stream_line_cap(mock_llm):
    limits = dataclasses.replace(DEFAULT_LIMITS, max_sse_line_bytes=1024)
    client, _ = make(mock_llm, limits=limits)
    mock_llm.enqueue({"sse": sse_chunks("z" * 4000)})
    h = client.stream(MSGS, model="m")
    with pytest.raises(LLMError, match="SSE line too long") as ei:
        list(h)
    assert not ei.value.retryable and len(mock_llm.requests) == 1


def test_stream_text_cap(mock_llm):
    limits = dataclasses.replace(DEFAULT_LIMITS, max_response_bytes=100)
    client, _ = make(mock_llm, limits=limits)
    mock_llm.enqueue({"sse": sse_chunks(*["0123456789"] * 20)})
    h = client.stream(MSGS, model="m")
    with pytest.raises(LLMError, match="too large"):
        list(h)


def test_stream_tool_args_cap(mock_llm):
    limits = dataclasses.replace(DEFAULT_LIMITS, max_tool_args_bytes=50)
    client, _ = make(mock_llm, limits=limits)
    mock_llm.enqueue({"sse": sse_chunks(tool_calls=[{"name": "f", "arguments": "q" * 200}])})
    with pytest.raises(LLMError, match="tool call too large"):
        list(client.stream(MSGS, model="m"))


def test_stream_server_ignores_stream_flag(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        chat_response(
            "whole reply", reasoning="r", tool_calls=[{"id": "a", "name": "f", "arguments": "{}"}]
        )
    )
    h = client.stream(MSGS, model="m")
    evs = list(h)
    assert evs == [
        {"type": "reasoning", "text": "r"},
        {"type": "content", "text": "whole reply"},
        {"type": "tool_call_delta", "index": 0, "id": "a", "name": "f", "arguments": "{}"},
    ]
    assert h.result.content == "whole reply"


def test_complete_accepts_sse_reply(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": sse_chunks("str", "eamed")})
    assert client.complete(MSGS, model="m").content == "streamed"


def test_stream_redirect_and_auth_errors(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue(
        {"status": 302, "headers": {"location": "http://example.invalid/"}, "json": {}}
    )
    with pytest.raises(LLMError) as ei:
        next(client.stream(MSGS, model="m"))
    assert ei.value.status_code == 302
    mock_llm.enqueue(err_json("bad key", 401))
    with pytest.raises(LLMError) as ei:
        next(client.stream(MSGS, model="m"))
    assert ei.value.fatal and len(mock_llm.requests) == 2


# --------------------------------------------------------------------------- secrets


def test_secrets_never_leak(mock_llm, caplog):
    caplog.set_level(logging.DEBUG)
    b = mock_llm.backend(headers={"X-Org-Token": "org-token-SECRET-123"})
    client, _ = make(mock_llm, backend=b, max_retries=1)
    echo = f"Incorrect API key provided: {SECRET}. Header org-token-SECRET-123. Per-call per-call-SECRET-456."
    mock_llm.enqueue(err_json(echo, 401))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m", extra_headers={"X-Per-Call": "per-call-SECRET-456"})
    e = ei.value
    assert e.fatal and "Incorrect API key" in str(e)
    mock_llm.default = lambda req: err_json(f"still failing for {SECRET}", 503)
    with pytest.raises(LLMError) as ei2:
        client.complete(MSGS, model="m")
    mock_llm.default = None
    mock_llm.enqueue(
        {"sse": [{"error": {"message": f"stream error {SECRET}", "code": 400}}], "done": False}
    )
    with pytest.raises(LLMError) as ei3:
        list(client.stream(MSGS, model="m"))
    blobs = [
        str(e),
        repr(e),
        str(ei2.value),
        repr(ei2.value),
        str(ei3.value),
        repr(client),
        str(client),
        repr(e.args),
    ]
    blobs.append(caplog.text)
    blobs.extend(str(r.args) for r in caplog.records)
    for blob in blobs:
        assert SECRET not in blob
        assert "org-token-SECRET-123" not in blob
        assert "per-call-SECRET-456" not in blob
    assert "***" in str(e)


@pytest.mark.parametrize("pad", [270, 285, 290, 295, 299, 310])
def test_key_straddling_the_clip_is_fully_redacted(mock_llm, pad):
    # the 300-char clip happens after redaction, so no key prefix survives it
    client, _ = make(mock_llm, max_retries=0)
    mock_llm.enqueue(err_json("x" * pad + f" key {SECRET} rejected", 401))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    msg = str(ei.value)
    detail = msg.split("): ", 1)[1]
    assert len(detail) <= 300
    assert "sk-test" not in msg and "SECRET" not in msg
    mock_llm.enqueue(
        {"sse": [{"error": {"message": "y" * pad + f" {SECRET}", "code": 400}}], "done": False}
    )
    with pytest.raises(LLMError) as ei:
        list(client.stream(MSGS, model="m"))
    assert "sk-test" not in str(ei.value)


def test_query_string_secret_redacted(mock_llm, caplog):
    caplog.set_level(logging.DEBUG, logger="glosa")
    qkey = "sk-query-SECRET-789"
    b = mock_llm.backend()
    b["base_url"] = f"{mock_llm.base_url}?api-version=2024-06-01&api-key={qkey}"
    client, _ = make(mock_llm, backend=b)
    mock_llm.enqueue(err_json(f"key {qkey} rejected (api-key={qkey})", 401))
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert mock_llm.requests[0]["path"].endswith(f"api-key={qkey}")  # still sent
    for blob in (str(e), repr(e), repr(client), str(client), caplog.text):
        assert qkey not in blob and SECRET not in blob
    assert "rejected" in str(e) and e.fatal


def test_secret_not_in_repr_of_handle_and_backend(mock_llm):
    client, _ = make(mock_llm)
    h = client.stream(MSGS, model="m")
    assert SECRET not in repr(h) and SECRET not in repr(h._call)
    assert SECRET not in repr(client._backend)
    h.close()


# --------------------------------------------------------------------------- concurrency and imports


def test_thread_safety_shared_client(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.default = lambda req: chat_response(req["json"]["messages"][0]["content"])
    usage = Usage()
    created = []
    orig = client._http

    def spy():
        c = orig()
        created.append(id(c))
        return c

    client._http = spy  # type: ignore[method-assign]
    results: list[str] = []
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(5):
                r = client.complete(
                    [{"role": "user", "content": f"{n}-{i}"}], model="m", usage=usage
                )
                results.append(r.content)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(results) == sorted(f"{n}-{i}" for n in range(8) for i in range(5))
    assert usage.requests == 40 and len(set(created)) == 1
    client.close()


def test_close_racing_a_send_resends_on_a_fresh_pool(mock_llm):
    from glosa.llm import http as http_mod

    client, sleeps = make(mock_llm)
    orig = client._http
    races = {"left": 1}

    def racing():
        pool = orig()
        if races["left"] > 0:
            races["left"] -= 1
            client.close()  # another thread closes the pool before the send
        return pool

    client._http = racing  # type: ignore[method-assign]
    mock_llm.default = lambda req: chat_response("ok")
    assert client.complete(MSGS, model="m").content == "ok"
    assert len(mock_llm.requests) == 1 and sleeps == []  # nothing went out twice, no backoff
    h = client.stream(MSGS, model="m")
    races["left"] = 1
    mock_llm.default = lambda req: {"sse": sse_chunks("s")}
    assert [e["text"] for e in h] == ["s"]
    # a pool that keeps getting closed ends in an LLMError, never a raw RuntimeError
    races["left"] = 10**6
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert "client closed" in str(ei.value) and not ei.value.retryable
    assert races["left"] == 10**6 - (http_mod.MAX_REOPEN + 1)


def test_import_glosa_llm_is_httpx_free():
    code = (
        "import sys, glosa, glosa.llm\n"
        "from glosa.llm import ChatResult, Usage, parse_json, parse_json_object\n"
        "assert 'httpx' not in sys.modules, 'httpx imported eagerly'\n"
        "from glosa.llm import LLMClient\n"
        "c = LLMClient({'base_url': 'http://127.0.0.1:9/v1'})\n"
        "assert 'httpx' not in sys.modules, 'httpx imported by the client constructor'\n"
        "c._http()\n"
        "assert 'httpx' in sys.modules\n"
        "c.close()\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_lazy_attribute_errors():
    import glosa.llm as llm

    with pytest.raises(AttributeError):
        llm.DoesNotExist
    assert "LLMClient" in dir(llm)


def test_retry_cap_bounds_backoff(mock_llm):
    client, sleeps = make(mock_llm, max_retries=5, retry_cap=0.01)
    mock_llm.default = lambda req: err_json("busy", 503)
    with pytest.raises(LLMError):
        client.complete(MSGS, model="m")
    assert len(sleeps) == 5 and all(0 < s <= 0.01 for s in sleeps)


def test_real_sleep_with_tiny_cap(mock_llm):
    # the default sleep (time.sleep) with a tiny cap keeps tests fast
    client = LLMClient(Backend.from_value(mock_llm.backend()), retry_cap=0.001)
    mock_llm.enqueue(err_json("busy", 502), chat_response("ok"))
    assert client.complete(MSGS, model="m").content == "ok"


def test_after_fork_child_drops_pool(mock_llm):
    from glosa.llm import http as http_mod

    client, _ = make(mock_llm)
    mock_llm.enqueue(chat_response("ok"))
    client.complete(MSGS, model="m")
    pool = client._http_client
    old_lock = client._lock
    assert pool is not None
    http_mod._after_fork_in_child()
    assert client._http_client is None and client._lock is not old_lock
    pool.close()  # (in a real child the parent's sockets are left alone)
    mock_llm.enqueue(chat_response("again"))
    assert client.complete(MSGS, model="m").content == "again"


def test_refused_reasoning_message_field(mock_llm):
    client, _ = make(mock_llm)
    history = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "a",
            "reasoning": "trace",
            "reasoning_details": [{"t": 1}],
        },
        {"role": "user", "content": "q2"},
    ]
    refusal = {
        "status": 400,
        "json": {
            "error": {
                "message": "Additional properties are not allowed ('reasoning' was unexpected) - 'messages.1'"
            }
        },
    }
    mock_llm.enqueue(refusal, chat_response("ok"))
    client.complete(history, model="m")
    sent = mock_llm.requests[1]["json"]["messages"][1]
    assert "reasoning" not in sent and sent["reasoning_details"] == [{"t": 1}]


def test_leftover_generator_closed_after_cross_thread_close(mock_llm):
    client, _ = make(mock_llm)
    mock_llm.enqueue({"sse": sse_chunks("a", "b", "c")})
    h = client.stream(MSGS, model="m")
    assert next(h)["text"] == "a"
    # simulate a close() that landed while another thread was inside next()
    h._running = True
    h.close()
    h._running = False
    assert h._gen is not None  # left for the running thread
    with pytest.raises(StopIteration):
        next(h)
    assert h._gen is None and h._response is None and h._call.body is None


# --------------------------------------------------------------------------- wire level: a raw server


class RawServer:
    """A raw-socket HTTP/1.1 server on 127.0.0.1 for wire-level tests.

    Connection ``i`` gets ``replies[min(i, len(replies) - 1)]``: a callable
    ``reply(conn, stop)`` that writes the whole response itself (it may pause
    between writes, and gives up once ``stop`` is set). The connection is
    closed after it returns.
    """

    def __init__(self, *replies):
        self.replies = replies
        self.requests = 0
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.05)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def backend(self, **extra):
        port = self._sock.getsockname()[1]
        return Backend.from_value(
            {"base_url": f"http://127.0.0.1:{port}/v1", "api_key": SECRET, **extra}
        )

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            try:
                conn.settimeout(10)
                with conn.makefile("rb") as f:
                    f.readline()
                    length = 0
                    while True:
                        line = f.readline()
                        if line in (b"\r\n", b"\n", b""):
                            break
                        name, _, value = line.decode("latin-1").partition(":")
                        if name.strip().lower() == "content-length":
                            length = int(value)
                    f.read(length)
                with self._lock:
                    i = self.requests
                    self.requests += 1
                self.replies[min(i, len(self.replies) - 1)](conn, self.stop)
            except OSError:
                pass  # the client hung up

    def close(self):
        self.stop.set()
        self._sock.close()
        self._thread.join(2)


@pytest.fixture
def raw_server():
    servers = []

    def start(*replies):
        srv = RawServer(*replies)
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        srv.close()


def _head(status, headers):
    lines = "".join(f"{k}: {v}\r\n" for k, v in headers)
    return f"HTTP/1.1 {status}\r\n{lines}\r\n".encode()


def reply(
    body,
    *,
    status="200 OK",
    ctype="application/json",
    encoding=None,
    length=True,
    parts=None,
    pause=0.05,
):
    """A whole response; ``parts`` splits the body (``pause`` seconds apart)."""

    def send(conn, stop):
        headers = [("Content-Type", ctype), ("Connection", "close")]
        if encoding is not None:
            headers.append(("Content-Encoding", encoding))
        if length:
            headers.append(("Content-Length", str(len(body))))
        conn.sendall(_head(status, headers))
        for i, part in enumerate(parts if parts is not None else [body]):
            if i and stop.wait(pause):
                return
            conn.sendall(part)

    return send


def trickle(body, every, *, status="200 OK"):
    """A body sent one byte every ``every`` seconds (each read well within the read timeout)."""

    def send(conn, stop):
        headers = [("Content-Type", "application/json"), ("Content-Length", str(len(body)))]
        conn.sendall(_head(status, [*headers, ("Connection", "close")]))
        for i in range(len(body)):
            if stop.wait(every):
                return
            conn.sendall(body[i : i + 1])

    return send


def keepalive(prefix=b"", every=0.1):
    """An SSE stream that sends ``prefix``, then keep-alive comments forever."""

    def send(conn, stop):
        conn.sendall(
            _head("200 OK", [("Content-Type", "text/event-stream"), ("Connection", "close")])
        )
        conn.sendall(prefix)
        while not stop.wait(every):
            conn.sendall(b": keep-alive\n\n")

    return send


def sse_bytes(chunks, done=True):
    out = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
    return out + (b"data: [DONE]\n\n" if done else b"")


def raw_deflate(data):
    co = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return co.compress(data) + co.flush()


@functools.cache
def gzip_bomb(mib=64):
    """About 64 KB of gzip that inflates to ``mib`` MiB of zeros."""
    co = zlib.compressobj(9, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    zeros = b"\0" * (1 << 20)
    return b"".join([co.compress(zeros) for _ in range(mib)] + [co.flush()])


CHAT_BODY = json.dumps(chat_response("hello")["json"]).encode()


def raw_client(srv, *, max_retries=0, limits=DEFAULT_LIMITS, **backend):
    sleeps = Sleeps()
    return LLMClient(
        srv.backend(**backend), max_retries=max_retries, sleep=sleeps, limits=limits
    ), sleeps


# --------------------------------------------------------------------------- content encodings


@pytest.mark.parametrize(
    "encoding, encode",
    [
        pytest.param(None, bytes, id="none"),
        pytest.param("identity", bytes, id="identity"),
        pytest.param("gzip", gzip.compress, id="gzip"),
        pytest.param("x-gzip", gzip.compress, id="x-gzip"),
        pytest.param("GZip", gzip.compress, id="gzip-case"),
        pytest.param("identity, gzip", gzip.compress, id="identity-gzip"),
        pytest.param("deflate", zlib.compress, id="deflate-zlib"),
        pytest.param("deflate", raw_deflate, id="deflate-raw"),
    ],
)
def test_supported_encodings_are_decoded(raw_server, encoding, encode):
    srv = raw_server(reply(encode(CHAT_BODY), encoding=encoding))
    client, _ = raw_client(srv)
    assert client.complete(MSGS, model="m").content == "hello"


@pytest.mark.parametrize("encode", [zlib.compress, raw_deflate], ids=["zlib", "raw"])
def test_deflate_header_split_across_reads(raw_server, encode):
    # the zlib-or-raw decision waits for two bytes, even when one arrives alone
    data = encode(CHAT_BODY)
    srv = raw_server(reply(data, encoding="deflate", parts=[data[:1], data[1:]]))
    client, _ = raw_client(srv)
    assert client.complete(MSGS, model="m").content == "hello"


def test_gzip_decoding_across_many_full_steps(raw_server):
    text = "a" * (3 * DECODE_STEP + 17)  # decodes in full steps: exercises the drain loop
    body = json.dumps(chat_response(text)["json"]).encode()
    srv = raw_server(reply(gzip.compress(body), encoding="gzip"))
    client, _ = raw_client(srv)
    assert client.complete(MSGS, model="m").content == text


def test_gzip_streams_and_json_instead_of_sse(raw_server):
    sse = gzip.compress(sse_bytes(sse_chunks("Hel", "lo")))
    srv = raw_server(
        reply(sse, ctype="text/event-stream", encoding="gzip", length=False),
        reply(gzip.compress(CHAT_BODY), encoding="gzip"),  # stream=true ignored
        reply(sse, ctype="text/event-stream", encoding="gzip", length=False),
    )
    client, _ = raw_client(srv)
    h = client.stream(MSGS, model="m")
    assert [e["text"] for e in h] == ["Hel", "lo"] and h.result.content == "Hello"
    assert [e["text"] for e in client.stream(MSGS, model="m")] == ["hello"]
    assert client.complete(MSGS, model="m").content == "Hello"


def test_gzip_error_body_is_decoded(raw_server):
    err = json.dumps({"error": {"message": "model overloaded"}}).encode()
    srv = raw_server(reply(gzip.compress(err), status="400 Bad Request", encoding="gzip"))
    client, _ = raw_client(srv)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.status_code == 400 and "model overloaded" in str(ei.value)


@pytest.mark.parametrize(
    "encoding", ["gzip, gzip", "deflate, gzip", "br", "zstd", "compress", "gzip, br", "x-custom"]
)
def test_unsupported_encodings_are_refused(raw_server, encoding):
    srv = raw_server(reply(gzip.compress(CHAT_BODY), encoding=encoding))
    client, sleeps = raw_client(srv, max_retries=3)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    e = ei.value
    assert "unsupported response encoding" in str(e) and "is not supported" in str(e)
    assert not e.retryable and srv.requests == 1 and sleeps == []
    with pytest.raises(LLMError, match="unsupported response encoding"):
        list(client.stream(MSGS, model="m"))


def test_unsupported_encoding_on_an_error_body_keeps_the_status(raw_server):
    srv = raw_server(reply(gzip_bomb(), status="503 Service Unavailable", encoding="gzip, gzip"))
    client, _ = raw_client(srv)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.status_code == 503 and ei.value.retryable


def test_corrupt_gzip_is_refused(raw_server):
    srv = raw_server(reply(b"\x1f\x8b\x08\x00" + b"not really gzip" * 10, encoding="gzip"))
    client, sleeps = raw_client(srv, max_retries=2)
    with pytest.raises(LLMError, match="gzip body is corrupt") as ei:
        client.complete(MSGS, model="m")
    assert not ei.value.retryable and srv.requests == 1


def test_gzip_bomb_is_refused_within_the_cap(raw_server):
    # ~64 KB on the wire inflating to 64 MiB: httpx would inflate a whole wire
    # chunk at once; the bounded decoder stops one step past the cap.
    limits = dataclasses.replace(
        DEFAULT_LIMITS, max_response_bytes=1 << 20, max_sse_line_bytes=64 << 10
    )
    bomb = gzip_bomb()
    srv = raw_server(
        reply(bomb, encoding="gzip"),
        reply(bomb, encoding="gzip", status="400 Bad Request"),
        reply(bomb, ctype="text/event-stream", encoding="gzip", length=False),
    )
    client, _ = raw_client(srv, limits=limits)
    peaks = []
    gc.collect()
    tracemalloc.start()
    try:
        with pytest.raises(LLMError, match="response too large"):
            client.complete(MSGS, model="m")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.reset_peak()
        with pytest.raises(LLMError, match="HTTP 400"):
            client.complete(MSGS, model="m")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.reset_peak()
        with pytest.raises(LLMError, match="SSE line too long"):
            list(client.stream(MSGS, model="m"))
        peaks.append(tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()
    assert peaks[0] < 6 << 20 and peaks[1] < 3 << 20 and peaks[2] < 3 << 20, peaks


@pytest.mark.parametrize("length", [True, False], ids=["content-length", "close-delimited"])
def test_compressed_wire_bytes_are_bounded(raw_server, length):
    # empty stored blocks decode to nothing however many arrive: the wire is capped too
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    flood = header + b"\x00\x00\x00\xff\xff" * 60_000  # 300 KB of nothing
    limits = dataclasses.replace(DEFAULT_LIMITS, max_response_bytes=64 << 10)
    srv = raw_server(reply(flood, encoding="gzip", length=length))
    client, _ = raw_client(srv, limits=limits)
    with pytest.raises(LLMError, match="response too large") as ei:
        client.complete(MSGS, model="m")
    assert not ei.value.retryable


@pytest.mark.parametrize(
    "coding, encode",
    [
        ("gzip", gzip.compress),
        ("x-gzip", gzip.compress),
        ("deflate", zlib.compress),
        ("deflate", raw_deflate),
    ],
    ids=["gzip", "x-gzip", "deflate-zlib", "deflate-raw"],
)
def test_inflater_steps_and_byte_by_byte(coding, encode):
    data = json.dumps({"k": list(range(40_000))}).encode() + bytes(range(256)) * 1000
    pieces = list(_Inflater(coding).feed(encode(data)))
    assert b"".join(pieces) == data and max(map(len, pieces)) <= DECODE_STEP
    small = encode(data[:3000])
    inflater = _Inflater(coding)
    out = b"".join(p for i in range(len(small)) for p in inflater.feed(small[i : i + 1]))
    assert out == data[:3000]
    # bytes after the end of the compressed stream are ignored (as httpx does)
    assert b"".join(_Inflater(coding).feed(small + b"trailing junk")) == data[:3000]


def test_inflater_is_lazy_on_a_bomb():
    gen = _Inflater("gzip").feed(gzip_bomb())
    assert [len(next(gen)) for _ in range(3)] == [DECODE_STEP] * 3
    gen.close()


def test_inflater_for_response_headers():
    def of(*values):
        resp = httpx.Response(200, headers=[("Content-Encoding", v) for v in values])
        return _Inflater.for_response(resp)

    assert of() is None and of("identity") is None and of("identity", " ") is None
    assert isinstance(of("gzip"), _Inflater) and isinstance(of("identity", "deflate"), _Inflater)
    for bad in (("gzip", "gzip"), ("gzip, deflate",), ("br",), ("zstd",)):
        with pytest.raises(ResponseError, match="not supported") as ei:
            of(*bad)
        assert not ei.value.retryable
    with pytest.raises(ResponseError, match="corrupt"):
        list(_Inflater("deflate").feed(b"\xff\xff\xff\xff"))


# --------------------------------------------------------------------------- total_timeout


def test_trickled_body_hits_total_timeout(raw_server):
    # one byte every 0.1 s never trips the 1 s read timeout; the deadline stops it
    srv = raw_server(trickle(CHAT_BODY, 0.1))
    client, _ = raw_client(srv, timeout=1.0, total_timeout=0.6)
    t0 = time.perf_counter()
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    elapsed = time.perf_counter() - t0
    e = ei.value
    assert "timeout" in str(e) and "request exceeded total_timeout (0.6 s)" in str(e)
    assert e.retryable and e.status_code is None and 0.5 < elapsed < 3.0, elapsed


def test_total_timeout_goes_through_the_retry_ladder(raw_server):
    srv = raw_server(trickle(CHAT_BODY, 0.1), reply(CHAT_BODY))
    client, sleeps = raw_client(srv, max_retries=2, timeout=1.0, total_timeout=0.5)
    assert client.complete(MSGS, model="m").content == "hello"
    assert srv.requests == 2 and len(sleeps) == 1


def test_trickled_error_body_stops_at_the_deadline(raw_server):
    err = json.dumps({"error": {"message": "x" * 300}}).encode()
    srv = raw_server(trickle(err, 0.1, status="503 Service Unavailable"))
    client, _ = raw_client(srv, timeout=1.0, total_timeout=0.5)
    t0 = time.perf_counter()
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS, model="m")
    assert ei.value.status_code == 503 and time.perf_counter() - t0 < 3.0


def test_keepalive_flood_before_the_first_event_is_retried(raw_server):
    srv = raw_server(keepalive(), keepalive())
    client, sleeps = raw_client(srv, max_retries=1, timeout=1.0, total_timeout=0.5)
    t0 = time.perf_counter()
    with pytest.raises(LLMError) as ei:
        list(client.stream(MSGS, model="m"))
    e = ei.value
    assert "total_timeout" in str(e) and e.retryable and e.exhausted
    assert srv.requests == 2 and len(sleeps) == 1 and time.perf_counter() - t0 < 4.0


def test_keepalive_flood_after_the_first_event_raises(raw_server):
    first = sse_bytes(sse_chunks("first")[1:2], done=False)  # one content chunk
    srv = raw_server(keepalive(first))
    client, sleeps = raw_client(srv, max_retries=3, timeout=1.0, total_timeout=0.6)
    h = client.stream(MSGS, model="m")
    assert next(h)["text"] == "first"
    with pytest.raises(LLMError) as ei:
        next(h)
    e = ei.value
    assert "total_timeout" in str(e) and e.retryable and not e.exhausted
    assert srv.requests == 1 and sleeps == [] and h.result is None


def test_keepalive_flood_on_complete(raw_server):
    srv = raw_server(keepalive())
    client, _ = raw_client(srv, timeout=1.0, total_timeout=0.5)
    with pytest.raises(LLMError, match="total_timeout"):
        client.complete(MSGS, model="m")


def test_time_between_next_calls_does_not_count(raw_server):
    # the deadline covers waiting on the server, not the caller's own pace
    parts = [sse_bytes([c], done=False) for c in sse_chunks("a", "b", "c")[1:]]
    parts.append(b"data: [DONE]\n\n")
    srv = raw_server(reply(b"", ctype="text/event-stream", length=False, parts=parts))
    client, _ = raw_client(srv, timeout=1.0, total_timeout=0.5)
    texts = []
    for ev in client.stream(MSGS, model="m"):
        texts.append(ev["text"])
        time.sleep(0.3)
    assert texts == ["a", "b", "c"]


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "5"])
def test_total_timeout_is_validated_by_the_client(bad):
    with pytest.raises(ConfigError, match="total_timeout"):
        LLMClient(Backend(base_url="http://127.0.0.1:9/v1", total_timeout=bad))


def test_read_timeout_never_exceeds_total_timeout():
    short = LLMClient(Backend(base_url="http://127.0.0.1:9/v1", timeout=300, total_timeout=20))
    plain = LLMClient(Backend(base_url="http://127.0.0.1:9/v1", timeout=5))
    assert short._http().timeout.read == 20 and plain._http().timeout.read == 5
    short.close()
    plain.close()


# --------------------------------------------------------------------------- reference cycles


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="Python 3.10's contextlib keeps a reference cycle when a generator is closed inside a "
    "@contextmanager block (httpx's Response.iter_raw), so a streamed response is freed at the next "
    "cyclic garbage collection instead; 3.11+ break the cycle",
)
def test_responses_are_freed_without_a_cyclic_gc(mock_llm):
    # httpx links Response -> BoundSyncStream -> Response; left alone, the cycle
    # pins the request body (the whole transcript) until a cyclic collection.
    client, _ = make(mock_llm)
    mock_llm.default = lambda req: chat_response("ok")
    client.complete(MSGS, model="m")  # build the pool first
    pool = client._http()
    send = pool.send
    refs = []

    def spy(request, **kw):
        resp = send(request, **kw)
        refs.append(weakref.ref(resp))
        return resp

    pool.send = spy  # type: ignore[method-assign]

    def failing():
        mock_llm.enqueue(err_json("bad", 400))
        try:
            client.complete(MSGS, model="m")
        except LLMError:
            pass

    gc.collect()
    gc.disable()
    try:
        assert client.complete_text("q", model="m") == "ok"
        failing()
        mock_llm.enqueue({"sse": sse_chunks("s")})
        assert [e["text"] for e in client.stream(MSGS, model="m")] == ["s"]
        mock_llm.enqueue({"sse": sse_chunks("a", "b")})
        h = client.stream(MSGS, model="m")
        next(h)
        h.close()
        assert len(refs) == 4
        assert [i for i, ref in enumerate(refs) if ref() is not None] == []
    finally:
        gc.enable()
