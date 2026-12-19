"""Unit tests for glosa.llm.retry (the pure retry policy)."""

from __future__ import annotations

import json

import httpx
import pytest

from glosa.llm import retry


def test_lane_constants():
    assert retry.LANES["index"] == (9, 30.0)
    assert retry.LANES["chat"] == (3, 8.0)
    assert retry.RETRY_STATUS == {408, 409, 429}


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "2"}, 2.0),
        ({"Retry-After": "0.5"}, 0.5),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({"retry-after": "60"}, 60.0),
        ({"retry-after": "61"}, None),
        ({"retry-after": "0"}, None),
        ({"retry-after": "-3"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, None),
        # an unparsable ms value falls through to retry-after
        ({"retry-after-ms": "soon", "retry-after": "3"}, 3.0),
        # a present but out-of-range ms value disables the hint (reference behaviour)
        ({"retry-after-ms": "120000", "retry-after": "5"}, None),
        ({}, None),
        (None, None),
    ],
)
def test_retry_after(headers, expected):
    assert retry.retry_after(headers) == expected


def test_retry_after_httpx_headers():
    assert retry.retry_after(httpx.Headers({"Retry-After-Ms": "100"})) == 0.1


def test_delay_uses_hint_then_jitter():
    assert retry.delay(5, {"retry-after": "7"}, 1.0) == 7.0  # the hint is honoured above the cap
    for attempt in range(8):
        for _ in range(50):
            d = retry.delay(attempt, None, 8.0)
            base = min(8.0, 2.0**attempt)
            assert 0.5 * base <= d <= base
    assert retry.delay(10_000, None, 30.0) <= 30.0  # no overflow
    assert retry.delay(3, None, 0.0) == 0.0


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (408, None, True),
        (409, None, True),
        (429, None, True),
        (500, None, True),
        (502, None, True),
        (503, None, True),
        (504, None, True),
        (599, None, True),
        (400, None, False),
        (401, None, False),
        (403, None, False),
        (404, None, False),
        (422, None, False),
        (413, None, False),
        (418, None, False),
        (307, None, False),
        (301, {"x-should-retry": "true"}, False),
        (418, {"x-should-retry": "true"}, True),
        (413, {"X-Should-Retry": "TRUE"}, True),
        (503, {"x-should-retry": "false"}, False),
        (429, {"x-should-retry": "false"}, False),
        (400, {"x-should-retry": "true"}, False),  # hard no-retry statuses stay fatal
        (401, {"x-should-retry": "true"}, False),
        (503, {"x-should-retry": "maybe"}, True),
        (None, None, True),  # an error without a status (in-body / in-stream)
    ],
)
def test_status_retryable(status, headers, expected):
    assert retry.status_retryable(status, headers) is expected


def test_exception_retryable():
    req = httpx.Request("POST", "http://x/v1/chat/completions")
    assert retry.exception_retryable(httpx.ConnectError("boom", request=req))
    assert retry.exception_retryable(httpx.ReadTimeout("slow", request=req))
    assert retry.exception_retryable(httpx.RemoteProtocolError("dropped", request=req))
    assert not retry.exception_retryable(httpx.LocalProtocolError("bad header"))
    assert not retry.exception_retryable(httpx.UnsupportedProtocol("ftp"))
    assert not retry.exception_retryable(ValueError("x"))
    # walks the cause chain
    try:
        try:
            raise httpx.ReadError("reset", request=req)
        except httpx.ReadError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert retry.exception_retryable(outer)


def test_clean_text():
    assert retry.clean_text("a\x00b\x1b[31mc\u202e\u2028d   e\n\tf") == "a b [31mc d e f"
    long = "x" * 1000
    out = retry.clean_text(long)
    assert len(out) == 300 and out.endswith("...")
    assert retry.clean_text("short", 300) == "short"


def test_error_detail_openai_shape():
    body = json.dumps(
        {
            "error": {
                "message": "Unsupported parameter: 'temperature' is not supported with this model.",
                "type": "invalid_request_error",
                "param": "temperature",
                "code": "unsupported_parameter",
            }
        }
    ).encode()
    message, hint = retry.error_detail(body, "Bad Request")
    assert message.startswith("Unsupported parameter")
    assert "temperature" in hint and "unsupported_parameter" in hint


def test_error_detail_variants():
    assert retry.error_detail(b'{"error": "plain string"}', "")[0] == "plain string"
    assert retry.error_detail(b'{"message": "top level"}', "")[0] == "top level"
    assert retry.error_detail(b'{"detail": "fastapi"}', "")[0] == "fastapi"
    msg, _ = retry.error_detail(
        b'{"detail": [{"loc": ["body", "top_p"], "msg": "must be <= 1", "input": 5}]}', ""
    )
    assert msg == "body.top_p: must be <= 1"
    assert retry.error_detail(b"<html>nginx</html>", "Bad Gateway")[0] == "Bad Gateway"
    assert retry.error_detail(b"", "Service Unavailable")[0] == "Service Unavailable"
    assert retry.error_detail(b"\xff\xfe garbage", "")[0] == ""
    # control-stripped, and kept wide (the client redacts, then clips to 300)
    long = json.dumps({"error": {"message": "x\x07" * 400}}).encode()
    msg, _ = retry.error_detail(long, "")
    assert 300 < len(msg) <= retry.DETAIL_CHARS and "\x07" not in msg
    huge = json.dumps({"error": {"message": "y" * 10_000}}).encode()
    assert len(retry.error_detail(huge, "")[0]) == retry.DETAIL_CHARS
    assert len(retry.error_info({"message": "z" * 10_000})[0]) == retry.DETAIL_CHARS


def test_error_detail_hint_skips_echoed_input():
    body = json.dumps(
        {
            "detail": [
                {
                    "type": "string_too_long",
                    "loc": ["body", "messages", 0, "content"],
                    "msg": "too long",
                    "input": "document text that talks about temperature and top_p",
                }
            ]
        }
    ).encode()
    _, hint = retry.error_detail(body, "")
    assert "temperature" not in hint
    assert retry.named_fields(hint, ["temperature", "top_p"]) == set()


def test_error_info():
    assert retry.error_info({"message": "m", "code": 429}) == ("m", 429)
    assert retry.error_info({"message": "m", "code": "503"}) == ("m", 503)
    assert retry.error_info({"message": "m", "code": "rate_limit"}) == ("m", None)
    assert retry.error_info({"detail": "d", "status": 502}) == ("d", 502)
    assert retry.error_info({"message": "m", "code": True}) == ("m", None)
    assert retry.error_info({"message": "m", "code": 99}) == ("m", None)
    assert retry.error_info("text") == ("text", None)
    assert retry.error_info(42) == ("", None)


def test_named_fields_word_boundaries():
    hint = "Unsupported parameter: 'reasoning_effort'. Also stream_options."
    assert retry.named_fields(hint, ["reasoning_effort", "stream_options", "top_p"]) == {
        "reasoning_effort",
        "stream_options",
    }
    # 'reasoning' is not named by 'reasoning_effort'
    assert retry.named_fields("bad reasoning_effort", ["reasoning"]) == set()
    assert retry.named_fields("'reasoning' was unexpected", ["reasoning"]) == {"reasoning"}
    assert retry.named_fields("my_temperature_x", ["temperature"]) == set()
    assert retry.named_fields("", ["temperature"]) == set()


def test_refused_memo():
    retry.clear_refused()
    try:
        assert retry.refused_fields("u", "m") == frozenset()
        retry.remember_refused("u", "m", ["temperature", "top_p"])
        retry.remember_refused("u", "other", ["reasoning_effort"])
        assert retry.refused_fields("u", "m") == {"temperature", "top_p"}
        assert retry.refused_fields("u", "other") == {"reasoning_effort"}
        assert retry.refused_fields("v", "m") == frozenset()
    finally:
        retry.clear_refused()
    assert retry.refused_fields("u", "m") == frozenset()
