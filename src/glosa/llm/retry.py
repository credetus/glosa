# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Retry policy for Chat Completions requests (stdlib only).

The same rules as the reference SDK, without LiteLLM or requests:

* Retried: transport failures (except a local protocol error or an
  unsupported URL scheme), HTTP 408/409/429 and any 5xx, a reply carrying
  ``x-should-retry: true`` (``false`` forbids a retry), a 200 whose
  ``choices`` is empty or missing, and errors reported inside a 200 body or a
  stream when their code allows it.
* Never retried: 400, 401, 403, 404, 422 and any 3xx (redirects are errors).
* Delay: the server's ``retry-after-ms`` / ``retry-after`` (numeric seconds)
  when it names 0-60 s, otherwise ``min(cap, 2**attempt) * U(0.5, 1)``.
* Lanes: indexing makes 9 retries (10 attempts) with a 30 s cap; chat makes
  3 retries with an 8 s cap.

This module also holds the refused-field memo and the helpers that turn a
server's error body into a short, safe message.
"""

from __future__ import annotations

import math
import os
import random
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from .json import loads_bounded

__all__ = [
    "CHAT_MAX_DELAY",
    "CHAT_RETRIES",
    "INDEX_MAX_DELAY",
    "INDEX_RETRIES",
    "LANES",
    "LEAST_EFFORT",
    "MESSAGE_REFUSABLE_FIELDS",
    "OwnValue",
    "NO_RETRY_STATUS",
    "PROOF",
    "REFUSABLE_FIELDS",
    "RETRY_STATUS",
    "SOFT_RETRIES",
    "about_the_prompt",
    "clean_text",
    "clear_refused",
    "delay",
    "error_detail",
    "error_hint",
    "error_info",
    "exception_retryable",
    "named_fields",
    "next_effort",
    "own_value",
    "refused_fields",
    "remember_own",
    "remember_refused",
    "retry_after",
    "status_retryable",
]

RETRY_STATUS = frozenset({408, 409, 429})
NO_RETRY_STATUS = frozenset({400, 401, 403, 404, 422})

# Retries after the first try, and the longest backoff wait in seconds.
INDEX_RETRIES, INDEX_MAX_DELAY = 9, 30.0
CHAT_RETRIES, CHAT_MAX_DELAY = 3, 8.0
# An error object in a 200 body with no recognisable status may be transient or
# permanent; it gets at most this many retries, and running out is not fatal.
SOFT_RETRIES = 2
LANES: Mapping[str, tuple[int, float]] = {
    "index": (INDEX_RETRIES, INDEX_MAX_DELAY),
    "chat": (CHAT_RETRIES, CHAT_MAX_DELAY),
}
MAX_RETRY_AFTER = 60.0

# Optional request fields a server may refuse with a 400/422 that names them.
REFUSABLE_FIELDS = (
    "reasoning_effort",
    "stream_options",
    "prompt_cache_key",
    "response_format",
    "temperature",
    "top_p",
)
# Fields replayed on assistant messages (reasoning traces) a server may refuse.
MESSAGE_REFUSABLE_FIELDS = ("reasoning_content", "reasoning", "reasoning_details")

ERROR_MESSAGE_CHARS = 300
# Server error text is kept this wide until the client has redacted secrets
# from it; only then is it clipped to ERROR_MESSAGE_CHARS (clipping first
# could cut an echoed key in half and leave its prefix unredacted).
DETAIL_CHARS = 4096


# --------------------------------------------------------------------------- headers / delays


def _header(headers: Any, name: str) -> str | None:
    """Case-insensitive header lookup on httpx.Headers or a plain mapping."""
    if not headers:
        return None
    try:
        value = headers.get(name)
    except (AttributeError, LookupError, TypeError, ValueError):  # foreign mapping types
        value = None
    if value is None and isinstance(headers, Mapping):
        lname = name.lower()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == lname:
                value = v
                break
    return value if isinstance(value, str) else None


def retry_after(headers: Any) -> float | None:
    """The server's requested wait in seconds when it names 0-60 s, else None.

    ``retry-after-ms`` wins over ``retry-after``; only numeric values are
    understood (an HTTP-date is ignored). A present but out-of-range
    ``retry-after-ms`` disables the hint entirely, as in the reference.
    """
    for key, per_second in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw = _header(headers, key)
        if raw is None:
            continue
        try:
            seconds = float(raw.strip()) / per_second
        except ValueError:
            continue
        return seconds if math.isfinite(seconds) and 0 < seconds <= MAX_RETRY_AFTER else None
    return None


def delay(attempt: int, headers: Any, cap: float) -> float:
    """Seconds to wait before retrying after 0-based ``attempt`` failed."""
    hinted = retry_after(headers)
    if hinted is not None:
        return hinted
    return min(cap, 2.0 ** min(attempt, 30)) * random.uniform(0.5, 1.0)


def status_retryable(status: int | None, headers: Any = None) -> bool:
    """Whether an error status may be retried (``x-should-retry`` overrides the default)."""
    if status is None:
        return True
    if status < 400 or status in NO_RETRY_STATUS:
        return False
    verdict = (_header(headers, "x-should-retry") or "").strip().lower()
    if verdict in ("true", "false"):
        return verdict == "true"
    return status in RETRY_STATUS or status >= 500


def reraise_caller_timeout(exc: BaseException, early: bool = False) -> None:
    """Raise the caller's own ``TimeoutError`` again when httpx reports it as a network timeout.

    httpcore turns every ``TimeoutError`` into a read (or write, connect) timeout, also
    one that a signal handler raised while the socket was waiting; retried as a
    transport failure, the caller's time limit would be lost. ``early``: the error came
    sooner than a network timeout can. Otherwise a signal handler is told apart by its
    frame: it is given the frame it interrupted, which is also the one below it.
    """
    import httpx  # only reached once glosa.llm.http (and so httpx) is loaded

    # Any other error may be chained to a TimeoutError the caller was handling already
    # when it made the call.
    if not isinstance(exc, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout)):
        return
    root: BaseException | None = exc
    while root is not None and not isinstance(root, TimeoutError):
        root = root.__cause__ or root.__context__  # httpcore re-raises "from None"
    if early and root is not None and root.errno is None:  # with one, the system reported it
        raise root
    tb = root.__traceback__ if root is not None else None
    while tb is not None:
        frame, tb = tb.tb_frame, tb.tb_next
        below = frame.f_back
        if below is None:
            continue
        for value in tuple(frame.f_locals.values()):
            if value is below or (type(value) is tuple and any(v is below for v in value)):
                assert root is not None
                raise root


def exception_retryable(exc: BaseException) -> bool:
    """True when ``exc`` (or its cause chain) is a retryable httpx transport failure."""
    import httpx  # only reached once glosa.llm.http (and so httpx) is loaded

    link: BaseException | None = exc
    seen: set[int] = set()
    while link is not None and id(link) not in seen and len(seen) < 32:
        seen.add(id(link))
        if isinstance(link, httpx.TransportError) and not isinstance(
            link, (httpx.LocalProtocolError, httpx.UnsupportedProtocol)
        ):
            return True
        link = link.__cause__ or link.__context__
    return False


# --------------------------------------------------------------------------- error text

# C0/C1 controls, zero-width and bidi controls, line/paragraph separators, BOM.
_CONTROLS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2028\u2029\u2066-\u2069\ufeff]"
)
_SPACES = re.compile(r"\s+")


def clean_text(text: str, limit: int = ERROR_MESSAGE_CHARS) -> str:
    """Strip control characters, collapse whitespace and clip to ``limit`` chars."""
    text = _CONTROLS.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    if len(text) > limit:
        text = text[: max(0, limit - 3)].rstrip() + "..."
    return text


def _status_of(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
        return n if 100 <= n <= 599 else None
    return None


# Well-known non-numeric error codes/types (OpenAI, Anthropic-style proxies, vLLM,
# LiteLLM) mapped to the HTTP status they stand for, so an error that arrives in a
# 200 body is classified like the equivalent HTTP error (for example a prompt that is
# too long is not retried and is absorbed per prompt rather than aborting indexing).
_CODE_STATUS: Mapping[str, int] = {
    "context_length_exceeded": 400,
    "string_above_max_length": 400,
    "invalid_request_error": 400,
    "invalid_prompt": 400,
    "bad_request": 400,
    "badrequesterror": 400,
    "content_filter": 400,
    "content_policy_violation": 400,
    "invalid_api_key": 401,
    "authentication_error": 401,
    "permission_error": 403,
    "permission_denied": 403,
    "model_not_found": 404,
    "not_found_error": 404,
    "rate_limit_exceeded": 429,
    "rate_limit_error": 429,
    "server_error": 500,
    "api_error": 500,
    "internal_server_error": 500,
    "service_unavailable": 503,
    "overloaded_error": 503,
}


def error_info(error: Any) -> tuple[str, int | None]:
    """``(message, status)`` from an ``error`` object found in a body or stream chunk.

    The status comes from a numeric ``code``/``status``/``status_code`` field, else
    from a well-known string ``code``/``type`` (:data:`_CODE_STATUS`), else None.
    The message is control-stripped and kept up to :data:`DETAIL_CHARS`; the
    caller redacts it and clips it to :data:`ERROR_MESSAGE_CHARS`.
    """
    if isinstance(error, str):
        return clean_text(error, DETAIL_CHARS), None
    if not isinstance(error, Mapping):
        return "", None
    message = error.get("message")
    if not isinstance(message, str):
        detail = error.get("detail")
        message = detail if isinstance(detail, str) else ""
    status = None
    for key in ("code", "status", "status_code"):
        status = _status_of(error.get(key))
        if status is not None:
            break
    if status is None:
        for key in ("code", "type"):
            value = error.get(key)
            if isinstance(value, str) and len(value) <= 64:
                status = _CODE_STATUS.get(value.strip().lower())
                if status is not None:
                    break
    return clean_text(message, DETAIL_CHARS), status


def _hint_parts(obj: Any, out: list[str], depth: int = 0) -> None:
    """Collect the parts of an error body that may name a refused field.

    Skips ``input``/``ctx`` echoes (validation errors that quote the request back),
    so document text in a quoted message cannot make an innocent field look refused.
    """
    if depth > 6 or len(out) > 200:
        return
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in ("input", "ctx", "body", "request"):
                continue
            _hint_parts(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj[:50]:
            _hint_parts(v, out, depth + 1)


def error_hint(error: Any) -> str:
    """The text of an error object that may name a refused field."""
    parts: list[str] = []
    _hint_parts(error, parts)
    return "\n".join(parts)


def error_detail(raw: bytes, reason: str = "") -> tuple[str, str]:
    """``(message, hint_text)`` from an HTTP error body.

    ``message`` is the server's ``error.message`` (or ``message``/``detail``),
    control-stripped and kept up to :data:`DETAIL_CHARS` (the caller redacts
    secrets, then clips it to :data:`ERROR_MESSAGE_CHARS`), else the reason
    phrase. ``hint_text`` is what the refused-field check searches: the
    error's message, param, code and validation locations, never an echoed
    request.
    """
    text = raw.decode("utf-8", "replace") if raw else ""
    try:
        body = loads_bounded(text) if text.strip() else None
    except (ValueError, RecursionError):
        body = None
    message = ""
    if isinstance(body, Mapping):
        err = body.get("error")
        if err:
            message, _ = error_info(err)
        if not message:
            for key in ("message", "detail"):
                val = body.get(key)
                if isinstance(val, str) and val.strip():
                    message = clean_text(val, DETAIL_CHARS)
                    break
                if isinstance(val, list) and val:
                    first = val[0]
                    if isinstance(first, Mapping) and isinstance(first.get("msg"), str):
                        loc = first.get("loc")
                        where = (
                            ".".join(str(x) for x in loc) if isinstance(loc, (list, tuple)) else ""
                        )
                        message = clean_text(
                            f"{where}: {first['msg']}" if where else first["msg"], DETAIL_CHARS
                        )
                        break
        hint = error_hint(body)
    elif isinstance(body, str):
        message = clean_text(body, DETAIL_CHARS)
        hint = body
    else:
        hint = text
    if not message:
        message = clean_text(reason or "", DETAIL_CHARS)
    return message, hint


# --------------------------------------------------------------------------- refused fields

_REFUSED: set[tuple[str, str, str]] = set()
_REFUSED_LOCK = threading.Lock()


def _after_fork_in_child() -> None:  # see glosa.pdf
    global _REFUSED_LOCK
    _REFUSED_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)

_REFUSED_MAX = 4096


def refused_fields(base_url: str, model: str) -> frozenset[str]:
    """Fields the server at ``base_url`` refused for ``model`` in this process."""
    with _REFUSED_LOCK:
        if not _REFUSED:
            return frozenset()
        return frozenset(f for (b, m, f) in _REFUSED if b == base_url and m == model)


def remember_refused(base_url: str, model: str, fields: Iterable[str]) -> None:
    """Record refused fields so they are never sent to ``(base_url, model)`` again."""
    with _REFUSED_LOCK:
        for f in fields:
            if len(_REFUSED) >= _REFUSED_MAX:
                return
            _REFUSED.add((base_url, model, f))


def clear_refused() -> None:
    """Forget every remembered refusal (mainly for tests)."""
    with _REFUSED_LOCK:
        _REFUSED.clear()
        _OWN_VALUES.clear()
        _GUESSED.clear()


class OwnValue(str):
    """The value of an optional field that glosa adds, not the caller.

    Any setting of the caller's for the field beats it, and a server that refuses it
    is asked again with less, or without it (see ``LLMClient._give_way``)."""

    __slots__ = ()


# Efforts from the least thinking up. A server's refusal names those it does take.
_EFFORTS = ("none", "minimal", "low")
LEAST_EFFORT = OwnValue(_EFFORTS[0])

# What a server took in place of glosa's own value: (base_url, model, field) -> value,
# None for "refused: do not send the field". The caller's own values are not affected.
_OWN_VALUES: dict[tuple[str, str, str], tuple[str | None, int]] = {}
# How a value of glosa's own came about -> how much that proves. "doubt" and "guess": a
# call worked without the field, after a server error or a refusal that named nothing;
# one alone may be chance and is not kept. "new": the server took the value. "named": it
# refused another value by name.
PROOF: Mapping[str, int] = {"doubt": 0, "new": 1, "guess": 2, "named": 3}
_GUESSED: set[tuple[str, str, str]] = set()  # guessed once so far


def own_value(base_url: str, model: str, field: str, default: str) -> tuple[str | None, bool]:
    """(the value to send for a field glosa adds, whether the server is known to take it)."""
    with _REFUSED_LOCK:
        key = (base_url, model, field)
        if key not in _OWN_VALUES:
            return default, False
        value = _OWN_VALUES[key][0]
        if field == "prompt_cache_key" and value is not None:
            return default, True  # differs per conversation: only a refusal is kept
        return value, True


def remember_own(base_url: str, model: str, field: str, value: str | None, how: str) -> None:
    """Record what the server took (``how``: a key of :data:`PROOF`), unless what is
    known already is better proven."""
    with _REFUSED_LOCK:
        key = (base_url, model, field)
        if key not in _OWN_VALUES and len(_OWN_VALUES) >= _REFUSED_MAX:
            return
        if how in ("doubt", "guess") and key not in _GUESSED:
            if len(_GUESSED) < _REFUSED_MAX:
                _GUESSED.add(key)
            return
        if key not in _OWN_VALUES or PROOF[how] >= _OWN_VALUES[key][1]:
            _OWN_VALUES[key] = (value, PROOF[how])


def next_effort(hint: str, refused: str) -> str | None:
    """The least effort above ``refused`` that a server's refusal lists, or None."""
    if refused not in _EFFORTS:
        return None
    for level in _EFFORTS[_EFFORTS.index(refused) + 1 :]:
        if named_fields(hint, [level]):
            return level
    return None


# Refusals of the prompt or the model, which no other field would change.
_ABOUT_THE_PROMPT = re.compile(
    r"context.{0,3}(length|window|size)|maximum context|max_length|too (long|large|many tokens)"
    r"|content.{0,3}(filter|policy|management)|invalid_prompt"
    r"|model.{0,3}not.{0,3}found|valid model\b(?! param)|model\b.{0,120}\b(does not exist|not found)",
    re.I | re.S,
)


def about_the_prompt(hint: str) -> bool:
    """Whether a refusal says that the prompt or the model is what the server refuses."""
    return _ABOUT_THE_PROMPT.search(hint) is not None


def named_fields(hint: str, candidates: Iterable[str]) -> set[str]:
    """The candidate field names that appear as whole words in ``hint``."""
    if not hint:
        return set()
    out = set()
    for name in candidates:
        if name in hint and re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", hint):
            out.add(name)
    return out
