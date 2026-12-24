# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Server-sent events and Chat Completions response assembly (stdlib only).

* :class:`SSEParser` / :func:`iter_sse_json` turn raw response bytes into
  ``chat.completion.chunk`` dicts incrementally, with a hard per-line cap.
* :class:`StreamAssembler` turns chunks into typed delta events and the final
  :class:`ChatResult`; :func:`parse_completion` does the same for a
  non-streamed ``chat.completion`` body.

Nothing here performs I/O; :mod:`glosa.llm.http` feeds it.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ..errors import LLMError
from .json import loads_bounded
from .retry import error_hint, error_info, status_retryable
from .usage import normalize_usage

__all__ = [
    "DONE",
    "MAX_TOOL_CALLS",
    "ChatResult",
    "ResponseError",
    "SSEParser",
    "StreamAssembler",
    "iter_sse_events",
    "iter_sse_json",
    "parse_completion",
    "result_events",
    "server_error",
]

log = logging.getLogger("glosa.llm")

MAX_TOOL_CALLS = 128
# Unknown assistant fields ("extras", e.g. reasoning_details) are kept for replay
# within these bounds: fields per reply, characters per field name, items per
# list field, and container levels per kept value (a list item counts as one).
_MAX_EXTRA_KEYS = 32
_MAX_EXTRA_KEY_CHARS = 128
_MAX_EXTRA_ITEMS = 1024
_MAX_EXTRA_DEPTH = 4
# Memory charged per kept JSON value on top of its characters (a Python object
# is not free): many tiny containers cost what they occupy, not their JSON size.
_NODE_COST = 48
# Stream fragments are joined in batches of this many (see _Text).
_COMPACT = 64
# Charged per fragment merged into a kept extra entry, on top of its characters
# (a fragment string waits in a _Text tail until its batch is joined).
_PIECE_COST = 16
# Fields of an extra entry that identify it: kept from the first fragment that has them.
_ENTRY_KEYS = frozenset({"index", "type", "id", "format"})
# Keys of an assistant message/delta handled explicitly (everything else is an "extra").
_CORE_KEYS = frozenset({"role", "content", "tool_calls", "reasoning_content", "reasoning"})


class _Done:
    __slots__ = ()

    def __repr__(self) -> str:
        return "DONE"


DONE: Any = _Done()
"""Sentinel yielded by :func:`iter_sse_json` for the ``[DONE]`` terminator."""


class ResponseError(LLMError):
    """A problem found in a response body or stream (internal; the client rewraps it).

    ``kind`` is a short label such as ``"HTTP 200 with no choices"`` and
    ``detail`` a cleaned, clipped explanation.
    """

    def __init__(
        self,
        kind: str,
        detail: str = "",
        *,
        status_code: int | None = None,
        retryable: bool = False,
        soft: bool = False,
        refusal: tuple[int | None, str] | None = None,
    ) -> None:
        super().__init__(
            f"{kind}: {detail}" if detail else kind, status_code=status_code, retryable=retryable
        )
        self.kind = kind
        self.detail = detail
        # For an error the server reported: its status, and all it says that may name a
        # refused field.
        self.refusal = refusal
        # True for an in-body server error without a recognisable status: the
        # client retries it at most SOFT_RETRIES times and never treats it as fatal.
        self.soft = soft


def server_error(error: Any) -> ResponseError:
    """A :class:`ResponseError` for an ``error`` object found in a 200 body or a stream chunk."""
    message, status = error_info(error)
    kind = f"server error {status}" if status is not None else "server error"
    return ResponseError(
        kind,
        message,
        status_code=status,
        retryable=status_retryable(status),
        soft=status is None,
        refusal=(status, error_hint(error)),
    )


def _empty_choices() -> ResponseError:
    return ResponseError("HTTP 200 with no choices", status_code=200, retryable=True)


# --------------------------------------------------------------------------- results


@dataclass(slots=True)
class ChatResult:
    """One assistant reply.

    Attributes:
        content: the reply text ("" when the server sent null).
        reasoning: the reasoning trace (``reasoning_content`` or ``reasoning``), or None.
        tool_calls: ``[{"id", "type": "function", "function": {"name", "arguments": str}}]``.
        finish_reason: the server's finish reason, or None.
        usage: canonical usage dict (see :func:`glosa.llm.usage.normalize_usage`).
        message: the assistant message for replay: role, content, tool_calls (when
            any) and any extra fields as received (e.g. ``reasoning_content``,
            ``reasoning_details``), without null/empty noise such as ``refusal: null``.
        model: the model that served the reply (response ``model`` or the requested one).
    """

    content: str
    reasoning: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    usage: dict[str, Any]
    message: dict[str, Any]
    model: str


def _new_call_id() -> str:
    import uuid  # only when a server omits tool-call ids

    return "call_" + uuid.uuid4().hex[:24]


def _args_text(args: Any) -> str:
    if isinstance(args, str):
        return args
    if isinstance(args, (dict, list)):
        try:
            return json.dumps(args, ensure_ascii=False)
        except (TypeError, ValueError):
            return ""
    return ""


def _check_args(args: str, cap: int) -> None:
    if len(args) > cap // 4 and len(args.encode("utf-8", "surrogatepass")) > cap:
        raise ResponseError("tool call too large", f"arguments exceed {cap} bytes", status_code=200)


def _content_text(content: Any) -> str:
    """Text of a message ``content`` (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _is_noise(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def _extra_cost(value: Any, limit: int, depth: int = _MAX_EXTRA_DEPTH) -> int:
    """Approximate memory of a JSON value kept for replay; -1 when nested too deep.

    Every value is charged :data:`_NODE_COST` plus its characters (and 8 or 16
    bytes per list or dict slot), so it is never undercounted the way its JSON
    size would be (``[[],[],...]`` is 3 bytes of JSON per 64-byte list). A value
    with more than ``depth`` container levels returns -1. The walk is iterative
    and stops as soon as the cost passes ``limit``.
    """
    cost = 0
    stack: list[Iterator[Any]] = [iter((value,))]
    while stack:
        for item in stack[-1]:
            cost += _NODE_COST
            if isinstance(item, str):
                cost += len(item)
            elif isinstance(item, (dict, list)):
                if len(stack) > depth:
                    return -1
                if isinstance(item, dict):
                    cost += sum(16 + _NODE_COST + len(str(k)) for k in item)
                    stack.append(iter(item.values()))
                else:
                    cost += 8 * len(item)
                    stack.append(iter(item))
                if cost > limit:
                    return cost
                break  # descend; the parent's iterator resumes afterwards
            if cost > limit:
                return cost
        else:
            stack.pop()
    return cost


def _model_of(obj: dict[str, Any], fallback: str) -> str:
    model = obj.get("model")
    return model if isinstance(model, str) and model.strip() else fallback


def parse_completion(
    body: Any, *, model: str, max_tool_args_bytes: int, max_extra_bytes: int | None = None
) -> ChatResult:
    """Build a :class:`ChatResult` from a ``chat.completion`` JSON body.

    Extra message fields are kept for replay as in a stream: at most 32 of
    them, values nested at most 5 container levels deep (others are dropped),
    and their approximate memory at most ``max_extra_bytes`` when given.

    Raises :class:`ResponseError`: retryable for empty/missing ``choices``, by
    its code for an ``error`` object in the body, and non-retryable for a
    malformed body, oversized tool-call arguments or oversized extra fields.
    """
    if not isinstance(body, dict):
        raise ResponseError("invalid response", "the body is not a JSON object", status_code=200)
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        if body.get("error"):
            raise server_error(body["error"])
        raise _empty_choices()
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise _empty_choices()
    raw: dict[str, Any] = choice["message"]

    tool_calls: list[dict[str, Any]] = []
    raw_calls = raw.get("tool_calls")
    if isinstance(raw_calls, list):
        if len(raw_calls) > MAX_TOOL_CALLS:
            raise ResponseError(
                "too many tool calls", f"more than {MAX_TOOL_CALLS}", status_code=200
            )
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            fn_raw = tc.get("function")
            fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else {}
            args = _args_text(fn.get("arguments"))
            _check_args(args, max_tool_args_bytes)
            call_id = tc.get("id")
            name = fn.get("name")
            tool_calls.append(
                {
                    "id": call_id if isinstance(call_id, str) and call_id else _new_call_id(),
                    "type": "function",
                    "function": {"name": name if isinstance(name, str) else "", "arguments": args},
                }
            )

    content_raw = raw.get("content")
    content = _content_text(content_raw)
    reasoning = None
    for key in ("reasoning_content", "reasoning"):
        val = raw.get(key)
        if isinstance(val, str) and val:
            reasoning = val
            break

    message: dict[str, Any] = {"role": "assistant"}
    if isinstance(content_raw, (str, list)):
        message["content"] = content_raw
    else:
        message["content"] = None if tool_calls else ""
    if tool_calls:
        message["tool_calls"] = tool_calls
    kept = spent = 0
    limit = max_extra_bytes if max_extra_bytes is not None else sys.maxsize
    for key, val in raw.items():
        if key in ("role", "content", "tool_calls") or _is_noise(val):
            continue
        if kept >= _MAX_EXTRA_KEYS or not isinstance(key, str) or len(key) > _MAX_EXTRA_KEY_CHARS:
            log.debug("dropping an extra message field (at most %d are kept)", _MAX_EXTRA_KEYS)
            continue
        # The field's own list or dict is one level more than a streamed list item.
        cost = _extra_cost(val, limit - spent, _MAX_EXTRA_DEPTH + 1)
        if cost < 0:
            log.debug("dropping an extra message field nested too deeply")
            continue
        spent += cost + _NODE_COST + len(key)
        if spent > limit:
            raise ResponseError(
                "response too large", f"extra reply fields exceed {limit} bytes", status_code=200
            )
        message[key] = val
        kept += 1

    finish = choice.get("finish_reason")
    return ChatResult(
        content=content,
        reasoning=reasoning,
        tool_calls=tool_calls,
        finish_reason=finish if isinstance(finish, str) and finish else None,
        usage=normalize_usage(body.get("usage")),
        message=message,
        model=_model_of(body, model),
    )


def result_events(result: ChatResult) -> Iterator[dict[str, Any]]:
    """Delta events equivalent to a whole (non-streamed) result."""
    if result.reasoning:
        yield {"type": "reasoning", "text": result.reasoning}
    if result.content:
        yield {"type": "content", "text": result.content}
    for i, tc in enumerate(result.tool_calls):
        fn = tc["function"]
        yield {
            "type": "tool_call_delta",
            "index": i,
            "id": tc["id"],
            "name": fn["name"] or None,
            "arguments": fn["arguments"],
        }


# --------------------------------------------------------------------------- SSE parsing

_EOL = re.compile(rb"\r\n|\r|\n")


class SSEParser:
    """Incremental ``text/event-stream`` parser.

    Feed raw bytes with :meth:`feed`; each call returns the events completed by
    that chunk as ``(event_type, data)`` tuples. Handles LF, CRLF and CR line
    ends (also when split across chunks), comments, ``event:`` names and
    multi-line ``data:`` fields (joined with ``\\n``). A line longer than
    ``max_line_bytes``, an event whose data exceeds ``max_event_bytes`` or a
    stream longer than ``max_total_bytes`` raises :class:`ResponseError`.
    """

    __slots__ = (
        "_buf",
        "_data",
        "_data_size",
        "_event",
        "_first",
        "_max_event",
        "_max_line",
        "_max_total",
        "_scan",
        "_skip_lf",
        "_total",
    )

    def __init__(
        self,
        *,
        max_line_bytes: int,
        max_event_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ) -> None:
        self._max_line = max_line_bytes
        self._max_event = max_event_bytes if max_event_bytes is not None else max_line_bytes
        self._max_total = max_total_bytes
        self._buf = bytearray()
        self._scan = 0
        self._skip_lf = False
        self._first = True
        self._data: list[str] = []
        self._data_size = 0
        self._event = ""
        self._total = 0

    def feed(self, chunk: bytes) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if not chunk:
            return out
        self._total += len(chunk)
        if self._max_total is not None and self._total > self._max_total:
            raise ResponseError(
                "stream too large", f"more than {self._max_total} bytes", status_code=200
            )
        if self._skip_lf:
            self._skip_lf = False
            if chunk[:1] == b"\n":
                chunk = chunk[1:]
        buf = self._buf
        buf += chunk
        start = 0
        pos = self._scan
        while True:
            m = _EOL.search(buf, pos)
            if m is None:
                break
            end = m.start()
            if end - start > self._max_line:
                raise ResponseError(
                    "SSE line too long", f"a line exceeds {self._max_line} bytes", status_code=200
                )
            if m.group() == b"\r" and m.end() == len(buf):
                self._skip_lf = True  # a CRLF may be split across chunks
            self._line(bytes(buf[start:end]), out)
            start = pos = m.end()
        if start:
            del buf[:start]
        self._scan = len(buf)
        if len(buf) > self._max_line:
            raise ResponseError(
                "SSE line too long", f"a line exceeds {self._max_line} bytes", status_code=200
            )
        return out

    def close(self) -> list[tuple[str, str]]:
        """Flush at end of stream: a final unterminated line/event is still delivered."""
        out: list[tuple[str, str]] = []
        if self._buf:
            self._line(bytes(self._buf), out)
            self._buf.clear()
            self._scan = 0
        self._dispatch(out)
        return out

    def _line(self, raw: bytes, out: list[tuple[str, str]]) -> None:
        line = raw.decode("utf-8", "replace")
        if self._first:
            self._first = False
            if line.startswith("\ufeff"):
                line = line[1:]
        if not line:
            self._dispatch(out)
            return
        if line[0] == ":":
            return  # comment / keep-alive
        name, sep, value = line.partition(":")
        if sep and value[:1] == " ":
            value = value[1:]
        if name == "data":
            self._data_size += len(value) + 1
            if self._data_size > self._max_event:
                raise ResponseError(
                    "SSE event too large",
                    f"an event exceeds {self._max_event} bytes",
                    status_code=200,
                )
            self._data.append(value)
        elif name == "event":
            self._event = value
        # "id", "retry" and unknown fields are ignored

    def _dispatch(self, out: list[tuple[str, str]]) -> None:
        if self._data:
            out.append((self._event or "message", "\n".join(self._data)))
        self._data = []
        self._data_size = 0
        self._event = ""


def iter_sse_events(
    chunks: Iterable[bytes], *, max_line_bytes: int, max_total_bytes: int | None = None
) -> Iterator[tuple[str, str]]:
    """``(event_type, data)`` for each event in a byte stream."""
    parser = SSEParser(max_line_bytes=max_line_bytes, max_total_bytes=max_total_bytes)
    for chunk in chunks:
        yield from parser.feed(chunk)
    yield from parser.close()


def _split_event(text: str) -> list[Any] | None:
    """Per-line decode of a multi-line event that is not one JSON value.

    Some servers omit the blank line between events, so several ``data:``
    chunks arrive joined into one event. Returns the JSON objects (and
    :data:`DONE`) found one per line, or None when no line is one.
    """
    if "\n" not in text:
        return None
    out: list[Any] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line == "[DONE]":
            out.append(DONE)
            break
        try:
            obj = loads_bounded(line)
        except (ValueError, RecursionError):
            log.debug("skipping a malformed stream line (%d chars)", len(line))
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out or None


def iter_sse_json(
    chunks: Iterable[bytes], *, max_line_bytes: int, max_total_bytes: int | None = None
) -> Iterator[Any]:
    """Decoded JSON chunks of a Chat Completions stream, then :data:`DONE` if the server sent it.

    Malformed JSON is skipped (logged at debug, without the data). A
    multi-line event that is not one JSON value is decoded line by line (for
    servers that omit the blank line between events). An ``event: error``
    event raises :class:`ResponseError`.
    """
    for event, data in iter_sse_events(
        chunks, max_line_bytes=max_line_bytes, max_total_bytes=max_total_bytes
    ):
        text = data.strip()
        if text == "[DONE]":
            yield DONE
            return
        if not text:
            continue
        try:
            obj = loads_bounded(text)
        except (ValueError, RecursionError):
            if event == "error":
                raise server_error(text) from None
            pieces = _split_event(text)
            if pieces is None:
                log.debug("skipping a malformed stream chunk (%d chars)", len(text))
                continue
            for piece in pieces:
                yield piece
                if piece is DONE:
                    return
            continue
        if event == "error":
            raise server_error(obj.get("error", obj) if isinstance(obj, dict) else obj)
        yield obj


# --------------------------------------------------------------------------- stream assembly


class _Text:
    """Text assembled from stream fragments (internal).

    Fragments are joined in batches of :data:`_COMPACT`, so a reply streamed a
    character at a time occupies about its length, not one object per fragment,
    and appending stays linear (no repeated ``s += t`` on a growing string).
    """

    __slots__ = ("_done", "_tail")

    def __init__(self, first: str = "") -> None:
        self._done: list[str] = []
        self._tail: list[str] = [first] if first else []

    def add(self, text: str) -> None:
        tail = self._tail
        tail.append(text)
        if len(tail) >= _COMPACT:
            self._done.append("".join(tail))
            tail.clear()

    def value(self) -> str:
        return "".join([*self._done, *self._tail])


class _ToolCall:
    __slots__ = ("args", "id", "name", "size")

    def __init__(self) -> None:
        self.id: str | None = None
        self.name: str | None = None
        self.args = _Text()
        self.size = 0


class _Entry:
    """One dict item of a list extra (e.g. a ``reasoning_details`` entry), merged
    from its fragments: string fields concatenate, others keep their first value."""

    __slots__ = ("fields", "texts")

    def __init__(self, item: dict[str, Any]) -> None:
        self.fields = dict(item)
        self.texts: dict[str, _Text] = {}

    def continues(self, item: Any) -> bool:
        """Whether ``item`` is a fragment of this entry (same non-null index and type)."""
        f = self.fields
        return (
            isinstance(item, dict)
            and item.get("index") is not None
            and item.get("index") == f.get("index")
            and item.get("type") == f.get("type")
        )

    def merge(self, item: dict[str, Any], limit: int) -> int:
        """Merge a fragment; return the approximate memory it added.

        Only what is kept is charged: a concatenated piece its length plus
        :data:`_PIECE_COST`, a newly set field its :func:`_extra_cost` (a value
        nested too deeply is skipped). Stops once the cost passes ``limit``.
        """
        f = self.fields
        added = 0
        for k, v in item.items():
            if k not in _ENTRY_KEYS and isinstance(v, str) and isinstance(f.get(k), str):
                text = self.texts.get(k)
                if text is None:
                    text = self.texts[k] = _Text(f[k])
                text.add(v)
                added += len(v) + _PIECE_COST
            elif f.get(k) is None:
                cost = _extra_cost(v, limit - added, _MAX_EXTRA_DEPTH - 1)
                if cost < 0:
                    continue
                f[k] = v
                added += cost + _NODE_COST + len(k)
            if added > limit:
                break
        return added

    def value(self) -> dict[str, Any]:
        out = dict(self.fields)
        for k, text in self.texts.items():
            out[k] = text.value()
        return out


class StreamAssembler:
    """Turns ``chat.completion.chunk`` dicts into delta events and a :class:`ChatResult`.

    :meth:`feed` returns the events of one chunk:
    ``{"type": "content", "text"}``, ``{"type": "reasoning", "text"}`` and
    ``{"type": "tool_call_delta", "index", "id", "name", "arguments"}``.
    Tool calls are assembled by ``index``; a call's ``id`` and ``name`` come
    from the first fragment that carries them and are reported once (later
    fragments report None and only add ``arguments``). Usage is taken from the
    last chunk that carries it. An ``error`` object in a chunk raises
    :class:`ResponseError`.

    Caps: assembled text (content, reasoning, arguments) and kept extra fields
    share ``max_text_bytes``: text counts its characters, an extra field its
    approximate memory (see :func:`_extra_cost`), so what the assembler holds
    stays bounded by that cap. Each call's arguments are limited to
    ``max_tool_args_bytes`` UTF-8 bytes and calls to :data:`MAX_TOOL_CALLS`.
    Extra fields are kept for replay only within :data:`_MAX_EXTRA_KEYS` fields,
    :data:`_MAX_EXTRA_ITEMS` items per list field and :data:`_MAX_EXTRA_DEPTH`
    container levels per item; the rest is dropped (logged at debug).
    """

    __slots__ = (
        "_calls",
        "_content",
        "_extra_lists",
        "_extra_strs",
        "_ids",
        "_last_index",
        "_max_args",
        "_max_text",
        "_model_seen",
        "_reasoning",
        "_reasoning_key",
        "_size",
        "finish_reason",
        "model",
        "saw_choice",
        "usage_raw",
    )

    def __init__(self, *, model: str, max_text_bytes: int, max_tool_args_bytes: int) -> None:
        self.model = model
        self._model_seen = False
        self._max_text = max_text_bytes
        self._max_args = max_tool_args_bytes
        self._content = _Text()
        self._reasoning = _Text()
        self._reasoning_key: str | None = None
        self._calls: dict[int, _ToolCall] = {}
        self._ids: dict[str, int] = {}
        self._last_index: int | None = None
        self._extra_strs: dict[str, _Text] = {}
        self._extra_lists: dict[str, list[Any]] = {}
        self._size = 0
        self.finish_reason: str | None = None
        self.usage_raw: Any = None
        self.saw_choice = False

    # ----------------------------------------------------------------- feeding

    def feed(self, obj: Any) -> list[dict[str, Any]]:
        """Consume one decoded chunk; return its delta events (possibly none)."""
        if not isinstance(obj, dict):
            log.debug("skipping a non-object stream chunk")
            return []
        if obj.get("error"):
            raise server_error(obj["error"])
        if not self._model_seen:
            model = obj.get("model")
            if isinstance(model, str) and model.strip():
                self.model = model
                self._model_seen = True
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self.usage_raw = usage
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return []
        choice = None
        for c in choices:
            if isinstance(c, dict) and c.get("index", 0) in (0, None):
                choice = c
                break
        if choice is None:
            return []
        self.saw_choice = True
        events: list[dict[str, Any]] = []
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            message = choice.get("message")
            delta = message if isinstance(message, dict) else {}
        if delta:
            self._delta(delta, events)
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish:
            self.finish_reason = finish
        return events

    def _grow(self, n: int) -> None:
        self._size += n
        if self._size > self._max_text:
            raise ResponseError(
                "response too large",
                f"assembled reply exceeds {self._max_text} bytes",
                status_code=200,
            )

    def _delta(self, delta: dict[str, Any], events: list[dict[str, Any]]) -> None:
        content = _content_text(delta.get("content"))
        if content:
            self._grow(len(content))
            self._content.add(content)
            events.append({"type": "content", "text": content})
        rkey = None
        rtext = ""
        for key in ("reasoning_content", "reasoning"):
            val = delta.get(key)
            if isinstance(val, str) and val:
                rkey, rtext = key, val
                break
        if rkey is not None:
            if self._reasoning_key is None:
                self._reasoning_key = rkey
            self._grow(len(rtext))
            self._reasoning.add(rtext)
            events.append({"type": "reasoning", "text": rtext})
        frags = delta.get("tool_calls")
        if isinstance(frags, list):
            for frag in frags:
                self._tool_fragment(frag, events)
        for key, val in delta.items():
            if key in _CORE_KEYS or key == "function_call" or _is_noise(val):
                continue
            self._extra(key, val)

    def _new_index(self) -> int:
        return max(self._calls) + 1 if self._calls else 0

    def _tool_fragment(self, frag: Any, events: list[dict[str, Any]]) -> None:
        if not isinstance(frag, dict):
            return
        fid = frag.get("id")
        fid = fid if isinstance(fid, str) and fid else None
        fn = frag.get("function")
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get("name")
        name = name if isinstance(name, str) and name else None
        args = _args_text(fn.get("arguments"))
        idx = frag.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            if fid is not None and fid in self._ids:
                idx = self._ids[fid]
            elif fid is not None or self._last_index is None:
                idx = self._new_index()
            else:
                idx = self._last_index
        else:
            known = self._calls.get(idx)
            if fid is not None and known is not None and known.id is not None and known.id != fid:
                # A different call reported under a reused index (seen on some servers).
                idx = self._ids.get(fid, self._new_index())
        call = self._calls.get(idx)
        if call is None:
            if len(self._calls) >= MAX_TOOL_CALLS:
                raise ResponseError(
                    "too many tool calls", f"more than {MAX_TOOL_CALLS}", status_code=200
                )
            call = self._calls[idx] = _ToolCall()
        self._last_index = idx
        ev_id = ev_name = None
        if fid is not None and call.id is None:
            self._grow(len(fid))  # kept twice (call and id map): one string
            call.id = ev_id = fid
            self._ids[fid] = idx
        if name is not None and call.name is None:
            self._grow(len(name))
            call.name = ev_name = name
        if args:
            call.size += len(args.encode("utf-8", "surrogatepass"))
            if call.size > self._max_args:
                raise ResponseError(
                    "tool call too large",
                    f"arguments exceed {self._max_args} bytes",
                    status_code=200,
                )
            self._grow(len(args))
            call.args.add(args)
        if ev_id is None and ev_name is None and not args:
            return
        events.append(
            {
                "type": "tool_call_delta",
                "index": idx,
                "id": ev_id,
                "name": ev_name,
                "arguments": args,
            }
        )

    def _extra(self, key: str, val: Any) -> None:
        """Assemble an unknown delta field for replay: strings concatenate, lists extend.

        Other values are dropped. Everything kept is charged against the reply
        cap at its approximate memory (:func:`_extra_cost`), within the field,
        item and depth bounds of :class:`StreamAssembler`.
        """
        if not isinstance(val, (str, list)):
            return
        if key not in self._extra_strs and key not in self._extra_lists:
            if (
                len(self._extra_strs) + len(self._extra_lists) >= _MAX_EXTRA_KEYS
                or len(key) > _MAX_EXTRA_KEY_CHARS
            ):
                log.debug("dropping an extra stream field (at most %d are kept)", _MAX_EXTRA_KEYS)
                return
            self._grow(_NODE_COST + len(key))
        if isinstance(val, str):
            self._grow(len(val))
            text = self._extra_strs.get(key)
            if text is None:
                text = self._extra_strs[key] = _Text()
            text.add(val)
            return
        items = self._extra_lists.setdefault(key, [])
        for item in val:
            last = items[-1] if items else None
            # Fragments of one entry (e.g. reasoning_details text) merge into it.
            entry = last if isinstance(last, _Entry) and last.continues(item) else None
            room = self._max_text - self._size
            if entry is not None:
                self._grow(entry.merge(item, room))  # charged for what it adds
                continue
            if len(items) >= _MAX_EXTRA_ITEMS:
                log.debug("dropping extra stream field items beyond %d", _MAX_EXTRA_ITEMS)
                return
            cost = _extra_cost(item, room)
            if cost < 0:
                log.debug("dropping an extra stream field item nested too deeply")
                continue
            self._grow(cost)
            items.append(_Entry(item) if isinstance(item, dict) else item)

    # ----------------------------------------------------------------- result

    def finish(self, *, done: bool) -> ChatResult:
        """The assembled result once the stream ended.

        Raises a retryable :class:`ResponseError` when no chunk carried a choice,
        or when the stream stopped with neither ``[DONE]`` nor a finish reason
        (a truncated reply must not pass as complete).
        """
        if not self.saw_choice:
            raise _empty_choices()
        if not done and self.finish_reason is None:
            raise ResponseError(
                "stream ended early",
                "no finish_reason or [DONE] received",
                status_code=200,
                retryable=True,
            )
        content = self._content.value()
        reasoning = self._reasoning.value() or None
        tool_calls = []
        for idx in sorted(self._calls):
            c = self._calls[idx]
            tool_calls.append(
                {
                    "id": c.id or _new_call_id(),
                    "type": "function",
                    "function": {"name": c.name or "", "arguments": c.args.value()},
                }
            )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content if content or not tool_calls else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if reasoning:
            message[self._reasoning_key or "reasoning_content"] = reasoning
        for key, text in self._extra_strs.items():
            message[key] = text.value()
        for key, items in self._extra_lists.items():
            if items:
                message[key] = [e.value() if isinstance(e, _Entry) else e for e in items]
        return ChatResult(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=self.finish_reason,
            usage=normalize_usage(self.usage_raw),
            message=message,
            model=self.model,
        )
