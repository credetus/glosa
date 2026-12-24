# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Document chat: a native, synchronous Chat Completions tool loop.

:func:`run_chat` drives one model over the document tools of a tool runner:

* Each turn is one Chat Completions request. A reply that carries
  ``tool_calls`` (whatever its ``finish_reason`` says) has each call run in
  order through ``runner.call(name, arguments_json)``, the results are
  appended as ``tool`` messages, and the loop continues. A reply without tool
  calls is the answer. More than ``max_turns`` requests raise
  :class:`~glosa.errors.GlosaError`.
* System and developer rows found in the history are hoisted into the system
  prompt. The targeting block, when given, is the first user message.
* Assistant messages are replayed as received. Extra fields such as
  ``reasoning_content`` go back only to the model named by the message's
  ``model`` tag (glosa tags every assistant message it returns).
* Every raised :class:`~glosa.errors.GlosaError` carries ``usage``: the sum of
  the finished model calls, with one ``request_usage_entries`` item per call.

Return shapes: the answer string; a :class:`ChatStream` (``stream=True``),
whose text view is the woven display and whose ``.events`` are typed dicts;
or, with ``protocol="chat_completions"``, a ``chat.completion`` envelope
(an :class:`AttrDict`) or an iterator of ``chat.completion.chunk`` AttrDicts.

There is no asyncio and no background thread: streams are plain generators
over the HTTP response, so closing one closes the connection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Generator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol

from .config import RESERVED_BODY_KEYS
from .errors import ConfigError, GlosaError, InvalidInputError, LLMError, is_foreign
from .llm.json import loads_bounded
from .llm.retry import OwnValue
from .llm.usage import Usage
from .text import clip

if TYPE_CHECKING:  # pragma: no cover
    from .llm.http import LLMClient, StreamHandle
    from .llm.sse import ChatResult

__all__ = [
    "CUT_SHORT",
    "ELIDED",
    "MAX_RUN_TOOL_CHARS",
    "MAX_TOOL_CALLS_PER_TURN",
    "MAX_TURNS_LIMIT",
    "MODEL_TAG",
    "PROCESS_DEFAULTS",
    "AttrDict",
    "ChatStream",
    "ChunkStream",
    "ToolRunnerLike",
    "process_options",
    "run_chat",
    "weave",
]

log = logging.getLogger("glosa.chat")

# finish_reasons of an answer the model stopped short of finishing.
CUT_SHORT = ("length", "content_filter", "max_tokens", "refusal", "model_context_window_exceeded")

# show_process defaults for the woven text view.
PROCESS_DEFAULTS: Mapping[str, Any] = {
    "thinking": True,
    "tool_call": True,
    "tool_result": True,
    "max_chars": 200,
}

MAX_TURNS_LIMIT = 100

# Bounds on what one answer may pull into the conversation, so a hostile or
# prompt-injected model cannot grow the history (re-sent every turn) without
# limit: tool calls run per model turn, and tool output characters per run.
# Calls past either bound get an error result instead of running.
MAX_TOOL_CALLS_PER_TURN = 32
MAX_RUN_TOOL_CHARS = 2_000_000

# The key glosa adds to each assistant message it returns: the model that wrote it.
MODEL_TAG = "model"

# What an older tool result is replaced with when max_context_chars is exceeded.
ELIDED = "[elided to save context; call the tool again if you need it]"

# extra_body keys that have their own argument: refused unless given as None
# (which removes the field, e.g. a backend default) with the argument unset.
_ARGUMENT_KEYS = ("reasoning_effort", "temperature", "top_p", "max_tokens", "prompt_cache_key")
# extra_body keys never allowed: glosa sets these itself.
_FORBIDDEN_BODY_KEYS = RESERVED_BODY_KEYS | {"doc_id"}

# Assistant fields replayed to any model; every other field (reasoning traces
# and provider extras) goes back only to the model that wrote it.
_STANDARD_ASSISTANT_KEYS = frozenset(
    {"role", "content", "tool_calls", "name", "refusal", MODEL_TAG}
)

_TOO_MANY_CALLS = json.dumps(
    {
        "error": f"Only the first {MAX_TOOL_CALLS_PER_TURN} tool calls of a turn are run.",
        "errorCode": "TOO_MANY_TOOL_CALLS",
        "next_steps": {
            "summary": "Repeat the calls you still need in the next turn, fewer at a time.",
            "options": [],
        },
    }
)
_BUDGET_SPENT = json.dumps(
    {
        "error": "The tool output budget for this answer is used up.",
        "errorCode": "TOOL_BUDGET_EXHAUSTED",
        "next_steps": {
            "summary": "Answer from what you already have; do not call more tools.",
            "options": [],
        },
    }
)

_TOOL_FAILURE = json.dumps(
    {
        "error": "The tool failed with an internal error.",
        "errorCode": "INTERNAL_ERROR",
        "next_steps": {
            "summary": "Try the call again once, or answer from what you already have.",
            "options": [],
        },
    }
)

# Fields of the OpenAI chat.completion / chunk / message / usage types: on an
# AttrDict they read None when absent (as the official objects do); any other
# missing name raises AttributeError.
_OPTIONAL_FIELDS = frozenset(
    {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
        "messages",
        "system_fingerprint",
        "service_tier",
        "index",
        "message",
        "delta",
        "finish_reason",
        "logprobs",
        "role",
        "content",
        "refusal",
        "annotations",
        "audio",
        "function_call",
        "tool_calls",
        "tool_call_id",
        "reasoning_content",
        "reasoning",
        "type",
        "function",
        "name",
        "arguments",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
        "cached_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "audio_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
        "request_usage_entries",
    }
)
_MAX_WRAP_DEPTH = 64
_SIZE_DEPTH = 8


class ToolRunnerLike(Protocol):
    """What :func:`run_chat` needs from a tool runner (``glosa.tools.ToolRunner``)."""

    @property
    def specs(self) -> list[dict[str, Any]]: ...

    def call(self, name: str, arguments: str | dict[str, Any] | None) -> str: ...


# --------------------------------------------------------------------------- AttrDict


def _wrap(value: Any, depth: int) -> Any:
    """Copy dicts (to AttrDict) and lists inside ``value``, up to a fixed depth."""
    if depth >= _MAX_WRAP_DEPTH:
        return value
    if isinstance(value, Mapping):
        out = AttrDict.__new__(AttrDict)
        for key, item in value.items():
            dict.__setitem__(out, key, _wrap(item, depth + 1))
        return out
    if isinstance(value, list):
        return [_wrap(item, depth + 1) for item in value]
    return value


class AttrDict(dict):  # type: ignore[type-arg]
    """A dict that also reads by attribute, recursively: ``r.choices[0].message.content``.

    Nested dicts (also inside lists) become AttrDicts when the AttrDict is built
    or an item is set (``[]``, ``update``, ``setdefault``, ``|``, ``|=``), and
    ``copy()`` stays an AttrDict. It is still a plain dict for ``json.dumps``,
    ``==`` and ``r["choices"][0]["message"]``. A missing field of the OpenAI
    response types (``content``, ``usage``, ``tool_calls``, ...) reads None, as
    on the official objects; any other missing name raises AttributeError. The
    attribute view is read-only: write through the keys.
    """

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        for key, value in dict(*args, **kwargs).items():
            dict.__setitem__(self, key, _wrap(value, 1))

    def __setitem__(self, key: Any, value: Any) -> None:
        dict.__setitem__(self, key, _wrap(value, 1))

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        for key, value in dict(*args, **kwargs).items():
            dict.__setitem__(self, key, _wrap(value, 1))

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            dict.__setitem__(self, key, _wrap(default, 1))
        return self[key]

    def copy(self) -> AttrDict:
        """A shallow copy that is still an AttrDict."""
        out = AttrDict.__new__(AttrDict)
        dict.update(out, self)
        return out

    def __or__(self, other: Any) -> AttrDict:
        if not isinstance(other, Mapping):
            return NotImplemented
        out = self.copy()
        out.update(other)
        return out

    def __ror__(self, other: Any) -> AttrDict:
        if not isinstance(other, Mapping):
            return NotImplemented
        out = AttrDict(other)
        out.update(self)
        return out

    def __ior__(self, other: Any) -> AttrDict:  # type: ignore[override,misc]
        self.update(other)
        return self

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            if name in _OPTIONAL_FIELDS:
                return None
            raise AttributeError(f"{type(self).__name__} has no field {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"attributes are a read-only view; set [{name!r}] instead")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"attributes are a read-only view; delete [{name!r}] instead")

    def __dir__(self) -> list[str]:
        keys = [k for k in self if isinstance(k, str) and k.isidentifier()]
        return sorted(set(super().__dir__()) | set(keys))


# --------------------------------------------------------------------------- validation


def _invalid(message: str) -> InvalidInputError:
    return InvalidInputError(message)


def _system_text(content: Any) -> str:
    """Text of a system/developer row: a string, or text parts joined with newlines."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)) and content:
        texts = [part.get("text") if isinstance(part, Mapping) else None for part in content]
        if all(isinstance(t, str) for t in texts):
            return "\n".join(texts)  # type: ignore[arg-type]
    raise _invalid("system and developer message content must be a string or a list of text parts")


def _content_parts(content: Any, role: str) -> list[dict[str, Any]]:
    """Validate a list of content parts (shallow copies)."""
    if not content:
        raise _invalid(f"{role} message content must not be an empty list")
    out: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, Mapping) or not isinstance(part.get("type"), str):
            raise _invalid(f"{role} message content parts must be dicts with a string 'type'")
        kind = part["type"]
        if kind == "text" and not isinstance(part.get("text"), str):
            raise _invalid("a text content part needs a string 'text'")
        if kind == "refusal" and not isinstance(part.get("refusal"), str):
            raise _invalid("a refusal content part needs a string 'refusal'")
        out.append(dict(part))
    return out


def _content(message: Mapping[str, Any], role: str, *, allow_none: bool = False) -> Any:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if content is None and allow_none:
        return None
    if isinstance(content, (list, tuple)):
        return _content_parts(content, role)
    raise _invalid(f"{role} message content must be a string or a list of content parts")


def _name(message: Mapping[str, Any], out: dict[str, Any]) -> None:
    name = message.get("name")
    if name is None:
        return
    if not isinstance(name, str):
        raise _invalid("message 'name' must be a string")
    if name:
        out["name"] = name


def _tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Validated, normalized copies of an assistant message's tool_calls."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise _invalid("assistant tool_calls must be a list")
    out: list[dict[str, Any]] = []
    for tc in raw:
        if not isinstance(tc, Mapping):
            raise _invalid("each tool call must be a dict")
        call_id = tc.get("id")
        if not isinstance(call_id, str) or not call_id:
            raise _invalid("each tool call needs a non-empty string 'id'")
        if tc.get("type", "function") != "function":
            raise _invalid("only tool calls of type 'function' are supported")
        fn = tc.get("function")
        if not isinstance(fn, Mapping):
            raise _invalid("each tool call needs a 'function' dict")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise _invalid("each tool call needs a non-empty function 'name'")
        args = fn.get("arguments")
        if args is None:
            args = "{}"
        elif isinstance(args, Mapping):
            try:
                args = json.dumps(dict(args), ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                raise _invalid("tool call arguments must be JSON-serializable") from None
        elif not isinstance(args, str):
            raise _invalid("tool call 'arguments' must be a JSON string")
        out.append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
        )
    return out


def _route_free(model: str) -> str:
    # pageindex tagged messages with its LiteLLM route ("openai/<name>", "litellm/<name>").
    return model.strip().removeprefix("litellm/").removeprefix("openai/")


def _same_model(tag: str, model: str) -> bool:
    """Whether an assistant message's ``model`` tag names the model being called."""
    return tag.strip() == model or _route_free(tag) == _route_free(model)


def _assistant(message: Mapping[str, Any], model: str) -> dict[str, Any]:
    """An assistant row for replay; extra fields only when it names this model."""
    content = _content(message, "assistant", allow_none=True)
    calls = _tool_calls(message.get("tool_calls"))
    refusal = message.get("refusal")
    if refusal is not None and not isinstance(refusal, str):
        raise _invalid("assistant 'refusal' must be a string")
    if content is None and not calls and refusal is None:
        raise _invalid("an assistant message needs content, a refusal or tool_calls")
    out: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        out["tool_calls"] = calls
    _name(message, out)
    if refusal is not None:
        out["refusal"] = refusal
    tag = message.get(MODEL_TAG)
    if isinstance(tag, str) and _same_model(tag, model):
        for key, value in message.items():
            if key not in _STANDARD_ASSISTANT_KEYS and isinstance(key, str) and value is not None:
                out[key] = value
    return out


def _split_messages(messages: Any, model: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate the caller's messages: (hoisted system texts, history to send)."""
    if isinstance(messages, str):
        if not messages.strip():
            raise _invalid("messages must be a non-empty string or a list of message dicts")
        return [], [{"role": "user", "content": messages}]
    if not isinstance(messages, (list, tuple)) or not messages:
        raise _invalid("messages must be a non-empty string or a list of message dicts")
    system: list[str] = []
    history: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping) or not isinstance(message.get("role"), str):
            raise _invalid("each message must be a dict with a string 'role'")
        role = message["role"]
        if role in ("system", "developer"):
            text = _system_text(message.get("content"))
            if text.strip():
                system.append(text)
        elif role == "user":
            row: dict[str, Any] = {"role": "user", "content": _content(message, "user")}
            _name(message, row)
            history.append(row)
        elif role == "assistant":
            history.append(_assistant(message, model))
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise _invalid("a tool message needs a non-empty string 'tool_call_id'")
            row = {"role": "tool", "tool_call_id": call_id, "content": _content(message, "tool")}
            _name(message, row)
            history.append(row)
        else:
            raise _invalid(f"unsupported message role {clip(repr(role), 40)}")
    if not any(m["role"] in ("user", "assistant") for m in history):
        raise _invalid("messages must contain a user or assistant message")
    return system, history


def process_options(show_process: Any) -> dict[str, Any] | None:
    """Normalize ``show_process``: True/None are the defaults, False is answer-only (None)."""
    if show_process is None or show_process is True:
        return dict(PROCESS_DEFAULTS)
    if show_process is False:
        return None
    if not isinstance(show_process, Mapping):
        raise _invalid(
            "show_process must be True, False, or a dict with the keys thinking / tool_call / "
            "tool_result (bools) and max_chars (int)"
        )
    unknown = sorted(repr(k) for k in show_process if k not in PROCESS_DEFAULTS)
    if unknown:
        raise _invalid(
            f"unknown show_process keys: {clip(', '.join(unknown), 200)}; valid keys: "
            "thinking, tool_call, tool_result, max_chars"
        )
    options = {**PROCESS_DEFAULTS, **show_process}
    for key in ("thinking", "tool_call", "tool_result"):
        if not isinstance(options[key], bool):
            raise _invalid(f"show_process[{key!r}] must be a bool")
    cap = options["max_chars"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise _invalid("show_process['max_chars'] must be a positive int")
    return options


def _number(name: str, value: Any, lo: float, hi: float) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _invalid(f"{name} must be a finite number")
    if not lo <= value <= hi:
        raise _invalid(f"{name} must be between {lo} and {hi}")
    return value


def _opt_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty string")
    return value


def _check_extra_body(extra_body: Any, explicit: Mapping[str, Any]) -> dict[str, Any] | None:
    if extra_body is None:
        return None
    if not isinstance(extra_body, Mapping):
        raise _invalid("extra_body must be a dict of request fields")
    if not all(isinstance(k, str) for k in extra_body):
        raise _invalid("extra_body keys must be strings")
    forbidden = sorted(k for k in extra_body if k in _FORBIDDEN_BODY_KEYS)
    if forbidden:
        raise _invalid(
            f"extra_body cannot carry {', '.join(forbidden)}: glosa sets the model, messages, "
            "tools and streaming itself (extend the prompt with instructions= or a system "
            "message, pass the conversation as messages, choose documents with doc_id=, "
            "and set the server and key with backend=)"
        )
    dup = sorted(
        k
        for k in _ARGUMENT_KEYS
        if k in extra_body and (extra_body[k] is not None or explicit.get(k) is not None)
    )
    if dup:
        raise _invalid(
            f"extra_body cannot carry {', '.join(dup)}: use {' / '.join(k + '=' for k in dup)} "
            "instead (only a None value, to drop a backend default, is accepted)"
        )
    return dict(extra_body)


def _check_extra_headers(extra_headers: Any) -> dict[str, str] | None:
    """Validate now, by the HTTP client's own rules, so a lazy stream fails at chat()."""
    if extra_headers is None:
        return None
    if not isinstance(extra_headers, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in extra_headers.items()
    ):
        raise _invalid("extra_headers must be a dict of str to str")
    from .llm.http import _check_header  # loaded already: the caller holds an LLMClient

    for name, value in extra_headers.items():
        _check_header(name, value, "extra_headers")  # ConfigError, never echoing the value
    return dict(extra_headers)


# --------------------------------------------------------------------------- helpers


def _size(obj: Any, depth: int = 0) -> int:
    """Approximate characters of a message: the lengths of its string values."""
    if isinstance(obj, str):
        return len(obj)
    if depth >= _SIZE_DEPTH:
        return 0
    if isinstance(obj, Mapping):
        return sum(_size(v, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_size(v, depth + 1) for v in obj)
    return 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p["text"] for p in content if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        )
    return ""


def _parse_arguments(raw: str) -> dict[str, Any] | str:
    """Tool-call arguments for events: the decoded object, else the raw string."""
    if not raw:
        return raw
    try:
        value = loads_bounded(raw)
    except (ValueError, RecursionError):
        return raw
    return value if isinstance(value, dict) else raw


def _output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return str(output)


def _max_turns_error(max_turns: int) -> GlosaError:
    return GlosaError(
        f"The agent did not finish within max_turns ({max_turns}). Raise max_turns, or "
        "narrow the question.",
        code="MAX_TURNS",
    )


def _cut_short_error(finish_reason: str) -> GlosaError:
    return GlosaError(
        f"The model stopped before finishing its answer (finish_reason {finish_reason!r}). "
        'protocol="chat_completions" returns such an answer marked by its finish_reason.',
        code="CUT_SHORT",
    )


# --------------------------------------------------------------------------- the run


class _Run:
    """One chat run: the message list, the loop and its accounting (internal)."""

    __slots__ = (
        "_handle",
        "_started",
        "answer",
        "cancelled",
        "finish_reason",
        "finished",
        "kwargs",
        "llm",
        "max_context_chars",
        "max_turns",
        "model",
        "prefix",
        "runner",
        "tool_chars",
        "usage",
        "work",
    )

    def __init__(
        self,
        *,
        llm: LLMClient,
        runner: ToolRunnerLike,
        model: str,
        work: list[dict[str, Any]],
        max_turns: int,
        max_context_chars: int | None,
        kwargs: dict[str, Any],
    ) -> None:
        self.llm = llm
        self.runner = runner
        self.model = model
        self.work = work
        self.prefix = len(work)  # messages before this index are not part of the transcript
        self.max_turns = max_turns
        self.max_context_chars = max_context_chars
        self.usage = Usage(keep_entries=True)
        self.tool_chars = 0  # tool output characters added this run
        self.kwargs = kwargs
        self.answer: str | None = None
        self.finish_reason: str | None = None
        self.finished = False
        self.cancelled = False
        self._handle: StreamHandle | None = None
        self._started = False

    def cancel(self) -> None:
        """Stop the run: no further model calls or tool calls; close the in-flight stream.

        Safe to call from another thread.
        """
        self.cancelled = True
        handle = self._handle
        if handle is not None:
            handle.close()

    def transcript(self) -> list[dict[str, Any]]:
        """The run's new messages as last sent, each assistant message tagged with the model."""
        return [
            {**m, MODEL_TAG: self.model} if m.get("role") == "assistant" else m
            for m in self.work[self.prefix :]
        ]

    def _partial(self) -> str:
        texts = (
            _text_of(m.get("content"))
            for m in self.work[self.prefix :]
            if m.get("role") == "assistant"
        )
        return "\n\n".join(t for t in texts if t)

    def _elide(self) -> None:
        """Replace the oldest tool results with :data:`ELIDED` until the messages fit.

        The trailing tool results (those of the latest turn) are never elided.
        """
        limit = self.max_context_chars
        if limit is None:
            return
        work = self.work
        sizes = [_size(m) for m in work]
        total = sum(sizes)
        if total <= limit:
            return
        end = len(work)
        while end and work[end - 1].get("role") == "tool":
            end -= 1
        elided = 0
        for i in range(end):
            if total <= limit:
                break
            m = work[i]
            if m.get("role") != "tool" or m.get("content") == ELIDED:
                continue
            stub = {"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": ELIDED}
            if "name" in m:
                stub["name"] = m["name"]
            saved = sizes[i] - _size(stub)
            if saved <= 0:
                continue
            work[i] = stub
            sizes[i] -= saved
            total -= saved
            elided += 1
        if elided:
            log.debug("elided %d older tool result(s) to fit max_context_chars", elided)

    def _call_tool(self, name: str, arguments: str) -> str:
        try:
            output = self.runner.call(name, arguments)
        except Exception as exc:  # the runner should never raise; keep the loop alive
            if is_foreign(exc):
                raise
            log.warning(
                "tool %s raised %s; the model gets an error result",
                clip(repr(name), 60),
                type(exc).__name__,
            )
            return _TOOL_FAILURE
        return output if isinstance(output, str) else _output_text(output)

    def events(
        self, *, streaming: bool, raise_cut_short: bool
    ) -> Generator[dict[str, Any], None, None]:
        """Run the loop. With ``streaming``, yield the typed events and a final ``done`` event.

        Without ``streaming`` each turn is a non-streamed request and nothing is
        yielded; the caller drains the generator and reads :attr:`answer`.
        Closing the generator closes the in-flight HTTP stream.
        """
        if self._started:
            raise GlosaError("this chat run was already consumed")
        self._started = True
        try:
            for turn in range(1, self.max_turns + 1):
                if self.cancelled:
                    return
                self._elide()
                result: ChatResult | None
                if streaming:
                    handle = self.llm.stream(list(self.work), **self.kwargs)
                    self._handle = handle
                    try:
                        if self.cancelled:
                            return
                        for ev in handle:
                            kind = ev.get("type")
                            if kind == "content":
                                if ev["text"]:
                                    yield {"type": "answer", "delta": ev["text"]}
                            elif kind == "reasoning":
                                if ev["text"]:
                                    yield {"type": "thinking", "delta": ev["text"]}
                            if self.cancelled:
                                return
                    except Exception:
                        if self.cancelled:  # closed under the read: it stopped, it did not fail
                            return
                        raise
                    finally:
                        self._handle = None
                        handle.close()
                    result = handle.result
                    if result is None:
                        if self.cancelled:
                            return
                        raise LLMError("LLM request failed: the stream ended without a reply")
                else:
                    result = self.llm.complete(list(self.work), **self.kwargs)
                if self.cancelled:
                    return
                self.finish_reason = result.finish_reason
                self.work.append(result.message)
                calls = result.tool_calls
                if not calls:
                    self.answer = result.content
                    if raise_cut_short and result.finish_reason in CUT_SHORT:
                        err = _cut_short_error(result.finish_reason)
                        err.partial_answer = result.content
                        raise err
                    self.finished = True
                    if streaming:
                        yield {
                            "type": "done",
                            "usage": self.usage.to_dict(),
                            "finish_reason": self.finish_reason or "stop",
                            "messages": self.transcript(),
                        }
                    return
                log.debug("chat turn %d/%d: %d tool call(s)", turn, self.max_turns, len(calls))
                for position, tc in enumerate(calls):
                    if self.cancelled:
                        return
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    arguments = fn.get("arguments") or ""
                    call_id = tc.get("id") or ""
                    if streaming:
                        yield {
                            "type": "tool_call",
                            "call_id": call_id,
                            "name": name or "tool",
                            "arguments": _parse_arguments(arguments),
                        }
                        if self.cancelled:
                            return
                    if position >= MAX_TOOL_CALLS_PER_TURN:
                        output = _TOO_MANY_CALLS
                    elif self.tool_chars >= MAX_RUN_TOOL_CHARS:
                        output = _BUDGET_SPENT
                    else:
                        output = self._call_tool(name, arguments)
                        self.tool_chars += len(output)
                    self.work.append({"role": "tool", "tool_call_id": call_id, "content": output})
                    if self.cancelled:  # closed while the tool ran (e.g. from another thread)
                        return
                    if streaming:
                        yield {
                            "type": "tool_result",
                            "call_id": call_id,
                            "name": name or "tool",
                            "output": output,
                        }
            err = _max_turns_error(self.max_turns)
            err.partial_answer = self._partial()
            raise err
        except GlosaError as err:
            if err.usage is None:
                err.usage = self.usage.to_dict()
            raise


# --------------------------------------------------------------------------- views


class _Gate:
    """Serializes advancing a stream's generator with closing it.

    ``with gate:`` is held while the run advances, so a close() from another
    thread never closes the generator under a running next() (which would
    raise "generator already executing" in one thread or the other). Advancing
    the stream from inside its own run (a tool reading it) raises instead of
    deadlocking.
    """

    __slots__ = ("_lock", "_owner")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: int | None = None

    def __enter__(self) -> None:
        me = threading.get_ident()
        if self._owner == me:
            raise GlosaError(
                "A chat stream cannot be read from inside its own run.", code="STREAM_REENTRY"
            )
        self._lock.acquire()
        self._owner = me

    def __exit__(self, *exc: object) -> None:
        self._owner = None
        self._lock.release()

    def close_idle(self, gen: Generator[Any, None, None] | None) -> bool:
        """Close ``gen`` (None: nothing to close) unless a next() is running.

        Returns False when one is running (another thread, or a tool calling
        close() mid-run); the caller then stops it through the run's cancel.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if gen is not None:
                gen.close()  # its cleanup closes the HTTP stream, in this thread
        finally:
            self._lock.release()
        return True


def weave(
    events: Iterator[dict[str, Any]], options: Mapping[str, Any] | None
) -> Generator[str, None, None]:
    """Render typed chat events as display text.

    A ``[thinking] `` section per thinking burst, a ``[tool_call] name args``
    line per call with its ``[tool_result] name: out`` line, and the answer
    unlabeled; sections are separated by a blank line and long values are
    clipped to ``options["max_chars"]``. ``options=None`` yields the answer
    deltas only. Closing this generator closes ``events``.
    """
    try:
        if options is None:
            for ev in events:
                if ev.get("type") == "answer":
                    yield ev["delta"]
            return
        section: str | None = None  # the open flowing section: thinking/answer/tool
        opened = False  # anything yielded yet (the first section takes no gap)
        cap = options["max_chars"]
        last_call: Any = None  # the [tool_call] line still open for nesting
        call_args: dict[Any, str] = {}  # call_id -> clipped arguments, to label orphans

        def enter(kind: str, label: str = "") -> str:
            nonlocal section, opened
            gap = "\n\n" if opened else ""
            opened = True
            section = kind
            return gap + label

        for ev in events:
            kind = ev.get("type")
            if kind == "answer":
                head = enter("answer") if section != "answer" else ""
                yield head + ev["delta"]
            elif kind == "thinking":
                if not options["thinking"]:
                    continue
                head = enter("thinking", "[thinking] ") if section != "thinking" else ""
                yield head + ev["delta"]
            elif kind == "tool_call":
                arguments = ev["arguments"]
                if not isinstance(arguments, str):
                    arguments = _output_text(arguments)
                clipped = clip(arguments, cap)
                call_args[ev["call_id"]] = clipped  # even with call lines hidden
                if not options["tool_call"]:
                    continue
                last_call = ev["call_id"]
                line = f"[tool_call] {ev['name']} {clipped}"
                yield enter("tool") + line.rstrip()
            elif kind == "tool_result":
                if not options["tool_result"]:
                    continue
                out = clip(_output_text(ev["output"]), cap)
                if section == "tool" and ev["call_id"] == last_call:
                    yield f"\n[tool_result] {ev['name']}: {out}"  # under its own call line
                else:
                    # call lines hidden: standalone, arguments echoed to say whose result it is
                    args = call_args.get(ev["call_id"], "")
                    head = f"[tool_result] {ev['name']} {args}".rstrip()
                    gap = "\n" if section == "tool" and last_call is None else enter("tool")
                    yield f"{gap}{head}: {out}"
                last_call = None
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            close()  # cancel the underlying run on abandonment


class ChatStream:
    """``chat(stream=True)``: one lazy chat run, consumed through exactly one view.

    Iterate it for text pieces (the woven display with ``show_process``, else
    the answer deltas), or iterate :attr:`events` for typed dicts. Nothing is
    sent until the first item is requested. Consuming one view and then the
    other raises :class:`~glosa.errors.GlosaError`; call chat() again instead.
    :meth:`close` (also from another thread) closes the in-flight HTTP stream
    and ends iteration; no further model or tool calls are made.

    A cut-short answer (``finish_reason`` in :data:`CUT_SHORT`) raises
    GlosaError after its text was delivered, with ``partial_answer`` and
    ``usage``. Built by chat(); not meant to be constructed directly.
    """

    __slots__ = ("_closed", "_gate", "_it", "_options", "_run", "_view")

    def __init__(self, run: _Run, options: Mapping[str, Any] | None) -> None:
        self._run = run
        self._options = options
        self._view: str | None = None
        self._it: Generator[Any, None, None] | None = None
        self._closed = False
        self._gate = _Gate()

    def _claim(self, view: str) -> None:
        if self._view is not None and self._view != view:
            raise GlosaError(
                f"This chat stream is being consumed as {self._view}; one run serves one view. "
                "Call chat() again for the other.",
                code="STREAM_VIEW",
            )
        self._view = view

    def __iter__(self) -> ChatStream:
        return self

    def __next__(self) -> str:
        self._claim("text")
        with self._gate:
            it = self._it
            if it is None:
                if self._closed:
                    raise StopIteration
                it = self._it = weave(
                    self._run.events(streaming=True, raise_cut_short=True), self._options
                )
            return next(it)  # type: ignore[no-any-return]

    @property
    def events(self) -> Iterator[dict[str, Any]]:
        """The run as typed event dicts.

        ``{"type": "thinking"|"answer", "delta"}``, ``{"type": "tool_call",
        "call_id", "name", "arguments"}`` (a dict when the arguments are a JSON
        object, else the raw string), ``{"type": "tool_result", "call_id",
        "name", "output"}`` (never clipped), and finally ``{"type": "done",
        "usage", "finish_reason", "messages"}``. Reading this attribute claims
        nothing; iterating it does. Dropping a partly consumed iterator does not
        stop the run: read ``.events`` again to continue.
        """
        return self._consume()

    def _consume(self) -> Generator[dict[str, Any], None, None]:
        self._claim("events")
        # No `yield from`: a dropped handle must not close the run. The gate is
        # never held across a yield, so a dropped handle cannot keep it either.
        while True:
            with self._gate:
                it = self._it
                if it is None:
                    if self._closed:
                        return
                    it = self._it = self._run.events(streaming=True, raise_cut_short=True)
                try:
                    ev = next(it)
                except StopIteration:
                    return
            yield ev

    def close(self) -> None:
        """Stop the run and close the in-flight HTTP stream (idempotent, thread-safe).

        From another thread, a read that is already streaming is interrupted at
        once. A request still waiting for the server's response headers (a
        reasoning model thinking before its first byte) cannot be interrupted:
        that next() returns as soon as the headers arrive, or when the backend's
        read ``timeout`` expires, and the run then stops without further calls.
        """
        self._closed = True
        self._run.cancelled = True  # no further model or tool calls
        if not self._gate.close_idle(self._it):
            self._run.cancel()  # a next() is running: close its HTTP stream under it

    def __enter__(self) -> ChatStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def usage(self) -> dict[str, Any]:
        """Usage of the model calls finished so far (with ``request_usage_entries``)."""
        return self._run.usage.to_dict()

    @property
    def finish_reason(self) -> str | None:
        """The latest reply's finish_reason (None before the first reply)."""
        return self._run.finish_reason

    @property
    def messages(self) -> list[dict[str, Any]] | None:
        """The run's new messages for follow-up turns, once it finished; else None."""
        return self._run.transcript() if self._run.finished else None

    def __repr__(self) -> str:
        state = "closed" if self._closed else ("done" if self._run.finished else "open")
        return f"<ChatStream view={self._view} {state}>"


def _chunks(run: _Run, model: str, chat_id: str, created: int) -> Generator[AttrDict, None, None]:
    def chunk(delta: dict[str, Any], finish: str | None = None) -> AttrDict:
        return AttrDict(
            {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )

    events = run.events(streaming=True, raise_cut_short=False)
    done: dict[str, Any] | None = None
    try:
        # First yield inside the try: a consumer that stops here still closes the run.
        yield chunk({"role": "assistant", "content": ""})
        for ev in events:
            kind = ev["type"]
            if kind == "answer":
                yield chunk({"content": ev["delta"]})
            elif kind == "done":
                done = ev
    finally:
        events.close()
    if done is None:  # cancelled
        return
    yield chunk({}, done["finish_reason"])
    yield AttrDict(
        {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": done["usage"],
            "messages": done["messages"],
        }
    )


class ChunkStream:
    """``chat(protocol="chat_completions", stream=True)``: an iterator of chunk AttrDicts.

    The first chunk's delta is ``{"role": "assistant", "content": ""}``; then
    every assistant text delta of every turn; then a chunk with the
    ``finish_reason``; then a closing chunk with ``choices: []``, ``usage`` and
    ``messages``. Lazy (nothing is sent before the second chunk is requested).
    :meth:`close` (also from another thread) closes the in-flight HTTP stream.
    """

    __slots__ = ("_gate", "_gen", "_run")

    def __init__(self, run: _Run, model: str) -> None:
        self._run = run
        self._gen = _chunks(run, model, "chatcmpl-" + uuid.uuid4().hex, int(time.time()))
        self._gate = _Gate()

    def __iter__(self) -> ChunkStream:
        return self

    def __next__(self) -> AttrDict:
        with self._gate:
            return next(self._gen)

    def close(self) -> None:
        """Stop the run and close the in-flight HTTP stream (idempotent, thread-safe).

        From another thread, a read that is already streaming is interrupted at
        once. A request still waiting for the server's response headers (a
        reasoning model thinking before its first byte) cannot be interrupted:
        that next() returns as soon as the headers arrive, or when the backend's
        read ``timeout`` expires, and the run then stops without further calls.
        """
        self._run.cancelled = True  # no further model or tool calls
        if not self._gate.close_idle(self._gen):
            self._run.cancel()  # a next() is running: close its HTTP stream under it

    def __enter__(self) -> ChunkStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _envelope(run: _Run, model: str) -> AttrDict:
    return AttrDict(
        {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": run.answer or ""},
                    "finish_reason": run.finish_reason or "stop",
                }
            ],
            "usage": run.usage.to_dict(),
            "messages": run.transcript(),
        }
    )


# --------------------------------------------------------------------------- entry point


def _cache_key(*start: Any) -> str | None:
    """A key for a conversation, from what every one of its requests starts with."""
    try:
        text = json.dumps(start, sort_keys=True, default=str)
    except (TypeError, ValueError, RecursionError):
        return None  # what cannot be sent at all is refused when the request is built
    return "glosa-" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def run_chat(
    messages: str | list[dict[str, Any]],
    *,
    llm: LLMClient,
    runner: ToolRunnerLike,
    model: str,
    system_prompt: str,
    targeting: str | None = None,
    stream: bool = False,
    protocol: str | None = None,
    show_process: bool | Mapping[str, Any] | None = None,
    max_turns: int = 10,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    extra_body: Mapping[str, Any] | None = None,
    max_context_chars: int | None = None,
    prompt_cache_key: str | None = None,
) -> str | ChatStream | AttrDict | ChunkStream:
    """Answer ``messages`` with the model driving ``runner``'s tools.

    Args:
        messages: one user message, or an OpenAI-style message list (system
            and developer rows are hoisted into the system prompt; assistant
            rows returned earlier in ``messages`` can be replayed as they are).
        llm: the chat-lane :class:`~glosa.llm.LLMClient`.
        runner: a tool runner (``.specs`` and ``.call(name, arguments) -> str``).
        model: the chat model, sent verbatim.
        system_prompt: the managed system prompt.
        targeting: the document targeting block, sent as the first user message.
        stream: return a :class:`ChatStream` (or a :class:`ChunkStream` with the protocol).
        protocol: None, or ``"chat_completions"`` for the OpenAI envelope / chunks.
        show_process: woven display options for the text view (stream only).
        max_turns: the most model calls in the run (1..100).
        max_context_chars: when the messages exceed this many characters, the
            oldest tool results are elided before the next call.
        prompt_cache_key: helps the server to reuse its work on the start of the
            conversation. By default a hash that stays the same for all its turns.

    Validation runs now; a stream starts on its first item. Raises
    :class:`~glosa.errors.InvalidInputError` for malformed input, and
    :class:`~glosa.errors.GlosaError` (with ``usage``) when the run fails,
    exceeds ``max_turns``, or (answer lane) ends cut short.
    """
    if protocol not in (None, "chat_completions"):
        raise _invalid("protocol must be None or 'chat_completions'")
    if not isinstance(stream, bool):
        raise _invalid("stream must be a bool")
    if show_process is None or show_process is False:
        options = (
            process_options(True) if stream and protocol is None and show_process is None else None
        )
    else:
        options = process_options(show_process)  # a bad value fails first
        if protocol is not None:
            raise _invalid(
                "show_process weaves the text stream; with protocol='chat_completions' the "
                "return is the protocol's own chunks: drop show_process, or drop protocol"
            )
        if not stream:
            raise _invalid(
                "show_process shows the run as it happens and requires stream=True; only "
                "show_process=False (or None) means off"
            )
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("model must be a non-empty string")
    model = model.strip()
    if isinstance(max_turns, bool) or not isinstance(max_turns, int):
        raise _invalid("max_turns must be a positive integer")
    if not 1 <= max_turns <= MAX_TURNS_LIMIT:
        raise _invalid(f"max_turns must be between 1 and {MAX_TURNS_LIMIT}")
    if max_context_chars is not None and (
        isinstance(max_context_chars, bool)
        or not isinstance(max_context_chars, int)
        or max_context_chars < 1
    ):
        raise _invalid("max_context_chars must be a positive integer")
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise _invalid("system_prompt must be a string")
    if targeting is not None and not isinstance(targeting, str):
        raise _invalid("targeting must be a string")
    _number("temperature", temperature, 0.0, 2.0)
    _number("top_p", top_p, 0.0, 1.0)
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
    ):
        raise _invalid("max_tokens must be a positive integer")
    reasoning_effort = _opt_str("reasoning_effort", reasoning_effort)
    prompt_cache_key = _opt_str("prompt_cache_key", prompt_cache_key)
    body = _check_extra_body(
        extra_body,
        {
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "prompt_cache_key": prompt_cache_key,
        },
    )
    if prompt_cache_key is not None:
        body = {**(body or {}), "prompt_cache_key": prompt_cache_key}
    headers = _check_extra_headers(extra_headers)
    if not callable(getattr(runner, "call", None)):
        raise _invalid("runner must have a call(name, arguments) method")
    specs = getattr(runner, "specs", None)
    if specs is not None and not isinstance(specs, (list, tuple)):
        raise _invalid("runner.specs must be a list of tool specs")

    hoisted, history = _split_messages(messages, model)
    work: list[dict[str, Any]] = []
    system = "\n\n".join(t for t in (system_prompt or "", *hoisted) if t.strip())
    if system:
        work.append({"role": "system", "content": system})
    if targeting and targeting.strip():
        work.append({"role": "user", "content": targeting})
    work.extend(history)

    if "prompt_cache_key" not in (body or {}):
        key = _cache_key(model, system, targeting, history[0] if history else None)
        if key is not None:
            body = {**(body or {}), "prompt_cache_key": OwnValue(key)}

    kwargs: dict[str, Any] = {
        "model": model,
        "tools": list(specs) if specs else None,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "extra_body": body,
        "extra_headers": headers,
    }
    run = _Run(
        llm=llm,
        runner=runner,
        model=model,
        work=work,
        max_turns=max_turns,
        max_context_chars=max_context_chars,
        kwargs=kwargs,
    )
    run.kwargs["usage"] = run.usage

    if stream:
        if protocol is None:
            return ChatStream(run, options)
        return ChunkStream(run, model)
    for _ in run.events(streaming=False, raise_cut_short=protocol is None):
        pass
    if protocol is None:
        return run.answer or ""
    return _envelope(run, model)
