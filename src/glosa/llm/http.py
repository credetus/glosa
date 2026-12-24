# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Thread-safe Chat Completions client over httpx.

This is the only glosa module that uses httpx, and it imports it only when the
first request is made (constructing an :class:`LLMClient` stays cheap);
everything else reaches this module lazily through :mod:`glosa.llm`.

Security: requests never follow redirects, the API key and header values are
redacted from every error message, and nothing here logs request bodies,
headers or response bodies (debug logs carry the model, attempt and status only).
Response bodies are read as raw wire bytes and decoded here (identity, or one
gzip/deflate layer in bounded steps), so every size cap holds for the decoded
bytes; each attempt also has a wall-clock deadline (``Backend.total_timeout``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import threading
import time
import weakref
import zlib
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from .._version import __version__
from ..config import DEFAULT_LIMITS, RESERVED_BODY_KEYS, Backend, Limits, validate_base_url
from ..errors import (
    CallCancelled,
    ConfigError,
    GlosaError,
    InvalidInputError,
    LLMError,
    is_foreign,
)
from ..text import scrub_surrogates
from . import retry as _retry
from .json import loads_bounded
from .sse import (
    DONE,
    ChatResult,
    ResponseError,
    StreamAssembler,
    iter_sse_json,
    parse_completion,
    result_events,
)
from .usage import Usage

if TYPE_CHECKING:  # httpx is imported where a request needs it (see _http)
    import httpx

__all__ = ["ChatResult", "LLMClient", "RunClient", "StreamHandle"]

log = logging.getLogger("glosa.llm")

MAX_CONNECTIONS = 64  # the highest index.summary_concurrency
# The same number: httpcore closes an idle connection when all of them together, busy
# ones included, are more than it may keep.
MAX_KEEPALIVE_CONNECTIONS = MAX_CONNECTIONS
# Error bodies are read only this far (enough for any error message).
ERROR_BODY_BYTES = 64 * 1024
# A stream may carry this many times max_response_bytes on the wire (JSON
# framing per token is large); the assembled text itself is capped at 1x.
STREAM_WIRE_FACTOR = 8
# Resends when close() in another thread closed the pool just before a send.
MAX_REOPEN = 3
# Most bytes one zlib call may produce: a compressed body is decoded in steps
# this size, so memory stays within a cap plus one step whatever the ratio.
DECODE_STEP = 64 * 1024
# The content codings decoded here (one layer at most), with their zlib wbits.
# Anything else (br, zstd, compress, stacked codings) is refused.
_CODINGS = {"gzip": zlib.MAX_WBITS | 16, "x-gzip": zlib.MAX_WBITS | 16, "deflate": zlib.MAX_WBITS}

_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_BAD_HEADER_VALUE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
# Message framing and hop-by-hop headers belong to the transport. httpx keeps a
# caller's Content-Length even when the body differs, which would desync the
# connection, so these can never be set through backend or per-call headers.
_MANAGED_HEADERS = frozenset(
    {
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
    }
)


class _ClientRef(weakref.ref["LLMClient"]):
    """Compared by identity: a subclass of the client may define ``__eq__``, and has no hash then."""

    __slots__ = ()
    __eq__ = object.__eq__
    __hash__ = object.__hash__


#: Not a WeakSet: Python drops what a signal handler raises inside its callback.
_CLIENTS: set[_ClientRef] = set()


def _after_fork_in_child() -> None:
    # Pooled sockets belong to the parent: drop (never close) them in the child.
    for ref in list(_CLIENTS):
        client = ref()
        if client is not None:
            client._lock = threading.Lock()
            client._http_client = None
            client._cancelled = threading.Event()  # its lock may have been held at the fork


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _endpoint(base_url: str) -> str:
    """``{base_url}/chat/completions``, keeping any query string after the path."""
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/") + "/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _safe_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "..." if parts.query else "", ""))


def _check_header(name: Any, value: Any, where: str) -> None:
    if not isinstance(name, str) or not isinstance(value, str) or not _HEADER_NAME.match(name):
        raise ConfigError(f"{where} must map valid header names to string values")
    if name.lower() in _MANAGED_HEADERS:
        raise ConfigError(f"{where}: header {name!r} is managed by the HTTP client")
    if not value.isascii() or _BAD_HEADER_VALUE.search(value):
        raise ConfigError(
            f"{where}: header {name!r} has a non-ASCII or control character in its value"
        )


def _strip_message_fields(messages: Sequence[Any], fields: frozenset[str] | set[str]) -> list[Any]:
    """Shallow copy of ``messages`` with ``fields`` removed (only touched dicts are copied)."""
    out: list[Any] = []
    for m in messages:
        if isinstance(m, Mapping) and any(f in m for f in fields):
            m = {k: v for k, v in m.items() if k not in fields}
        out.append(m)
    return out


def _check_limit(name: str, value: Any, lo: float, hi: float, *, integer: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ConfigError(f"{name} must be {'an integer' if integer else 'a number'}")
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}")


class _Inflater:
    """Decodes one gzip or deflate content coding in bounded steps (internal).

    httpx decodes whatever Content-Encoding a server names, stacked codings
    included, and inflates each wire chunk whole before a caller sees a byte,
    so a 1 KB body can expand to gigabytes. Here zlib's ``max_length`` stops
    each call at :data:`DECODE_STEP` bytes and keeps the rest of the input in
    ``unconsumed_tail``: the caller checks its cap between steps.
    """

    __slots__ = ("_coding", "_head", "_obj")

    def __init__(self, coding: str) -> None:
        self._coding = coding
        self._obj = zlib.decompressobj(_CODINGS[coding])
        # deflate should be zlib-wrapped (RFC 9110), but some servers send raw
        # deflate: as httpx does, fall back to raw when the 2-byte zlib header
        # is invalid (bytes are held until two have arrived).
        self._head: bytes | None = b"" if coding == "deflate" else None

    @classmethod
    def for_response(cls, resp: httpx.Response) -> _Inflater | None:
        """The decoder for ``resp`` (None for identity); ResponseError when unsupported."""
        names = [
            v.strip().lower() for v in resp.headers.get_list("content-encoding", split_commas=True)
        ]
        names = [n for n in names if n and n != "identity"]
        if not names:
            return None
        if len(names) == 1 and names[0] in _CODINGS:
            return cls(names[0])
        shown = _retry.clean_text(", ".join(names), 60)
        raise ResponseError(
            "unsupported response encoding",
            f"Content-Encoding {shown!r} is not supported "
            "(glosa decodes identity or a single gzip or deflate layer)",
            status_code=resp.status_code,
        )

    def feed(self, data: bytes) -> Iterator[bytes]:
        """Decoded pieces of ``data``, each at most :data:`DECODE_STEP` bytes.

        Bytes after the end of the compressed stream are ignored (as httpx does).
        """
        if self._head is not None:
            data = self._head + data
            if len(data) < 2:
                self._head = data
                return
            self._head = None
            try:
                zlib.decompressobj().decompress(data[:2])
            except zlib.error:
                self._obj = zlib.decompressobj(-zlib.MAX_WBITS)
        obj = self._obj
        try:
            while not obj.eof:
                out = obj.decompress(data, DECODE_STEP)
                data = obj.unconsumed_tail
                if out:
                    yield out
                # A full step may leave output pending for input zlib already
                # took: go round again (with the tail, or with no new input).
                if not data and len(out) < DECODE_STEP:
                    break
        except zlib.error as exc:
            detail = _retry.clean_text(str(exc), 80)
            raise ResponseError(
                "invalid response", f"the {self._coding} body is corrupt ({detail})"
            ) from None


def _controls_thinking(fields: Mapping[str, Any], depth: int = 0) -> bool:
    """Whether the caller sets how much the model thinks, in whatever way the server
    calls it; glosa then adds no effort of its own."""
    for key, value in fields.items():
        if depth == 0 and key in ("messages", "tools", "response_format", "reasoning_effort"):
            continue
        name = str(key).lower()
        if "think" in name or "reason" in name or "effort" in name:
            return True
        if depth < 4 and isinstance(value, Mapping) and _controls_thinking(value, depth + 1):
            return True
    return False


class _Call:
    """Mutable state of one logical request across its attempts (internal)."""

    __slots__ = (
        "attempt",
        "body",
        "deadline",
        "dropped",
        "headers",
        "model",
        "own",
        "payload",
        "pending",
        "secrets",
        "stream",
    )

    def __init__(
        self,
        model: str,
        body: dict[str, Any],
        headers: list[tuple[str, str]],
        stream: bool,
        secrets: tuple[str, ...] = (),
    ) -> None:
        self.model = model
        self.body: dict[str, Any] | None = body
        self.headers = headers
        self.stream = stream
        self.secrets = secrets  # per-call header values to redact from messages
        self.attempt = 0  # retries spent on the ladder
        self.dropped: set[str] = set()  # optional fields not sent (memo + refusals)
        self.pending: set[str] = set()  # refused in this call; remembered on success
        # Fields glosa added itself -> how the value came about: "known" (the server took
        # it before) or a key of retry.PROOF.
        self.own: dict[str, str] = {}
        self.payload: bytes | None = None
        # time.monotonic() by which the current attempt must be done (set at each send)
        self.deadline = math.inf

    def __repr__(self) -> str:  # never show headers or the body
        return f"<_Call model={self.model!r} stream={self.stream} attempt={self.attempt}>"


class LLMClient:
    """Chat Completions client for one OpenAI-compatible backend.

    Thread-safe: one instance serves many worker threads. The underlying
    ``httpx.Client`` (max 64 connections, 16 kept alive, redirects never
    followed) is created on first use; :meth:`close` releases it, and a later
    call creates a fresh one.

    Lanes set the retry ladder: ``"index"`` makes 9 retries with backoff
    capped at 30 s, ``"chat"`` 3 retries capped at 8 s. ``max_retries`` and
    ``retry_cap`` override them; ``sleep`` is injectable for tests.
    """

    def __init__(
        self,
        backend: Backend | Mapping[str, Any],
        *,
        lane: Literal["index", "chat"] = "index",
        limits: Limits = DEFAULT_LIMITS,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int | None = None,
        retry_cap: float | None = None,
    ) -> None:
        if isinstance(backend, Mapping):
            backend = Backend.from_value(backend)
        if not isinstance(backend, Backend):
            raise ConfigError("backend must be a Backend or a dict")
        if lane not in _retry.LANES:
            raise ConfigError("lane must be 'index' or 'chat'")
        default_retries, default_cap = _retry.LANES[lane]
        if max_retries is None:
            max_retries = default_retries
        _check_limit("max_retries", max_retries, 0, 100, integer=True)
        if retry_cap is None:
            retry_cap = default_cap
        _check_limit("retry_cap", retry_cap, 0, 3600, integer=False)
        if not isinstance(limits, Limits):
            limits = Limits.from_value(limits)
        if not callable(sleep):
            raise ConfigError("sleep must be callable")
        total_timeout = backend.total_timeout
        if (
            isinstance(total_timeout, bool)
            or not isinstance(total_timeout, (int, float))
            or not math.isfinite(total_timeout)
            or total_timeout <= 0
        ):
            raise ConfigError("total_timeout must be a positive number of seconds")

        self.base_url = validate_base_url(backend.base_url)
        self.lane = lane
        self.limits = limits
        self.max_retries = int(max_retries)
        self.retry_cap = float(retry_cap)
        self._backend = backend
        self._total_timeout = float(total_timeout)
        self._sleep = sleep
        self._url = _endpoint(self.base_url)

        headers: dict[str, tuple[str, str]] = {}
        for name, value in (
            ("User-Agent", f"glosa/{__version__}"),
            ("Content-Type", "application/json"),
            ("Accept-Encoding", "identity"),
        ):
            headers[name.lower()] = (name, value)
        api_key = backend.api_key
        if api_key:
            if not isinstance(api_key, str):
                raise ConfigError("api_key must be a string")
            _check_header("Authorization", "Bearer " + api_key, "api_key")
            headers["authorization"] = ("Authorization", "Bearer " + api_key)
        for name, value in backend.headers:
            _check_header(name, value, "backend headers")
            headers[name.lower()] = (name, value)
        self._headers = headers
        # A query string may carry a key (e.g. "?api-key=..."): redact it whole
        # and each of its values, raw and percent-decoded.
        query_parts: list[str] = []
        query = urlsplit(self.base_url).query
        if query:
            query_parts.append(query)
            for pair in query.split("&"):
                query_parts.append(pair.partition("=")[2])
            query_parts.extend(v for _, v in parse_qsl(query))
        self._secrets = self._secret_values(
            [api_key or ""], [v for _, v in backend.headers] + query_parts
        )

        self._tls: list[Any] = [None]  # one TLS context, shared with every scoped client
        self._reset()
        _CLIENTS.add(_ClientRef(self, _CLIENTS.discard))

    # ----------------------------------------------------------------- plumbing

    def _reset(self) -> None:
        """The mutable part of a client: its lock, pool and cancel flag."""
        self._lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._cancelled = threading.Event()  # only a RunClient ever sets it

    def scoped(self) -> RunClient:
        """A client for one run: these settings, but connections of its own, so
        :meth:`RunClient.cancel` ends that run's calls and nobody else's."""
        run = RunClient.__new__(RunClient)
        run.__dict__.update(self.__dict__)
        run._reset()
        run._streams = []
        return run

    def _extensions(self) -> dict[str, Any]:
        """The httpx request extensions."""
        return {}

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise CallCancelled("the run was cancelled")

    def _pause(self, seconds: float) -> None:
        """The wait before a retry."""
        self._sleep(seconds)

    def _reraise_caller_timeout(self, call: _Call, exc: BaseException) -> None:
        """See :func:`~glosa.llm.retry.reraise_caller_timeout`."""
        import httpx

        limit = min(self._backend.timeout, self._total_timeout)
        if isinstance(exc, httpx.ConnectTimeout):
            limit = self._backend.connect_timeout
        waited = time.monotonic() - (call.deadline - self._total_timeout)
        _retry.reraise_caller_timeout(exc, early=waited < 0.9 * limit)

    @staticmethod
    def _secret_values(keys: Sequence[str], header_values: Sequence[str]) -> tuple[str, ...]:
        found = {k for k in keys if k} | {v for v in header_values if len(v) >= 8}
        return tuple(sorted(found, key=len, reverse=True))

    def _redact(self, text: str, extra: Sequence[str] = ()) -> str:
        for secret in (*self._secrets, *extra):
            if secret and secret in text:
                text = text.replace(secret, "***")
        return text

    def _http(self) -> httpx.Client:
        client = self._http_client
        if client is None:
            import httpx

            with self._lock:
                self._check_cancelled()  # no new pool once cancel() ran
                client = self._http_client
                if client is None:
                    b = self._backend
                    if self._tls[0] is None:  # loading the CA bundle is most of a client's cost
                        self._tls[0] = httpx.create_ssl_context()
                    client = httpx.Client(
                        verify=self._tls[0],
                        timeout=httpx.Timeout(
                            connect=b.connect_timeout,
                            # One silent read never outlasts the whole attempt's budget.
                            read=min(b.timeout, self._total_timeout),
                            write=b.timeout,
                            pool=b.timeout,
                        ),
                        limits=httpx.Limits(
                            max_connections=MAX_CONNECTIONS,
                            max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
                        ),
                        follow_redirects=False,
                    )
                    self._http_client = client
        return client

    def _drop_pool(self) -> None:
        """Forget the connection pool after an exception that is not glosa's own (a time limit, Ctrl-C).

        It may have landed inside httpcore, between taking the pool's lock and giving it
        back: every later request would then wait for that lock forever. The old pool is
        not closed, since closing takes the same lock; calls that still use it go on.
        """
        self._http_client = None

    def close(self) -> None:
        """Close pooled connections. The client stays usable (a new pool is made on demand)."""
        with self._lock:
            client, self._http_client = self._http_client, None
        if client is not None:
            client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"LLMClient(base_url={_safe_url(self.base_url)!r}, lane={self.lane!r}, "
            f"max_retries={self.max_retries}, retry_cap={self.retry_cap}, "
            f"api_key={'***' if self._backend.api_key else None})"
        )

    __str__ = __repr__

    # ----------------------------------------------------------------- request building

    def _prepare(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        stream: bool,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        response_format: dict[str, Any] | None,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        extra_body: Mapping[str, Any] | None,
        extra_headers: Mapping[str, str] | None,
    ) -> _Call:
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("model must be a non-empty string")
        model = model.strip()
        if not isinstance(messages, (list, tuple)) or not messages:
            raise InvalidInputError("messages must be a non-empty list of message dicts")
        if not all(isinstance(m, Mapping) for m in messages):
            raise InvalidInputError("every message must be a dict")
        if tools is not None and not isinstance(tools, (list, tuple)):
            raise InvalidInputError("tools must be a list")
        if response_format is not None and not isinstance(response_format, Mapping):
            raise InvalidInputError("response_format must be a dict")

        body: dict[str, Any] = {"model": model, "messages": messages}
        if reasoning_effort is None or (
            isinstance(reasoning_effort, _retry.OwnValue)
            and self._backend.reasoning_effort is not None
        ):
            reasoning_effort = self._backend.reasoning_effort
        for key, value in (
            ("tools", tools),
            ("tool_choice", tool_choice),
            ("response_format", response_format),
            ("temperature", temperature),
            ("top_p", top_p),
            ("max_tokens", max_tokens),
            ("reasoning_effort", reasoning_effort),
        ):
            if value is not None:
                body[key] = value
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        for where, extra in (
            ("backend extra_body", self._backend.extra_body),
            ("extra_body", extra_body),
        ):
            if extra is None:
                continue
            if not isinstance(extra, Mapping):
                raise ConfigError(f"{where} must be a mapping")
            bad = sorted(
                repr(k) for k in extra if not isinstance(k, str) or k in RESERVED_BODY_KEYS
            )
            if bad:
                raise ConfigError(f"{where} may not set reserved field(s): {', '.join(bad)}")
            for key, value in extra.items():
                if value is None:
                    body.pop(key, None)  # None removes a field (e.g. a backend default)
                elif not isinstance(value, _retry.OwnValue) or key not in (
                    self._backend.extra_body or ()
                ):
                    body[key] = value
        own: dict[str, str] = {}
        for key in [k for k, v in body.items() if isinstance(v, _retry.OwnValue)]:
            send, known = _retry.own_value(self.base_url, model, key, body[key])
            if send is None or (key == "reasoning_effort" and _controls_thinking(body)):
                del body[key]
            else:
                body[key] = _retry.OwnValue(send)
                own[key] = "known" if known else "new"

        merged: dict[str, tuple[str, str]] = {
            "accept": ("Accept", "text/event-stream" if stream else "application/json")
        }
        merged.update(self._headers)
        secrets: tuple[str, ...] = ()
        if extra_headers is not None:
            if not isinstance(extra_headers, Mapping):
                raise ConfigError("extra_headers must be a mapping of str to str")
            for name, value in extra_headers.items():
                _check_header(name, value, "extra_headers")
                merged[name.lower()] = (name, value)
            secrets = tuple(v for v in extra_headers.values() if len(v) >= 8)

        call = _Call(model, body, list(merged.values()), stream, secrets)
        call.own = own
        refused = _retry.refused_fields(self.base_url, model)
        if refused:
            call.dropped.update(refused)
            log.debug("not sending fields refused earlier by this server: %s", sorted(refused))
        call.payload = self._encode(call)
        return call

    def _encode(self, call: _Call) -> bytes:
        body = call.body
        if body is None:  # pragma: no cover - only after the stream released it
            raise LLMError("internal error: request already released")
        if call.dropped:
            body = {k: v for k, v in body.items() if k not in call.dropped}
            mfields = call.dropped.intersection(_retry.MESSAGE_REFUSABLE_FIELDS)
            if mfields:
                body["messages"] = _strip_message_fields(body["messages"], mfields)
        err = None
        try:
            text = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            err = _retry.clean_text(f"{type(exc).__name__}: {exc}", 120)
        if err is not None:
            raise InvalidInputError(f"the request is not JSON-serializable ({err})")
        try:
            return text.encode("utf-8")
        except UnicodeEncodeError:
            return scrub_surrogates(text).encode("utf-8")

    def _sent_refusable(self, call: _Call) -> set[str]:
        """Optional fields this call is currently sending."""
        body = call.body or {}
        sent = {f for f in _retry.REFUSABLE_FIELDS if f in body and f not in call.dropped}
        wanted = [f for f in _retry.MESSAGE_REFUSABLE_FIELDS if f not in call.dropped]
        if wanted:
            for m in body.get("messages") or ():
                if isinstance(m, Mapping):
                    sent.update(f for f in wanted if f in m)
        return sent

    # ----------------------------------------------------------------- attempts

    def _fail(
        self,
        call: _Call,
        *,
        what: str,
        detail: str,
        status: int | None,
        retryable: bool,
        headers: Any = None,
        can_retry: bool = True,
        soft: bool = False,
    ) -> None:
        """Sleep and return when the ladder allows another attempt; otherwise raise LLMError.

        ``soft`` marks an in-body server error without a recognisable status: it
        gets at most :data:`~glosa.llm.retry.SOFT_RETRIES` retries, and running out
        is not ``exhausted`` (so indexing absorbs it per prompt instead of aborting).
        """
        self._check_cancelled()  # the failure is most likely cancel() closing the connection
        limit = min(self.max_retries, _retry.SOFT_RETRIES) if soft else self.max_retries
        total = limit + 1
        n = call.attempt + 1
        if retryable and can_retry and call.attempt < limit:
            wait = _retry.delay(call.attempt, headers, self.retry_cap)
            log.debug("LLM request %s (attempt %d/%d); retrying in %.2fs", what, n, total, wait)
            call.attempt += 1
            self._pause(wait)
            return
        log.debug("LLM request failed: %s (attempt %d/%d)", what, n, total)
        message = f"LLM request failed: {what} (attempt {n}/{total})"
        # Redact before clipping: a clip first could cut an echoed key in half.
        detail = _retry.clean_text(self._redact(detail or "", call.secrets))
        if detail:
            message += f": {detail}"
        raise LLMError(
            message,
            status_code=status,
            retryable=retryable,
            exhausted=retryable and can_retry and not soft,
        )

    def _open(
        self, call: _Call, cancelled: Callable[[], bool] | None = None
    ) -> httpx.Response | None:
        """Send until a 2xx response arrives (its body unread), or raise LLMError.

        Returns None only when ``cancelled()`` turns true between attempts.
        """
        import httpx

        total = self.max_retries + 1
        reopened = 0
        while True:
            self._check_cancelled()
            if cancelled is not None and cancelled():
                return None
            if call.payload is None:
                call.payload = self._encode(call)
            failure: tuple[str, str, bool] | None = None
            client = self._http()
            try:
                request = client.build_request(
                    "POST",
                    self._url,
                    content=call.payload,
                    headers=call.headers,
                    extensions=self._extensions(),
                )
                log.debug(
                    "POST chat/completions model=%s stream=%s attempt %d/%d",
                    call.model,
                    call.stream,
                    call.attempt + 1,
                    total,
                )
                call.deadline = time.monotonic() + self._total_timeout
                resp = client.send(request, stream=True)
            except httpx.TransportError as exc:
                self._reraise_caller_timeout(call, exc)
                failure = (type(exc).__name__, str(exc), _retry.exception_retryable(exc))
            except httpx.HTTPError as exc:  # e.g. an invalid URL: not retryable
                failure = (type(exc).__name__, str(exc), False)
            except RuntimeError:
                if not client.is_closed:
                    raise
                # close() ran in another thread before the send: nothing went
                # out, so resend at once on a fresh pool (bounded).
                reopened += 1
                if reopened <= MAX_REOPEN:
                    continue
                failure = ("client closed", "the connection pool was closed while sending", False)
            if failure is not None:
                self._fail(
                    call, what=failure[0], detail=failure[1], status=None, retryable=failure[2]
                )
                continue

            status = resp.status_code
            if 200 <= status < 300:
                return resp

            headers = resp.headers
            reason = resp.reason_phrase or ""
            redirect = 300 <= status < 400
            try:
                raw = b"" if redirect else self._read_error_body(resp, call)
            finally:
                _release(resp)
            if redirect:
                self._fail(
                    call,
                    what=f"HTTP {status}",
                    detail="redirect not followed",
                    status=status,
                    retryable=False,
                )
            detail, hint = _retry.error_detail(raw, reason)
            del raw
            if self._give_way(call, status, hint):
                continue  # not counted against the retry ladder
            self._fail(
                call,
                what=f"HTTP {status}",
                detail=detail,
                status=status,
                retryable=_retry.status_retryable(status, headers),
                headers=headers,
            )

    def _give_way(
        self, call: _Call, status: int | None, hint: str, *, in_body: bool = False
    ) -> bool:
        """Change what the server may have refused the request for; False when it did not
        refuse the request itself, or nothing is left to change.

        A field the error names is left out, or sent with the next effort the error lists
        when glosa chose the effort. Glosa's own fields go before the caller's, which go
        only for an HTTP 400 or 422. An error that names no field may still be about one
        glosa added, so these go, once, before the call fails for good. ``status`` is None
        for an error in a 200 body (``in_body``) that has no code.
        """
        if status in (401, 407, 408, 409, 429) or (status is not None and status < 400):
            return False
        refused = status in (400, 422)
        body = call.body or {}
        named = _retry.named_fields(hint, self._sent_refusable(call))
        if named.intersection(call.own):
            named.intersection_update(call.own)
        elif named and not (refused and (not in_body or "stream_options" in named)):
            return False  # it is about a field of the caller's
        elif in_body:
            named.intersection_update(("stream_options",))
        if not named:
            guess = {f for f in call.own if f not in call.dropped}
            how = "guess"
            if not (refused or status == 404):  # more likely a fault that passes
                if (status is not None and status < 500) or call.attempt < min(1, self.max_retries):
                    return False
                guess = {f for f in guess if call.own[f] != "known"}
                how = "doubt"
            if not guess or _retry.about_the_prompt(hint):
                return False
            call.own.update(dict.fromkeys(guess, how))
            call.dropped |= guess
        for field in named:
            if field in call.own:
                call.own[field] = "named"
                effort = (
                    _retry.next_effort(hint, body[field]) if field == "reasoning_effort" else None
                )
                if effort is not None:
                    body[field] = _retry.OwnValue(effort)
                    continue
            else:
                call.pending.add(field)
            call.dropped.add(field)
        log.debug(
            "%s: resending %s",
            f"HTTP {status}" if status is not None else "server error",
            f"after a refused {', '.join(sorted(named))}" if named else "without glosa's own fields",
        )
        call.payload = None
        return True

    def _remember(self, call: _Call) -> None:
        """The server answered ``call``: keep what that says about its optional fields."""
        if call.pending:
            log.warning(
                "the server refused %s for model %s: not sent to it again in this process",
                ", ".join(sorted(call.pending)),
                _retry.clean_text(call.model, 100),
            )
            _retry.remember_refused(self.base_url, call.model, call.pending)
            call.pending = set()
        for field, how in call.own.items():
            if how != "known":
                value = None if field in call.dropped else (call.body or {}).get(field)
                _retry.remember_own(self.base_url, call.model, field, value, how)
                call.own[field] = "known"  # a stream comes here twice

    def _check_deadline(self, call: _Call) -> None:
        if time.monotonic() > call.deadline:
            raise ResponseError(
                "timeout",
                f"request exceeded total_timeout ({self._total_timeout:g} s)",
                retryable=True,
            )

    def _body(
        self,
        resp: httpx.Response,
        call: _Call,
        max_bytes: int,
        *,
        stream: bool = False,
        check_length: bool = True,
    ) -> Iterator[bytes]:
        """The decoded body of ``resp`` in pieces, every read path's only reader.

        Raw wire bytes are read (``iter_raw``) and decoded here, so ``max_bytes``
        bounds the decoded bytes and memory never exceeds it plus one piece. The
        wire bytes are bounded too (a compressed body may carry empty blocks).
        Raises :class:`ResponseError` for a body past either bound, an unsupported
        or corrupt Content-Encoding, and (retryable) once the attempt's deadline
        (``total_timeout``) has passed: checked before the first read and after
        every read, so a server trickling bytes or keep-alive comments cannot hold
        the call (a read itself waits at most ``min(timeout, total_timeout)``).
        """
        inflater = _Inflater.for_response(resp)
        max_wire = max_bytes if inflater is None else max_bytes + max_bytes // 16 + DECODE_STEP
        kind, what = (
            ("stream too large", "more than") if stream else ("response too large", "body exceeds")
        )
        if check_length:
            declared = resp.headers.get("content-length", "").strip()
            if declared.isdigit() and int(declared) > max_wire:
                raise ResponseError(kind, f"{what} {max_bytes} bytes", status_code=resp.status_code)
        self._check_deadline(call)
        wire = size = 0
        for raw in resp.iter_raw():
            self._check_deadline(call)
            if inflater is None:  # identity: the size check below covers the wire
                pieces: Iterable[bytes] = (raw,)
            else:
                wire += len(raw)
                if wire > max_wire:
                    raise ResponseError(
                        kind,
                        f"{what} {max_wire} compressed bytes",
                        status_code=resp.status_code,
                    )
                pieces = inflater.feed(raw)
            for piece in pieces:
                size += len(piece)
                if size > max_bytes:
                    raise ResponseError(
                        kind, f"{what} {max_bytes} bytes", status_code=resp.status_code
                    )
                yield piece

    def _read_error_body(self, resp: httpx.Response, call: _Call) -> bytes:
        """The first :data:`ERROR_BODY_BYTES` of an error body (best effort: only a caller's
        own exception is raised)."""
        import httpx

        buf = bytearray()
        try:
            for piece in self._body(resp, call, 4 * ERROR_BODY_BYTES, check_length=False):
                buf += piece[: ERROR_BODY_BYTES - len(buf)]
                if len(buf) >= ERROR_BODY_BYTES:
                    break
        except (httpx.HTTPError, ResponseError) as exc:
            # An unsupported coding, a corrupt body or the deadline: keep what was read.
            self._reraise_caller_timeout(call, exc)
        return bytes(buf)

    def _read_capped(self, resp: httpx.Response, call: _Call) -> bytearray:
        buf = bytearray()
        for piece in self._body(resp, call, self.limits.max_response_bytes):
            buf += piece
        return buf

    def _assembler(self, call: _Call) -> StreamAssembler:
        lim = self.limits
        return StreamAssembler(
            model=call.model,
            max_text_bytes=lim.max_response_bytes,
            max_tool_args_bytes=lim.max_tool_args_bytes,
        )

    def _sse(self, resp: httpx.Response, call: _Call) -> Iterator[Any]:
        lim = self.limits
        total = lim.max_response_bytes * STREAM_WIRE_FACTOR
        return iter_sse_json(
            self._body(resp, call, total, stream=True),
            max_line_bytes=lim.max_sse_line_bytes,
            max_total_bytes=total,
        )

    def _read_result(self, call: _Call, resp: httpx.Response) -> ChatResult:
        """Read and parse a 2xx body (JSON, or SSE when the server streams anyway)."""
        if "text/event-stream" in resp.headers.get("content-type", "").lower():
            asm = self._assembler(call)
            done = False
            for obj in self._sse(resp, call):
                if obj is DONE:
                    done = True
                    _release(resp)  # as in StreamHandle._run
                    break
                asm.feed(obj)
            return asm.finish(done=done)
        raw = self._read_capped(resp, call)
        try:
            body = loads_bounded(raw)
        except (ValueError, RecursionError):
            body = _INVALID
        del raw
        if body is _INVALID:
            raise ResponseError(
                "invalid response", "the body is not valid JSON", status_code=resp.status_code
            )
        return parse_completion(
            body,
            model=call.model,
            max_tool_args_bytes=self.limits.max_tool_args_bytes,
            max_extra_bytes=self.limits.max_response_bytes,
        )

    # ----------------------------------------------------------------- public API

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        usage: Usage | None = None,
    ) -> ChatResult:
        """POST one non-streamed completion and return the assistant reply.

        Optional fields are sent only when not None. ``reasoning_effort``
        defaults to the backend's. ``extra_body`` (after the backend's) merges
        last; reserved keys raise :class:`ConfigError` and a None value removes
        the field. Raises :class:`LLMError` when the request fails for good.
        """
        call = self._prepare(
            messages,
            model=model,
            stream=False,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        try:
            return self._complete(call, usage)
        except GlosaError:
            raise
        except BaseException:
            self._drop_pool()
            raise

    def _complete(self, call: _Call, usage: Usage | None) -> ChatResult:
        """Send ``call`` until it succeeds or fails for good."""
        while True:
            resp = self._open(call)
            assert resp is not None  # no cancel hook was given
            import httpx  # loaded by _open's first request

            failure: tuple[str, str, int | None, bool, bool] | None = None
            refusal: tuple[int | None, str] | None = None
            result: ChatResult | None = None
            try:
                result = self._read_result(call, resp)
            except ResponseError as err:
                failure = (err.kind, err.detail, err.status_code, err.retryable, err.soft)
                refusal = err.refusal
            except httpx.TransportError as exc:
                self._reraise_caller_timeout(call, exc)
                failure = (
                    type(exc).__name__,
                    str(exc),
                    None,
                    _retry.exception_retryable(exc),
                    False,
                )
            except httpx.HTTPError as exc:
                failure = (type(exc).__name__, str(exc), None, False, False)
            finally:
                _release(resp)
            if failure is None:
                self._remember(call)
                done = cast(ChatResult, result)
                if usage is not None:
                    usage.add(done.usage, model=done.model)
                return done
            if refusal is not None and self._give_way(call, *refusal, in_body=True):
                continue
            self._fail(
                call,
                what=failure[0],
                detail=failure[1],
                status=failure[2],
                retryable=failure[3],
                headers=resp.headers,
                soft=failure[4],
            )

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        usage: Usage | None = None,
    ) -> StreamHandle:
        """Start a streamed completion (``stream: true`` with usage) and return its handle.

        The request is validated now and sent on the first ``next()``. Retries
        happen only before the first event is yielded; a failure after that
        raises :class:`LLMError`. Close the handle (or exhaust it) to release
        the connection.
        """
        call = self._prepare(
            messages,
            model=model,
            stream=True,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        return StreamHandle(self, call, usage)

    def complete_text(
        self, prompt: str, *, model: str, usage: Usage | None = None, **kw: Any
    ) -> str:
        """One user message in, the reply's content out ("" when the server sent null)."""
        if not isinstance(prompt, str):
            raise InvalidInputError("prompt must be a string")
        return self.complete(
            [{"role": "user", "content": prompt}], model=model, usage=usage, **kw
        ).content


_INVALID = object()


class RunClient(LLMClient):
    """An :class:`LLMClient` for one run (made by :meth:`LLMClient.scoped`).

    :meth:`cancel` ends the run's calls from any thread: connections are shut
    down (a call blocked on the model returns at once), waits before a retry
    end, and later calls raise :class:`~glosa.errors.CallCancelled` without a
    request. Only a connect or TLS handshake in progress runs on, for at most
    ``connect_timeout`` per address; nothing is sent on that connection. As a
    context manager it cancels when the block raises and closes otherwise.

    A server that answers one request at a time, as many local ones do, makes the
    others wait, and their read timeout runs meanwhile. After a read timeout the run
    therefore sends half as many requests at once (see :meth:`_fail`), unless other replies
    came quickly meanwhile: then only that request got stuck.
    """

    _active = 0
    _sending = 0  # calls that are not waiting before a retry
    _at_once: int | None = None  # the most of them, once a request timed out
    _lowered_at = 0.0
    _replies: tuple[tuple[float, float], ...] = ()  # the last ones: when each ended, how long it took
    _streams: list[Any]  # the connections still open

    def _extensions(self) -> dict[str, Any]:
        return {"trace": self._trace}

    def _trace(self, event: str, info: Mapping[str, Any]) -> None:
        """httpx's ``trace`` hook: note every connection this client opens.

        It runs on the connecting thread before the request is written, so once
        cancel() was called a new connection is shut down with nothing sent on it.
        """
        if not event.endswith(".complete"):
            return
        stream = info.get("return_value")
        if hasattr(stream, "get_extra_info"):  # connect_tcp or start_tls
            with self._lock:
                # Closed ones are dropped here, not by a WeakSet: Python swallows what a
                # signal handler raises inside a weakref callback, a time limit included.
                self._streams = [s for s in self._streams if _is_open(s)]
                self._streams.append(stream)
                cancelled = self._cancelled.is_set()
            if cancelled:
                _shut(stream)

    def complete(self, *args: Any, **kwargs: Any) -> ChatResult:
        with self._lock:
            self._active += 1
        self._take_turn()
        try:
            return super().complete(*args, **kwargs)
        except OSError as exc:  # on Windows, from a socket that cancel() shut down
            if is_foreign(exc):
                raise
            self._check_cancelled()
            raise
        finally:
            with self._lock:
                self._active -= 1
                self._sending -= 1
                last = self._cancelled.is_set() and not self._active
            if last:
                self.close()

    def _take_turn(self) -> None:
        """Wait until one more call may send; a cancel ends it."""
        while True:
            with self._lock:
                limit = self._at_once
                if limit is None or self._sending < limit or self._cancelled.is_set():
                    self._sending += 1
                    return
            self._cancelled.wait(0.05)

    def _fail(self, call: _Call, *, what: str, **kwargs: Any) -> None:
        if what == "ReadTimeout":
            timeout = min(self._backend.timeout, self._total_timeout)
            with self._lock:
                sent = call.deadline - self._total_timeout
                # A busy server lets the others wait nearly as long, or for no reply at all.
                # Replies from before this request say nothing about how busy it is now.
                took = [seconds for ended, seconds in self._replies if ended > sent]
                queued = self._sending > 1 and not (took and max(took) < timeout / 2)
                # Requests sent before the last change waited behind the many of that time.
                if queued and sent > self._lowered_at:
                    self._at_once = max(1, min(self._at_once or self._sending, self._sending) // 2)
                    self._lowered_at = time.monotonic()
                    log.warning(
                        "the model server did not answer within %g s; sending it at most %d requests at once from now on",
                        timeout,
                        self._at_once,
                    )
        super()._fail(call, what=what, **kwargs)

    def _remember(self, call: _Call) -> None:
        super()._remember(call)
        now = time.monotonic()
        with self._lock:
            took = now - (call.deadline - self._total_timeout)
            self._replies = (*self._replies[-63:], (now, took))

    def _pause(self, seconds: float) -> None:
        """The wait before a retry; a cancel ends it."""
        with self._lock:
            self._sending -= 1
        if self._sleep is time.sleep:
            self._cancelled.wait(seconds)
        else:
            self._sleep(seconds)
        self._take_turn()

    def cancel(self) -> None:
        """End every call of this run, for good (idempotent, thread-safe)."""
        self._cancelled.set()
        with self._lock:
            streams = list(self._streams)
            idle = not self._active
        for stream in streams:
            _shut(stream)
        # Sockets are closed only when no call uses them: closing one under a
        # reader could hand its descriptor number to another run's connection.
        if idle:
            self.close()

    def _drop_pool(self) -> None:
        """Nothing: this client's calls run on workers, where no signal lands, and cancel() closes the pool."""

    def __enter__(self) -> RunClient:
        return self

    def __exit__(self, *exc: object) -> None:
        if exc and exc[0] is not None:
            self.cancel()
        else:
            self.close()


class StreamHandle:
    """Iterator over the delta events of one streamed reply.

    Events are dicts: ``{"type": "content", "text"}``, ``{"type": "reasoning",
    "text"}`` and ``{"type": "tool_call_delta", "index", "id", "name",
    "arguments"}`` (``id``/``name`` are set once per call, on its first
    fragment that carries them). When the stream ends normally, :attr:`result`
    holds the assembled :class:`ChatResult` (use its ``tool_calls`` for ids,
    which are synthesized when the server sent none) and the usage was added.

    :meth:`close` (idempotent, callable from another thread) closes the HTTP
    response; iteration then stops and :attr:`result` stays None.
    """

    __slots__ = (
        "__weakref__",
        "_call",
        "_client",
        "_closed",
        "_gen",
        "_response",
        "_running",
        "_usage",
        "result",
    )

    def __init__(self, client: LLMClient, call: _Call, usage: Usage | None) -> None:
        self._client = client
        self._call = call
        self._usage = usage
        self._gen: Generator[dict[str, Any], None, None] | None = None
        self._response: httpx.Response | None = None
        self._closed = False
        self._running = False
        self.result: ChatResult | None = None

    def __iter__(self) -> StreamHandle:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            self._shutdown()  # a close() from another thread may have left the generator
            raise StopIteration
        gen = self._gen
        if gen is None:
            gen = self._gen = self._run()
        self._running = True
        try:
            return next(gen)
        except BaseException as exc:
            self._closed = True
            if not isinstance(exc, (StopIteration, GlosaError)):
                self._client._drop_pool()
            self._release()
            raise
        finally:
            self._running = False

    def _is_closed(self) -> bool:
        return self._closed

    def _release(self) -> None:
        self._call.payload = None
        self._call.body = None

    def close(self) -> None:
        """Close the HTTP response and stop the stream (idempotent, thread-safe).

        From another thread this aborts a read in progress. A send still waiting
        for response headers is not interruptible (httpx exposes no handle to it);
        it ends when the headers arrive or the read timeout expires.
        """
        self._closed = True
        if self._running:
            # next() is running in another thread: unblock its read; it sees _closed and stops.
            resp = self._response
            if resp is not None:
                _abort(resp)
            return
        try:
            self._shutdown()
        except BaseException:
            self._client._drop_pool()
            raise

    def _shutdown(self) -> None:
        gen, self._gen = self._gen, None
        if gen is not None:
            try:
                gen.close()  # runs the generator's finally, which closes the response
            except ValueError:  # pragma: no cover - next() started meanwhile in another thread
                resp = self._response
                if resp is not None:
                    _abort(resp)
                return
        resp = self._response
        if resp is not None:
            self._response = None
            _release(resp)
        self._release()

    def __enter__(self) -> StreamHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # No __del__: a dropped stream's generator closes its response, and a time limit
    # that a signal handler raises inside a finalizer would be lost.

    def __repr__(self) -> str:
        state = "done" if self.result is not None else ("closed" if self._closed else "open")
        return f"<StreamHandle model={self._call.model!r} {state}>"

    def _run(self) -> Generator[dict[str, Any], None, None]:
        client = self._client
        call = self._call
        yielded = False
        while True:
            resp = client._open(call, self._is_closed)
            if resp is None:
                return
            import httpx  # loaded by _open's first request

            self._response = resp
            if self._closed:
                _release(resp)
                return
            failure: tuple[str, str, int | None, bool, bool] | None = None
            refusal: tuple[int | None, str] | None = None
            result: ChatResult | None = None
            try:
                if "text/event-stream" in resp.headers.get("content-type", "").lower():
                    asm = client._assembler(call)
                    done = False
                    for obj in client._sse(resp, call):
                        if obj is DONE:
                            done = True
                            _release(resp)  # here, not in a dropped generator's finalizer, where a
                            break  # time limit would be lost
                        for event in asm.feed(obj):
                            if not yielded:
                                yielded = True
                                client._remember(call)
                                call.payload = None  # no retry from here on: free the request
                            paused = time.monotonic()
                            yield event
                            # The caller's time between next() calls is not the server's.
                            call.deadline += time.monotonic() - paused
                    result = asm.finish(done=done)
                else:  # the server ignored stream=true and sent one JSON reply
                    result = client._read_result(call, resp)
                    for event in result_events(result):
                        yielded = True
                        yield event
            except ResponseError as err:
                failure = (err.kind, err.detail, err.status_code, err.retryable, err.soft)
                refusal = err.refusal
            except Exception as exc:
                if self._closed:
                    return
                if isinstance(exc, httpx.TransportError):
                    client._reraise_caller_timeout(call, exc)
                    failure = (
                        type(exc).__name__,
                        str(exc),
                        None,
                        _retry.exception_retryable(exc),
                        False,
                    )
                elif isinstance(exc, httpx.HTTPError):
                    failure = (type(exc).__name__, str(exc), None, False, False)
                else:
                    raise
            finally:
                self._response = None
                _release(resp)
            if failure is None and result is not None:
                client._remember(call)
                self.result = result
                if self._usage is not None:
                    self._usage.add(result.usage, model=result.model)
                return
            if self._closed or failure is None:
                return
            if (
                not yielded
                and refusal is not None
                and client._give_way(call, *refusal, in_body=True)
            ):
                continue
            client._fail(
                call,
                what=failure[0],
                detail=failure[1],
                status=failure[2],
                retryable=failure[3],
                headers=resp.headers,
                can_retry=not yielded,
                soft=failure[4],
            )


def _is_open(stream: Any) -> bool:
    sock = stream.get_extra_info("socket")
    return sock is not None and sock.fileno() != -1


def _shut(stream: Any) -> None:
    """End a connection (best effort) so a thread blocked on it returns at once.

    POSIX: shutdown wakes the reader and close() would not. Windows: only
    close() does. ``socket.socket.shutdown`` is called even for a TLS socket:
    ``SSLSocket.shutdown`` drops the TLS layer first, and a write in another
    thread at that moment would go out unencrypted.
    """
    try:
        sock = stream.get_extra_info("socket")
        if sock is None:
            return
        try:
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        finally:
            if os.name == "nt":
                sock.close()
    except Exception:  # noqa: S110 - closed already, or no socket to shut
        pass


def _abort(resp: httpx.Response) -> None:
    """Shut the socket down so a read blocked in another thread returns, then close."""
    _shut(resp.extensions.get("network_stream"))
    try:
        _release(resp)
    except Exception:  # noqa: S110
        pass


def _release(resp: httpx.Response) -> None:
    """Close ``resp`` and break httpx's ``Response -> BoundSyncStream -> Response`` cycle.

    Left in place, the cycle keeps the response, its request (the whole JSON
    body sent, e.g. a chat transcript) and pool objects alive until a cyclic
    garbage collection. A closed response is never read again, and
    ``Response.close`` is a no-op once it is closed, so an empty stream is safe.
    """
    import httpx

    try:
        resp.close()
    finally:
        resp.stream = httpx.ByteStream(b"")
