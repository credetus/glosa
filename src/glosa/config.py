"""Configuration objects for glosa.

Everything is explicit. The only implicit input is a small, documented set of
environment variables, read once as a *fallback* for values the caller did not
pass:

    OPENAI_BASE_URL     backend base URL (default https://api.openai.com/v1)
    OPENAI_API_KEY      backend API key
    OPENAI_INDEX_MODEL  model used for indexing (summaries, TOC, descriptions)
    OPENAI_CHAT_MODEL   model used for chat (falls back to the index model)

glosa never reads ``.env`` files and never writes to ``os.environ``.
To use a ``.env`` file, load it yourself (for example ``uv run --env-file .env``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

from .errors import ConfigError

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_LIMITS",
    "Backend",
    "ChatConfig",
    "IndexConfig",
    "Limits",
    "OptimizeMode",
]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
# Smallest max_context_chars accepted: below it the elision would drop every tool result.
MIN_CONTEXT_CHARS = 10_000
OptimizeMode = Literal["full", "merge", "off"]

_EMPTY: Mapping[str, Any] = MappingProxyType({})

# Body fields that glosa sets itself; user extra_body may not override them.
RESERVED_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "n",
        "api_key",
        "base_url",
        "api_base",
        "instructions",
        "input",
        "system",
    }
)


def _env(env: Mapping[str, str] | None, key: str) -> str | None:
    source = os.environ if env is None else env
    value = source.get(key)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _opt_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string")
    value = value.strip()
    if not value:
        raise ConfigError(f"{name} must not be empty")
    if any(c in value for c in "\r\n\x00"):
        raise ConfigError(f"{name} contains control characters")
    return value


def _pos_int(name: str, value: Any, *, lo: int = 1, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer")
    if value < lo or (hi is not None and value > hi):
        bound = f"between {lo} and {hi}" if hi is not None else f">= {lo}"
        raise ConfigError(f"{name} must be {bound}")
    return value


def _pos_float(name: str, value: Any, *, hi: float = 3600.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0 or value > hi:
        raise ConfigError(f"{name} must be > 0 and <= {hi}")
    return value


def _check_keys(kind: str, given: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(k for k in given if k not in allowed)
    if unknown:
        raise ConfigError(
            f"Unknown {kind} option(s): {', '.join(map(repr, unknown))}. "
            f"Allowed: {', '.join(sorted(allowed))}"
        )


def validate_base_url(url: str) -> str:
    """Return a normalized base URL or raise :class:`ConfigError`.

    Only http(s) URLs with a host are accepted. Credentials embedded in the URL
    are refused (pass ``api_key`` or ``headers`` instead) so they cannot leak
    into logs or error messages. A trailing slash is removed.
    """
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise ConfigError("base_url is not a valid URL") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise ConfigError("base_url must use http or https")
    if not parts.hostname:
        raise ConfigError("base_url must include a host")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("base_url must not embed credentials; use api_key or headers")
    if parts.fragment:
        raise ConfigError("base_url must not contain a fragment")
    try:
        parts.port  # noqa: B018 - validates the port number
    except ValueError as exc:
        raise ConfigError("base_url has an invalid port") from exc
    return url.rstrip("/") if not parts.query else url


def _headers(value: Any) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ConfigError("headers must be a mapping of str to str")
    out: list[tuple[str, str]] = []
    for k, v in value.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ConfigError("headers must be a mapping of str to str")
        if not k or any(c in k for c in "\r\n\x00:") or any(c in v for c in "\r\n\x00"):
            raise ConfigError("headers contain an invalid name or value")
        out.append((k, v))
    return tuple(out)


def _extra_body(value: Any) -> Mapping[str, Any]:
    if value is None:
        return _EMPTY
    if not isinstance(value, Mapping):
        raise ConfigError("extra_body must be a mapping")
    bad = sorted(k for k in value if not isinstance(k, str) or k in RESERVED_BODY_KEYS)
    if bad:
        raise ConfigError(f"extra_body may not set reserved field(s): {', '.join(map(repr, bad))}")
    return MappingProxyType(dict(value))


def _origin(url: str) -> tuple[str, str, int | None]:
    """``(scheme, host, port)`` of a validated base URL, default ports filled in."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port or {"http": 80, "https": 443}.get(scheme)
    return scheme, (parts.hostname or "").lower(), port


@dataclass(frozen=True)
class Backend:
    """Connection settings for one OpenAI-compatible server.

    ``api_key`` and header values are never shown in ``repr``.
    """

    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = field(default=None, repr=False)
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    timeout: float = 300.0
    connect_timeout: float = 10.0
    # Wall-clock limit for one request attempt, response body or stream included
    # (``timeout`` bounds each read; this bounds a server that trickles bytes).
    total_timeout: float = 1800.0
    # default_factory: a mappingproxy default is refused as "mutable" by
    # dataclasses on Python 3.11 (it is unhashable there).
    extra_body: Mapping[str, Any] = field(default_factory=lambda: _EMPTY, repr=False)
    reasoning_effort: str | None = None

    KEYS = frozenset(
        {
            "api_key",
            "base_url",
            "api_base",
            "headers",
            "timeout",
            "connect_timeout",
            "total_timeout",
            "extra_body",
            "reasoning_effort",
        }
    )

    def __repr__(self) -> str:
        names = ", ".join(k for k, _ in self.headers)
        # Query values may carry credentials (some gateways take ?key=...): keep
        # only the parameter names, as the HTTP client's redaction does.
        url = self.base_url
        base, sep, query = url.partition("?")
        if sep:
            url = base + "?" + "&".join(
                pair.partition("=")[0] + ("=***" if "=" in pair else "") for pair in query.split("&")
            )
        return (
            f"Backend(base_url={url!r}, api_key={'***' if self.api_key else None}, "
            f"headers=[{names}], timeout={self.timeout}, connect_timeout={self.connect_timeout}, "
            f"total_timeout={self.total_timeout}, "
            f"extra_body_keys={sorted(self.extra_body)}, reasoning_effort={self.reasoning_effort!r})"
        )

    __str__ = __repr__

    @classmethod
    def from_value(
        cls,
        value: Backend | Mapping[str, Any] | None,
        *,
        fallback: Backend | None = None,
        env: Mapping[str, str] | None = None,
        use_env: bool = True,
    ) -> Backend:
        """Build a Backend from a dict (or return an existing one).

        Missing ``base_url``/``api_key`` come from ``fallback`` if given, otherwise
        from ``OPENAI_BASE_URL``/``OPENAI_API_KEY`` (when ``use_env``). Credentials
        (``api_key`` and ``headers``) are inherited from ``fallback`` only when the
        resolved ``base_url`` is on the same server (scheme, host and port), so a
        key is never sent to another host or downgraded from https to http.
        """
        if isinstance(value, Backend):
            return value
        if value is None:
            if fallback is not None:
                return fallback
            value = {}
        if not isinstance(value, Mapping):
            raise ConfigError("backend must be a dict")
        _check_keys("backend", value, cls.KEYS)
        if "base_url" in value and "api_base" in value:
            raise ConfigError("Pass either base_url or api_base, not both")
        raw_url = value.get("base_url", value.get("api_base"))
        base_url = _opt_str("base_url", raw_url)
        api_key = _opt_str("api_key", value.get("api_key"))
        if base_url is None:
            base_url = fallback.base_url if fallback else (_env(env, "OPENAI_BASE_URL") if use_env else None)
        base_url = validate_base_url(base_url or DEFAULT_BASE_URL)
        # Credentials stay with their server: a fallback on another origin lends none.
        lend = fallback is not None and _origin(fallback.base_url) == _origin(base_url)
        if api_key is None and "api_key" not in value:
            if fallback is not None:
                api_key = fallback.api_key if lend else None
            elif use_env:
                api_key = _env(env, "OPENAI_API_KEY")
        if "headers" in value:
            headers = _headers(value["headers"])
        else:
            headers = fallback.headers if (fallback is not None and lend) else ()
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "headers": headers,
            "extra_body": _extra_body(value["extra_body"]) if "extra_body" in value else (fallback.extra_body if fallback else _EMPTY),
            "reasoning_effort": _opt_str("reasoning_effort", value.get("reasoning_effort"))
            if "reasoning_effort" in value
            else (fallback.reasoning_effort if fallback else None),
        }
        if "timeout" in value:
            kwargs["timeout"] = _pos_float("timeout", value["timeout"])
        elif fallback:
            kwargs["timeout"] = fallback.timeout
        if "connect_timeout" in value:
            kwargs["connect_timeout"] = _pos_float("connect_timeout", value["connect_timeout"], hi=600.0)
        elif fallback:
            kwargs["connect_timeout"] = fallback.connect_timeout
        if "total_timeout" in value:
            kwargs["total_timeout"] = _pos_float("total_timeout", value["total_timeout"], hi=86400.0)
        elif fallback:
            kwargs["total_timeout"] = fallback.total_timeout
        return cls(**kwargs)


@dataclass(frozen=True)
class Limits:
    """Resource caps. The defaults are generous for real documents and stop abuse."""

    max_file_bytes: int = 256 * 1024 * 1024
    max_pages: int = 5000
    max_page_chars: int = 100_000
    # Document-wide budgets for PDF text extraction (both modes): total characters
    # across all pages, and wall-clock seconds for parsing and layout. A small PDF
    # whose pages all reuse one huge content stream cannot get past these.
    max_total_chars: int = 25_000_000
    max_parse_seconds: int = 900
    max_metadata_bytes: int = 64 * 1024
    max_metadata_depth: int = 16
    max_markdown_bytes: int = 64 * 1024 * 1024
    max_response_bytes: int = 16 * 1024 * 1024
    max_sse_line_bytes: int = 4 * 1024 * 1024
    max_tool_args_bytes: int = 64 * 1024
    max_bookmarks: int = 20_000
    max_title_chars: int = 300
    max_description_input_chars: int = 60_000

    @classmethod
    def from_value(cls, value: Limits | Mapping[str, Any] | None) -> Limits:
        if value is None:
            return DEFAULT_LIMITS
        if isinstance(value, Limits):
            return value
        if not isinstance(value, Mapping):
            raise ConfigError("limits must be a dict")
        allowed = frozenset(f.name for f in fields(cls))
        _check_keys("limits", value, allowed)
        return replace(DEFAULT_LIMITS, **{k: _pos_int(k, v) for k, v in value.items()})


DEFAULT_LIMITS = Limits()
DEFAULT_CONCURRENCY = 16  # model calls at once while indexing


@dataclass(frozen=True)
class IndexConfig:
    """Indexing settings (the ``index=`` argument of :class:`glosa.GlosaClient`)."""

    model: str | None = None
    summary_model: str | None = None
    backend: Backend = field(default_factory=Backend)
    storage_path: Path = Path(".glosa")
    summary_concurrency: int = DEFAULT_CONCURRENCY
    summary_max_words: int = 150
    summary_reasoning_effort: str | None = None
    use_embedded_toc: bool = True
    optimize: OptimizeMode = "full"
    # standard (classic) mode
    toc_check_page_num: int = 20
    max_page_num_each_node: int = 10
    max_token_num_each_node: int = 20_000

    KEYS = frozenset(
        {
            "model",
            "summary_model",
            "backend",
            "storage_path",
            "summary_concurrency",
            "summary_max_words",
            "summary_reasoning_effort",
            "use_embedded_toc",
            "optimize",
            "toc_check_page_num",
            "max_page_num_each_node",
            "max_token_num_each_node",
        }
    )

    @property
    def effective_summary_model(self) -> str | None:
        return self.summary_model or self.model

    def require_model(self) -> str:
        if not self.model:
            raise ConfigError(
                "No index model configured: pass index={'model': ...} or set OPENAI_INDEX_MODEL"
            )
        return self.model

    @classmethod
    def from_value(
        cls,
        value: IndexConfig | Mapping[str, Any] | None,
        *,
        env: Mapping[str, str] | None = None,
        use_env: bool = True,
    ) -> IndexConfig:
        if isinstance(value, IndexConfig):
            return value
        value = {} if value is None else value
        if not isinstance(value, Mapping):
            raise ConfigError("index must be a dict")
        _check_keys("index", value, cls.KEYS)
        model = _opt_str("index.model", value.get("model"))
        if model is None and use_env:
            model = _env(env, "OPENAI_INDEX_MODEL")
        kw: dict[str, Any] = {
            "model": model,
            "summary_model": _opt_str("index.summary_model", value.get("summary_model")),
            "backend": Backend.from_value(value.get("backend"), env=env, use_env=use_env),
        }
        sp = value.get("storage_path")
        if sp is not None:
            if not isinstance(sp, (str, os.PathLike)) or not os.fspath(sp).strip():
                raise ConfigError("index.storage_path must be a non-empty path")
            kw["storage_path"] = Path(os.fspath(sp)).expanduser()
        if "summary_concurrency" in value:
            kw["summary_concurrency"] = _pos_int("index.summary_concurrency", value["summary_concurrency"], hi=64)
        if "summary_max_words" in value:
            kw["summary_max_words"] = _pos_int("index.summary_max_words", value["summary_max_words"], hi=2000)
        if "summary_reasoning_effort" in value:
            kw["summary_reasoning_effort"] = _opt_str("index.summary_reasoning_effort", value["summary_reasoning_effort"])
        if "use_embedded_toc" in value:
            if not isinstance(value["use_embedded_toc"], bool):
                raise ConfigError("index.use_embedded_toc must be a bool")
            kw["use_embedded_toc"] = value["use_embedded_toc"]
        if "optimize" in value:
            opt = value["optimize"]
            if opt is True:
                opt = "full"
            elif opt is False or opt is None:
                opt = "off"
            if opt not in ("full", "merge", "off"):
                raise ConfigError("index.optimize must be 'full', 'merge' or 'off'")
            kw["optimize"] = opt
        for key, hi in (("toc_check_page_num", 200), ("max_page_num_each_node", 1000), ("max_token_num_each_node", 1_000_000)):
            if key in value:
                kw[key] = _pos_int(f"index.{key}", value[key], hi=hi)
        return cls(**kw)


@dataclass(frozen=True)
class ChatConfig:
    """Chat settings (the ``chat=`` argument of :class:`glosa.GlosaClient`)."""

    model: str | None = None
    backend: Backend | None = None  # None: use the index backend
    max_turns: int = 10
    reasoning_effort: str | None = None
    temperature: float | None = None
    tool_char_budget: int = 95_000
    max_context_chars: int | None = None
    prompt_cache_key: str | None = None

    KEYS = frozenset(
        {
            "model",
            "backend",
            "max_turns",
            "reasoning_effort",
            "temperature",
            "tool_char_budget",
            "max_context_chars",
            "prompt_cache_key",
        }
    )

    @classmethod
    def from_value(
        cls,
        value: ChatConfig | Mapping[str, Any] | None,
        *,
        index: IndexConfig,
        env: Mapping[str, str] | None = None,
        use_env: bool = True,
    ) -> ChatConfig:
        if isinstance(value, ChatConfig):
            return value
        value = {} if value is None else value
        if not isinstance(value, Mapping):
            raise ConfigError("chat must be a dict")
        _check_keys("chat", value, cls.KEYS)
        model = _opt_str("chat.model", value.get("model"))
        if model is None and use_env:
            model = _env(env, "OPENAI_CHAT_MODEL")
        if model is None:
            model = index.model
        backend = None
        if value.get("backend") is not None:
            backend = Backend.from_value(value["backend"], fallback=index.backend, env=env, use_env=use_env)
        kw: dict[str, Any] = {"model": model, "backend": backend}
        if "max_turns" in value:
            kw["max_turns"] = _pos_int("chat.max_turns", value["max_turns"], hi=100)
        if "reasoning_effort" in value:
            kw["reasoning_effort"] = _opt_str("chat.reasoning_effort", value["reasoning_effort"])
        if value.get("temperature") is not None:
            t = value["temperature"]
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not (0 <= t <= 2):
                raise ConfigError("chat.temperature must be a number in [0, 2]")
            kw["temperature"] = float(t)
        if "tool_char_budget" in value:
            kw["tool_char_budget"] = _pos_int("chat.tool_char_budget", value["tool_char_budget"], lo=1000, hi=2_000_000)
        if value.get("max_context_chars") is not None:
            kw["max_context_chars"] = _pos_int(
                "chat.max_context_chars", value["max_context_chars"], lo=MIN_CONTEXT_CHARS
            )
        if "prompt_cache_key" in value:
            kw["prompt_cache_key"] = _opt_str("chat.prompt_cache_key", value["prompt_cache_key"])
        return cls(**kw)

    def require_model(self) -> str:
        if not self.model:
            raise ConfigError(
                "No chat model configured: pass chat={'model': ...} or set OPENAI_CHAT_MODEL"
            )
        return self.model
