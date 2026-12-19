"""OpenAI-compatible Chat Completions client.

``import glosa.llm`` stays free of third-party modules: :class:`LLMClient` and
:class:`StreamHandle` live in :mod:`glosa.llm.http` (the only module that
imports httpx) and are loaded on first attribute access (PEP 562).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .json import parse_json, parse_json_object
from .sse import ChatResult
from .usage import Usage, empty_usage, normalize_usage

if TYPE_CHECKING:  # pragma: no cover
    from .http import LLMClient, StreamHandle

__all__ = [
    "ChatResult",
    "LLMClient",
    "StreamHandle",
    "Usage",
    "empty_usage",
    "normalize_usage",
    "parse_json",
    "parse_json_object",
]

_LAZY = frozenset({"LLMClient", "StreamHandle"})


def __getattr__(name: str) -> Any:  # PEP 562
    if name in _LAZY:
        from . import http

        value = getattr(http, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'glosa.llm' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
