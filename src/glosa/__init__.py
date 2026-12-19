"""glosa: vectorless, reasoning-based document indexing and chat over OpenAI-compatible servers.

``import glosa`` is deliberately cheap: it loads no third-party modules. The
HTTP client (httpx), the PDF engine (pypdfium2) and SQLite are imported only
when first needed.

Public names: :class:`GlosaClient`, :class:`ChatStream`, :class:`ChunkStream`,
:class:`AttrDict`, :func:`md_to_tree`, the error classes, ``__version__`` and the
:mod:`glosa.utils` helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .errors import (
    ConfigError,
    DocumentRejected,
    GlosaError,
    InvalidInputError,
    LLMError,
    NotFoundError,
)

if TYPE_CHECKING:  # pragma: no cover
    from . import utils
    from .chat import AttrDict, ChatStream, ChunkStream
    from .client import GlosaClient
    from .markdown import md_to_tree

__all__ = [
    "AttrDict",
    "ChatStream",
    "ChunkStream",
    "ConfigError",
    "DocumentRejected",
    "GlosaClient",
    "GlosaError",
    "InvalidInputError",
    "LLMError",
    "NotFoundError",
    "__version__",
    "md_to_tree",
    "utils",
]

_LAZY = {
    "GlosaClient": ("glosa.client", "GlosaClient"),
    "ChatStream": ("glosa.chat", "ChatStream"),
    "ChunkStream": ("glosa.chat", "ChunkStream"),
    "AttrDict": ("glosa.chat", "AttrDict"),
    "md_to_tree": ("glosa.markdown", "md_to_tree"),
}


def __getattr__(name: str) -> Any:  # PEP 562
    import importlib

    if name == "utils":  # ``glosa.utils.print_tree(...)`` without an explicit import
        return importlib.import_module("glosa.utils")
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'glosa' has no attribute {name!r}")
    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | {n for n in globals() if n.startswith("__") and n.endswith("__")})
