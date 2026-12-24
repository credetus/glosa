# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Packaged data tables of the flash engine.

Nothing is read at import. Files are read through :mod:`importlib.resources`
(so they also work from a zip or wheel). The keyword lists are parsed only to
build their compact tables (:mod:`glosa.flash._lazy`) and are not kept; the two
small per-glyph tables are kept for the process once loaded.

Files:

* ``dictionaries.json``: 17 keyword lists (section names, references, figure
  labels, institution words, ...), keyed by list name.
* ``boilerplate_phrases.json``: publisher/acknowledgement boilerplate phrases.
* ``normalized_unicodes.json``: per-glyph Unicode substitutions (not NFKC).
* ``script_bucket_table.bin``: script bucket (1..10) per 16-code-point BMP
  block, one byte each (4096 bytes).
"""

from __future__ import annotations

import json
import os
import threading
from importlib import resources
from typing import Any

__all__ = [
    "dictionaries",
    "dictionary",
    "normalized_unicodes",
    "read_json",
    "script_buckets",
]

_LOCK = threading.RLock()


def _after_fork_in_child() -> None:  # see glosa.pdf
    global _LOCK
    _LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)

_CACHE: dict[str, Any] = {}

_SCRIPT_TABLE_SIZE = 4096


def read_json(name: str) -> Any:
    """Parse the packaged JSON file ``name`` (not cached)."""
    return json.loads(resources.files(__name__).joinpath(name).read_text(encoding="utf-8"))


def _cached(name: str, build: Any) -> Any:
    value = _CACHE.get(name)
    if value is None:
        with _LOCK:
            value = _CACHE.get(name)
            if value is None:
                value = build()
                _CACHE[name] = value
    return value


def dictionaries() -> dict[str, list[str]]:
    """The keyword lists of ``dictionaries.json`` (parsed on every call, not kept)."""
    return read_json("dictionaries.json")


def dictionary(key: str) -> list[str]:
    """One keyword list of ``dictionaries.json``, or ``[]`` (parsed on every call, not kept)."""
    return list(dictionaries().get(key, []))


def normalized_unicodes() -> dict[str, str]:
    """Single code point -> replacement string (ligatures, spacing diacritics, ...), loaded once."""
    return _cached("normalized_unicodes", lambda: read_json("normalized_unicodes.json"))


def _read_script_buckets() -> bytes:
    blob = resources.files(__name__).joinpath("script_bucket_table.bin").read_bytes()
    if len(blob) != _SCRIPT_TABLE_SIZE:
        raise RuntimeError(f"script_bucket_table.bin has {len(blob)} bytes, expected {_SCRIPT_TABLE_SIZE}")
    return blob


def script_buckets() -> bytes:
    """Script bucket per ``codepoint >> 4`` for the BMP, as 4096 bytes, loaded once."""
    return _cached("script_buckets", _read_script_buckets)
