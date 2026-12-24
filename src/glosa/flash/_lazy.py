# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Lazily built keyword tables.

The layout heuristics name their keyword tables as module constants
(``SECTION_KEYWORDS_TRIE``, ``REFERENCES_SET``, ...). Building them at import
would parse the data files and allocate every table before any PDF is opened,
so each constant is a small proxy that builds its table on first use, once.

Tables over ``dictionaries.json`` lists are shared: every module asking for the
same lists gets the same proxy, so each table exists once per process. The raw
JSON is parsed for the build and dropped; only the compact table stays.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from typing import Any

__all__ = ["LazySet", "LazyTable", "dict_phrases", "dict_trie", "lazy_phrases", "lazy_trie"]

_BUILD_LOCK = threading.RLock()


def _after_fork_in_child() -> None:  # see glosa.pdf
    global _BUILD_LOCK
    _BUILD_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class _Lazy:
    __slots__ = ("_factory", "_value")

    def __init__(self, factory: Callable[[], Any]):
        self._factory: Callable[[], Any] | None = factory
        self._value: Any = None

    def get(self) -> Any:
        """The built table (built on the first call)."""
        value = self._value
        if value is None:
            with _BUILD_LOCK:
                value = self._value
                if value is None:
                    factory = self._factory
                    assert factory is not None
                    value = factory()
                    self._value = value
                    self._factory = None
        return value

    @property
    def built(self) -> bool:
        """Whether the table has been built."""
        return self._value is not None


class LazyTable(_Lazy):
    """Stands in for a keyword table (:class:`~glosa.flash.tokens.tries.PhraseSet` or
    :class:`~glosa.flash.tokens.tries.BuiltTrie`) until first use; the matching
    functions of :mod:`glosa.flash.tokens.tries` resolve it."""

    __slots__ = ()


class LazySet(_Lazy):
    """Stands in for a frozenset of strings until first use."""

    __slots__ = ()

    def __contains__(self, item: object) -> bool:
        return item in self.get()

    def __iter__(self) -> Iterator[str]:
        return iter(self.get())

    def __len__(self) -> int:
        return len(self.get())


def lazy_phrases(phrases: Callable[[], Any], case_fold: bool = True) -> LazyTable:
    """A prefix-match table (``PhraseSet``) over ``phrases()``, built on first use."""

    def build() -> Any:
        from .tokens.tries import PhraseSet

        return PhraseSet(phrases(), case_fold)

    return LazyTable(build)


def lazy_trie(phrases: Callable[[], Any], case_fold: bool = True) -> LazyTable:
    """An Aho-Corasick trie over ``phrases()``, built on first use (for tables that are searched anywhere in a token run)."""

    def build() -> Any:
        from .tokens.tries import TrieConfig, build_trie, set_case_fold

        return build_trie(phrases(), set_case_fold(TrieConfig(), case_fold))

    return LazyTable(build)


_SHARED: dict[tuple[str, ...], LazyTable] = {}


def _dict_lists(keys: tuple[str, ...]) -> Callable[[], list[str]]:
    def phrases() -> list[str]:
        from .data import dictionary

        out: list[str] = []
        for key in keys:
            out.extend(dictionary(key))
        return out

    return phrases


def _shared(kind: str, keys: tuple[str, ...], make: Callable[[Callable[[], list[str]]], LazyTable]) -> LazyTable:
    with _BUILD_LOCK:
        table = _SHARED.get((kind, *keys))
        if table is None:
            table = make(_dict_lists(keys))
            _SHARED[(kind, *keys)] = table
        return table


def dict_phrases(*keys: str) -> LazyTable:
    """The shared case-folded prefix-match table over the concatenated ``dictionaries.json`` lists ``keys``."""
    return _shared("phrases", keys, lazy_phrases)


def dict_trie(*keys: str) -> LazyTable:
    """The shared case-folded Aho-Corasick trie over the concatenated ``dictionaries.json`` lists ``keys``."""
    return _shared("trie", keys, lazy_trie)
