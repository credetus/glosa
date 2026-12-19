# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""A small sorted-key list on ``bisect``, a stand-in for ``sortedcontainers.SortedKeyList``.

The layout heuristics keep a few per-page and per-cluster structures sorted by
a key (reading order, left edge, heading score). Their output depends on the
exact semantics of the structure they were calibrated with, so this class
reproduces them, including the behaviour under keys that are not totally
ordered (NaN coordinates):

* values live in sublists of at most ``2 * load`` entries; ``_maxes[i]`` is the
  key of the last value of sublist ``i`` (the load factor is 1000);
* ``add`` locates the sublist with ``bisect_right`` over ``_maxes``; a key not
  below the last maximum is appended to the last sublist, otherwise it is
  inserted with ``bisect_right`` (after any equal keys) into its sublist;
* ``bisect_left``/``bisect_right`` bisect ``_maxes`` first, then the sublist;
* ``remove``/``discard`` scan the equal-key run from ``bisect_left`` and drop the
  first value that compares ``==`` (identity for the layout objects);
* iteration and indexing follow sublist order.

With a total order this is the same as one flat sorted list. Sublists are split
when they grow past ``2 * load`` and merged with a neighbour when they shrink to
``load // 2`` or less, exactly as the original does, so non-total orders take the
same code paths too.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator
from itertools import chain
from typing import Any

__all__ = ["SortedKeyList", "SortedList"]

_LOAD = 1000


def _identity(value: Any) -> Any:
    return value


class SortedKeyList:
    """Values kept in ascending ``key(value)`` order; equal keys keep insertion order."""

    __slots__ = ("_key", "_keys", "_len", "_lists", "_load", "_maxes")

    def __init__(self, iterable: Iterable[Any] | None = None, key: Callable[[Any], Any] | None = None):
        self._key: Callable[[Any], Any] = key if key is not None else _identity
        self._len = 0
        self._load = _LOAD
        self._lists: list[list[Any]] = []
        self._keys: list[list[Any]] = []
        self._maxes: list[Any] = []
        if iterable is not None:
            self.update(iterable)

    # ------------------------------------------------------------------ basics

    @property
    def key(self) -> Callable[[Any], Any]:
        """The key function."""
        return self._key

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[Any]:
        return chain.from_iterable(self._lists)

    def __reversed__(self) -> Iterator[Any]:
        return chain.from_iterable(map(reversed, reversed(self._lists)))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)!r}, key={self._key!r})"

    def clear(self) -> None:
        """Remove every value."""
        self._len = 0
        self._lists.clear()
        self._keys.clear()
        self._maxes.clear()

    # ------------------------------------------------------------------ mutation

    def add(self, value: Any) -> None:
        """Insert ``value`` after any values with an equal key."""
        lists, keys, maxes = self._lists, self._keys, self._maxes
        k = self._key(value)
        if maxes:
            pos = bisect_right(maxes, k)
            if pos == len(maxes):
                pos -= 1
                lists[pos].append(value)
                keys[pos].append(k)
                maxes[pos] = k
            else:
                idx = bisect_right(keys[pos], k)
                lists[pos].insert(idx, value)
                keys[pos].insert(idx, k)
            self._expand(pos)
        else:
            lists.append([value])
            keys.append([k])
            maxes.append(k)
        self._len += 1

    def update(self, iterable: Iterable[Any]) -> None:
        """Add every value of ``iterable``."""
        values = sorted(iterable, key=self._key)
        if self._maxes:
            if len(values) * 4 >= self._len:
                values = [*chain.from_iterable(self._lists), *values]
                values.sort(key=self._key)
                self.clear()
            else:
                for value in values:
                    self.add(value)
                return
        load = self._load
        self._lists.extend(values[pos:pos + load] for pos in range(0, len(values), load))
        self._keys.extend([self._key(v) for v in sub] for sub in self._lists)
        self._maxes.extend(sub[-1] for sub in self._keys)
        self._len = len(values)

    def _expand(self, pos: int) -> None:
        keys = self._keys
        if len(keys[pos]) > (self._load << 1):
            lists, maxes, load = self._lists, self._maxes, self._load
            lists_pos, keys_pos = lists[pos], keys[pos]
            half, half_keys = lists_pos[load:], keys_pos[load:]
            del lists_pos[load:]
            del keys_pos[load:]
            maxes[pos] = keys_pos[-1]
            lists.insert(pos + 1, half)
            keys.insert(pos + 1, half_keys)
            maxes.insert(pos + 1, half_keys[-1])

    def _delete(self, pos: int, idx: int) -> None:
        lists, keys, maxes = self._lists, self._keys, self._maxes
        keys_pos, lists_pos = keys[pos], lists[pos]
        del keys_pos[idx]
        del lists_pos[idx]
        self._len -= 1
        if len(keys_pos) > (self._load >> 1):
            maxes[pos] = keys_pos[-1]
        elif len(keys) > 1:
            if not pos:
                pos += 1
            prev = pos - 1
            keys[prev].extend(keys[pos])
            lists[prev].extend(lists[pos])
            maxes[prev] = keys[prev][-1]
            del lists[pos]
            del keys[pos]
            del maxes[pos]
            self._expand(prev)
        elif keys_pos:
            maxes[pos] = keys_pos[-1]
        else:
            del lists[pos]
            del keys[pos]
            del maxes[pos]

    def _find(self, value: Any) -> tuple[int, int] | None:
        """``(pos, idx)`` of the first value ``== value`` in its equal-key run, or None."""
        maxes = self._maxes
        if not maxes:
            return None
        k = self._key(value)
        pos = bisect_left(maxes, k)
        if pos == len(maxes):
            return None
        lists, keys = self._lists, self._keys
        idx = bisect_left(keys[pos], k)
        len_keys = len(keys)
        len_sub = len(keys[pos])
        while True:
            if keys[pos][idx] != k:
                return None
            if lists[pos][idx] == value:
                return pos, idx
            idx += 1
            if idx == len_sub:
                pos += 1
                if pos == len_keys:
                    return None
                len_sub = len(keys[pos])
                idx = 0

    def discard(self, value: Any) -> None:
        """Remove ``value`` if present (looked up by its current key, then ``==``)."""
        found = self._find(value)
        if found is not None:
            self._delete(*found)

    def remove(self, value: Any) -> None:
        """Remove ``value``; raise ValueError when it is not present."""
        found = self._find(value)
        if found is None:
            raise ValueError(f"{value!r} not in list")
        self._delete(*found)

    def __contains__(self, value: Any) -> bool:
        return self._find(value) is not None

    # ------------------------------------------------------------------ lookup

    def _loc(self, pos: int, idx: int) -> int:
        total = idx
        lists = self._lists
        for i in range(pos):
            total += len(lists[i])
        return total

    def bisect_key_left(self, k: Any) -> int:
        """Insertion index for key ``k`` before any equal keys."""
        maxes = self._maxes
        if not maxes:
            return 0
        pos = bisect_left(maxes, k)
        if pos == len(maxes):
            return self._len
        return self._loc(pos, bisect_left(self._keys[pos], k))

    def bisect_key_right(self, k: Any) -> int:
        """Insertion index for key ``k`` after any equal keys."""
        maxes = self._maxes
        if not maxes:
            return 0
        pos = bisect_right(maxes, k)
        if pos == len(maxes):
            return self._len
        return self._loc(pos, bisect_right(self._keys[pos], k))

    def bisect_left(self, value: Any) -> int:
        """``bisect_key_left(key(value))``."""
        return self.bisect_key_left(self._key(value))

    def bisect_right(self, value: Any) -> int:
        """``bisect_key_right(key(value))``."""
        return self.bisect_key_right(self._key(value))

    bisect = bisect_right

    def __getitem__(self, index: int) -> Any:
        if isinstance(index, slice):
            return list(self)[index]
        n = self._len
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("list index out of range")
        for sub in self._lists:
            if index < len(sub):
                return sub[index]
            index -= len(sub)
        raise IndexError("list index out of range")  # pragma: no cover - unreachable

    def index(self, value: Any) -> int:
        """Position of ``value`` (by key, then ``==``); ValueError when absent."""
        found = self._find(value)
        if found is None:
            raise ValueError(f"{value!r} is not in list")
        return self._loc(*found)


class SortedList(SortedKeyList):
    """A :class:`SortedKeyList` keyed by the values themselves."""

    __slots__ = ()

    def __init__(self, iterable: Iterable[Any] | None = None):
        super().__init__(iterable, key=None)

