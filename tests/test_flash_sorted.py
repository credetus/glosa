"""glosa.flash._sorted.SortedKeyList: the sortedcontainers semantics the layout code relies on."""

from __future__ import annotations

import bisect
import math
import random

import pytest

from glosa.flash._sorted import SortedKeyList, SortedList


class Box:
    """No __eq__: identity comparison, like the layout objects."""

    def __init__(self, x: float, tag: int) -> None:
        self.x = x
        self.tag = tag

    def __repr__(self) -> str:
        return f"Box({self.x}, {self.tag})"


def _flat_model(ops: list[tuple[str, Box]]) -> list[Box]:
    """A flat list with the documented semantics (valid for a total order)."""
    out: list[Box] = []
    for op, box in ops:
        keys = [b.x for b in out]
        if op == "add":
            out.insert(bisect.bisect_right(keys, box.x), box)
        else:
            out.remove(box)  # identity: Box has no __eq__
    return out


@pytest.mark.parametrize("load", [4, 1000])
def test_matches_flat_sorted_list_under_total_order(load: int) -> None:
    rng = random.Random(7)
    sl = SortedKeyList(key=lambda b: b.x)
    sl._load = load  # small loads exercise sublist splits and merges
    live: list[Box] = []
    ops: list[tuple[str, Box]] = []
    for i in range(3000):
        if live and rng.random() < 0.35:
            box = live.pop(rng.randrange(len(live)))
            sl.remove(box)
            ops.append(("remove", box))
        else:
            box = Box(rng.choice([0.0, 1.0, 2.5, 3.0, rng.uniform(-5, 5)]), i)
            sl.add(box)
            live.append(box)
            ops.append(("add", box))
        if i % 97 == 0:
            expected = _flat_model(ops)
            assert list(sl) == expected
            assert len(sl) == len(expected)
            probe = Box(rng.uniform(-5, 5), -1)
            keys = [b.x for b in expected]
            assert sl.bisect_left(probe) == bisect.bisect_left(keys, probe.x)
            assert sl.bisect_right(probe) == bisect.bisect_right(keys, probe.x)
            if expected:
                j = rng.randrange(len(expected))
                assert sl[j] is expected[j]
                assert sl[-1] is expected[-1]
    expected = _flat_model(ops)
    assert list(sl) == expected
    assert list(reversed(sl)) == expected[::-1]
    assert max(len(sub) for sub in sl._lists) <= 2 * load
    assert sl._maxes == [sl._key(sub[-1]) for sub in sl._lists]


def test_equal_keys_keep_insertion_order_and_remove_by_identity() -> None:
    sl = SortedKeyList(key=lambda b: b.x)
    a, b, c = Box(1, 0), Box(1, 1), Box(1, 2)
    for box in (a, b, c):
        sl.add(box)
    assert list(sl) == [a, b, c]
    sl.remove(b)
    assert list(sl) == [a, c]
    with pytest.raises(ValueError):
        sl.remove(Box(1, 9))  # same key, different object
    with pytest.raises(ValueError):
        sl.remove(Box(7, 9))
    sl.discard(Box(1, 9))
    assert len(sl) == 2 and a in sl and b not in sl
    assert sl.index(c) == 1


def test_nan_keys_follow_the_sublist_rules() -> None:
    # NaN compares False both ways: bisect_right over the maxima puts a NaN key
    # at the end of the last sublist, and a NaN maximum then makes every later
    # key land in the last sublist too.
    sl = SortedKeyList(key=lambda b: b.x)
    boxes = [Box(2.0, 0), Box(math.nan, 1), Box(1.0, 2), Box(3.0, 3)]
    for box in boxes:
        sl.add(box)
    # 2.0, then NaN appended (pos == len(maxes)), then 1.0: bisect_right([nan], 1.0)
    # is 1 -> appended after NaN; then 3.0 appended as well.
    assert [b.tag for b in sl] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        sl.remove(boxes[1])  # a NaN key never compares equal to itself
    sl.remove(boxes[3])
    assert [b.tag for b in sl] == [0, 1, 2]


def test_update_and_plain_sorted_list() -> None:
    sl = SortedList([5, 1, 3])
    sl.update([4, 2])
    assert list(sl) == [1, 2, 3, 4, 5]
    sl.update([0])
    assert list(sl) == [0, 1, 2, 3, 4, 5]
    assert sl[1:3] == [1, 2]
    assert sl.bisect_left(3) == 3 and sl.bisect_right(3) == 4
    sl.clear()
    assert len(sl) == 0 and list(sl) == [] and sl.bisect_left(1) == 0
