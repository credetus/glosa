"""The Unicode-property scanners in glosa.flash._unicode against the patterns they replace.

The original patterns used the third-party ``regex`` module (``\\p{Number}``,
``\\P{Number}``, ``\\p{Lu}``). Here each pattern is rebuilt for the stdlib ``re``
with explicit character classes from ``unicodedata`` and the scanner is
checked against it on hand-picked and random strings.
"""

from __future__ import annotations

import random
import re
import sys
import unicodedata

import pytest

from glosa.flash import _unicode as u
from glosa.flash.model.char_stats import _UNICODE_WHITESPACE_CHARS, _UNICODE_WHITESPACE_CLASS


def _class_of(pred) -> str:
    chars = [chr(cp) for cp in range(sys.maxunicode + 1) if not 0xD800 <= cp <= 0xDFFF and pred(chr(cp))]
    return "".join(re.escape(ch) for ch in chars)


NUM = _class_of(lambda ch: unicodedata.category(ch)[0] == "N")
LU = _class_of(lambda ch: unicodedata.category(ch) == "Lu")
WS = _UNICODE_WHITESPACE_CLASS
P_NUM = f"[{NUM}]"
NOT_NUM = f"[^{NUM}]"

DOT_LEADER = re.compile(r"([.][" + WS + r"]*){5,}[" + WS + r"]*[1-9１-９]" + P_NUM + r"*\Z")
PAGE_ONLY = re.compile(r"^[ |]*([1-9１-９]" + P_NUM + r"*)[ |]*\Z")
NUMBERED = re.compile(r"^([1-9１-９]" + P_NUM + r"*)[ .-](?:[" + WS + r"]|[" + LU + r"])")
STRUCTURAL = re.compile(r"^(?:[A-M]*" + P_NUM + r"+[A-Ma-m]?|[A-Ma-m]" + P_NUM + r"*|[IVX]+)\Z")
NUMBERING = re.compile(
    r"^(?:([IVX]+|[1-9１-９]" + P_NUM + r"?)(?:[.．｡。):]|-" + NOT_NUM + r"|-$|[" + WS + r"]|$)"
    r"|(?:([A-Ha-h])|([ivx]))[.．｡。)])"
)

# Characters that exercise every branch: digits of several scripts, roman and
# letter labels, separators, whitespace, uppercase/lowercase, terminators.
ALPHABET = list(
    "0123456789０１２３４５６７８９٣३²½Ⅻ①"
    "IVXivxABCDHMNabchmnzÉé"
    " .-|):;,\t\n\u00a0\u2003\u3000\ufeff\u0085"
    "．｡。"
)

SAMPLES = [
    "", "1", "0", "12", "１２", "1.", "1. Intro", "1 Intro", "1-A", "1-2", "1-", "1-\n", "1\n", "12\n", "123",
    "IV.", "IV", "IVX Title", "IVa", "a.", "a)", "i.", "x)", "h.", "j.", "B.", "A1", "AB12c", "M3m", "N3",
    "...... 12", ". . . . . 7", "....12", "Intro ......... ３", "x..... 0", "..... 1²", "|  12 |", " 7", "07",
    "1\u00a0A", "3 a", "3.\u3000", "2-x", "5 \n", "²", "Ⅻ.", "۳. Title", "1.2.3 Results",
]


def _random_strings(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 9))) for _ in range(n)]


CASES = SAMPLES + _random_strings(4000, 20251)


def test_whitespace_set_is_the_layout_set() -> None:
    assert u.WHITESPACE == frozenset(_UNICODE_WHITESPACE_CHARS)
    assert len(u.WHITESPACE) == 25


@pytest.mark.parametrize("text", CASES[:200])
def test_samples_agree(text: str) -> None:
    _check(text)


def test_random_strings_agree() -> None:
    for text in CASES:
        _check(text)


def _check(text: str) -> None:
    assert u.has_dot_leader_row(text) == bool(DOT_LEADER.search(text)), text
    m = PAGE_ONLY.match(text)
    assert u.page_number_only(text) == (m.group(1) if m else None), text
    m = NUMBERED.match(text)
    assert u.numbered_prefix(text) == (m.group(1) if m else None), text
    assert u.is_structural_number(text) == bool(STRUCTURAL.match(text)), text
    m = NUMBERING.match(text)
    assert u.numbering_prefix(text) == (m.groups() if m else None), text


def test_category_helpers() -> None:
    assert u.is_number_char("٣") and u.is_number_char("²") and u.is_number_char("Ⅻ")
    assert not u.is_number_char("a")
    assert u.is_upper_char("É") and not u.is_upper_char("é")
