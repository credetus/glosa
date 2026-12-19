# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Unicode-property matchers that replace the third-party ``regex`` module.

The layout heuristics used five patterns with ``\\p{Number}``, ``\\P{Number}``
and ``\\p{Lu}``, which the stdlib ``re`` cannot express. Each is implemented
here as a linear scanner over :func:`unicodedata.category` (``N*`` general
categories for Number, ``Lu`` for uppercase), returning what the callers read
from the match (the matched group, or a truth value). The equivalence with the
original pattern is spelled out on each function; the scanners never backtrack.

The whitespace class is the 25-code-point Unicode WhiteSpace + LineTerminator
set the layout code uses everywhere (``model.char_stats._UNICODE_WHITESPACE_CHARS``).
"""

from __future__ import annotations

from unicodedata import category

__all__ = [
    "WHITESPACE",
    "ends_with_dot_leader",
    "has_dot_leader_row",
    "is_number_char",
    "is_structural_number",
    "is_upper_char",
    "numbered_prefix",
    "numbering_prefix",
    "page_number_only",
]

WHITESPACE = frozenset(
    "\t\n\x0b\x0c\r \xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)

# ASCII 1-9 and fullwidth 1-9 (never zero, never fullwidth zero U+FF10).
_LEAD_DIGITS = frozenset("123456789\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19")
_ROMAN_UPPER = frozenset("IVX")
_A_TO_M_UPPER = frozenset("ABCDEFGHIJKLM")
_A_TO_M_ANY = frozenset("ABCDEFGHIJKLMabcdefghijklm")
_A_TO_H_ANY = frozenset("ABCDEFGHabcdefgh")
_ROMAN_LOWER = frozenset("ivx")
_NUMBERING_STOPS = frozenset(".\uff0e\uff61\u3002):")  # . ． ｡ 。 ) :
_LETTER_STOPS = frozenset(".\uff0e\uff61\u3002)")  # . ． ｡ 。 )
_NUMBERED_SEPARATORS = frozenset(" .-")


def is_number_char(ch: str) -> bool:
    """``\\p{Number}``: general category Nd, Nl or No."""
    return category(ch)[0] == "N"


def is_upper_char(ch: str) -> bool:
    """``\\p{Lu}``."""
    return category(ch) == "Lu"


def _number_run_end(text: str, start: int) -> int:
    """End of the run of Number characters starting at ``start``."""
    n = len(text)
    while start < n and category(text[start])[0] == "N":
        start += 1
    return start


def _at_end(text: str, pos: int) -> bool:
    """``$`` without MULTILINE: the end, or just before a final newline."""
    n = len(text)
    return pos == n or (pos == n - 1 and text[pos] == "\n")


def page_number_only(text: str) -> str | None:
    """Group 1 of ``^[ |]*([1-9１-９]\\p{Number}*)[ |]*\\Z``, or None.

    The separators are never Numbers, so every quantifier is forced: skip the
    leading ``' '``/``'|'`` run, take a lead digit and its Number run, and the
    rest must be all ``' '``/``'|'``.
    """
    n = len(text)
    i = 0
    while i < n and text[i] in " |":
        i += 1
    if i >= n or text[i] not in _LEAD_DIGITS:
        return None
    j = _number_run_end(text, i + 1)
    k = j
    while k < n and text[k] in " |":
        k += 1
    return text[i:j] if k == n else None


def has_dot_leader_row(text: str) -> bool:
    """Whether ``([.][WS]*){5,}[WS]*[1-9１-９]\\p{Number}*\\Z`` is found anywhere in ``text``.

    The match must end the string with a lead digit and a Number run. The
    character before the lead digit has to be a period or whitespace, so the
    lead digit is the first character of the maximal trailing Number run. The
    run of periods and whitespace before it then needs at least five periods.
    """
    n = len(text)
    start = n
    while start > 0 and category(text[start - 1])[0] == "N":
        start -= 1
    if start == n or text[start] not in _LEAD_DIGITS:
        return False
    dots = 0
    i = start - 1
    while i >= 0:
        ch = text[i]
        if ch == ".":
            dots += 1
            if dots >= 5:
                return True
        elif ch not in WHITESPACE:
            break
        i -= 1
    return False


def ends_with_dot_leader(text: str, minimum: int) -> bool:
    """Whether ``([.][WS]*){minimum,}\\Z`` is found anywhere in ``text``.

    A match is a suffix that starts with a period and holds only periods and
    whitespace, with at least ``minimum`` periods. One exists exactly when the
    maximal trailing run of periods and whitespace holds ``minimum`` periods
    (the suffix starting at the run's first period holds them all). A single
    backwards scan, where ``re.search`` with the pattern is quadratic on a
    long run of ". . ." that does not end the string.
    """
    dots = 0
    i = len(text) - 1
    while i >= 0:
        ch = text[i]
        if ch == ".":
            dots += 1
            if dots >= minimum:
                return True
        elif ch not in WHITESPACE:
            break
        i -= 1
    return False


def numbered_prefix(text: str) -> str | None:
    """Group 1 of ``^([1-9１-９]\\p{Number}*)[ .-](?:[WS]|\\p{Lu})``, or None."""
    n = len(text)
    if n == 0 or text[0] not in _LEAD_DIGITS:
        return None
    j = _number_run_end(text, 1)
    if j + 1 >= n or text[j] not in _NUMBERED_SEPARATORS:
        return None
    follower = text[j + 1]
    if follower in WHITESPACE or category(follower) == "Lu":
        return text[:j]
    return None


def is_structural_number(text: str) -> bool:
    """Whether ``^(?:[A-M]*\\p{Number}+[A-Ma-m]?|[A-Ma-m]\\p{Number}*|[IVX]+)\\Z`` matches."""
    n = len(text)
    if n == 0:
        return False
    # [A-M]* \p{Number}+ [A-Ma-m]?  (letters are never Numbers: boundaries are forced)
    i = 0
    while i < n and text[i] in _A_TO_M_UPPER:
        i += 1
    j = _number_run_end(text, i)
    if j > i and (j == n or (j == n - 1 and text[j] in _A_TO_M_ANY)):
        return True
    # [A-Ma-m] \p{Number}*
    if text[0] in _A_TO_M_ANY and _number_run_end(text, 1) == n:
        return True
    # [IVX]+
    return all(ch in _ROMAN_UPPER for ch in text)


def _numbering_stop(text: str, pos: int) -> bool:
    """``(?:[.．｡。):]|-\\P{Number}|-$|[WS]|$)`` at ``pos``."""
    n = len(text)
    if pos < n:
        ch = text[pos]
        if ch in _NUMBERING_STOPS or ch in WHITESPACE:
            return True
        if ch == "-":
            return pos + 1 == n or category(text[pos + 1])[0] != "N"
    return _at_end(text, pos)


def numbering_prefix(text: str) -> tuple[str | None, str | None, str | None] | None:
    """Groups 1-3 of the section-numbering prefix pattern, or None when it does not match.

    Pattern::

        ^(?:([IVX]+|[1-9１-９]\\p{Number}?)(?:[.．｡。):]|-\\P{Number}|-$|[WS]|$)
           |(?:([A-Ha-h])|([ivx]))[.．｡。)])

    No terminator starts with a Roman letter or a Number, so a shorter ``[IVX]+``
    run or an empty ``\\p{Number}?`` can never rescue a failed terminator.
    """
    n = len(text)
    if n == 0:
        return None
    first = text[0]
    if first in _ROMAN_UPPER:
        k = 1
        while k < n and text[k] in _ROMAN_UPPER:
            k += 1
        if _numbering_stop(text, k):
            return text[:k], None, None
    elif first in _LEAD_DIGITS:
        k = 2 if n > 1 and category(text[1])[0] == "N" else 1
        if _numbering_stop(text, k):
            return text[:k], None, None
    if n > 1 and text[1] in _LETTER_STOPS:
        if first in _A_TO_H_ANY:
            return None, first, None
        if first in _ROMAN_LOWER:
            return None, None, first
    return None
