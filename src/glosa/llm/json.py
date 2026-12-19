# Derived from PageIndex (MIT, (c) 2025 Vectify AI).
"""Tolerant JSON extraction from model replies (stdlib only).

Models wrap JSON in code fences, surround it with prose, leave trailing commas
or write Python literals. :func:`parse_json` recovers the value without ever
rewriting the contents of a string: repairs are applied only to the text
outside string literals, and only after a candidate fails to parse as written.
"""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["loads_bounded", "nesting_exceeds", "parse_json", "parse_json_object"]

# Candidate slices tried per source text; bounds the work on adversarial input.
_MAX_CANDIDATES = 8
# Fenced blocks looked at per reply.
_MAX_FENCES = 4
# Nesting deeper than this is not a plausible model reply or server response.
# It is checked explicitly: Python's own limit is no bound, because from 3.14
# it depends on the stack size (with a large stack, 100,000 levels parse).
_MAX_DEPTH = 512

_FENCE = re.compile(r"```[ \t]*(?:[A-Za-z0-9_+-]*)[ \t]*\r?\n?(.*?)(?:```|\Z)", re.S)
_SPECIAL = re.compile(r'[\\"{}\[\]]')
_STR_SPECIAL = re.compile(r'[\\"]')
# One pass over the text: string literals are matched whole (and kept), so the
# other two alternatives only ever see text outside strings.
_REPAIR = re.compile(
    # A string literal, left untouched. The closing quote is optional, so an
    # unterminated string runs to the end in one match: without that, every
    # escaped quote inside it would start a new full-length scan (quadratic).
    r'"(?:[^"\\]|\\.)*"?'
    r"|,(?=\s*[}\]])"  # a trailing comma
    r"|(?<![\w$])(?:None|True|False)(?![\w$])",  # a Python literal
    re.S,
)
_NEEDS_REPAIR = re.compile(r",\s*[}\]]|(?<![\w$])(?:None|True|False)(?![\w$])")
_PY_LITERALS = {"None": "null", "True": "true", "False": "false"}
_DECODER = json.JSONDecoder(strict=False)  # raw newlines/tabs inside strings are accepted


def nesting_exceeds(text: str, limit: int = _MAX_DEPTH) -> bool:
    """True if ``{`` / ``[`` outside string literals nest deeper than ``limit``.

    Iterative and string-aware (quotes and escapes, as in JSON); closers only
    lower the depth, so unbalanced text is left to the parser to reject.
    """
    if text.count("{") + text.count("[") <= limit:
        return False
    depth = 0
    in_str = False
    pos = 0
    while True:
        m = (_STR_SPECIAL if in_str else _SPECIAL).search(text, pos)
        if m is None:
            return False
        ch = m.group()
        i = m.start()
        if in_str:
            if ch == "\\":
                pos = i + 2
                continue
            in_str = False  # closing quote
        elif ch == '"':
            in_str = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > limit:
                return True
        elif depth:
            depth -= 1
        pos = i + 1


def loads_bounded(data: str | bytes | bytearray) -> Any:
    """``json.loads`` that refuses nesting deeper than 512 levels on every Python.

    Raises:
        ValueError: not JSON (``json.JSONDecodeError``), or nested too deeply.
    """
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode(json.detect_encoding(data), "surrogatepass")  # as json.loads decodes
    if nesting_exceeds(data):
        raise ValueError(f"JSON nested deeper than {_MAX_DEPTH} levels")
    return json.loads(data)


def _loads(text: str) -> tuple[bool, Any]:
    if nesting_exceeds(text):
        return False, None
    try:
        value, end = _DECODER.raw_decode(text)
    except (ValueError, RecursionError):
        return False, None
    if text[end:].strip():
        return False, None
    return True, value


def _repair_sub(m: re.Match[str]) -> str:
    tok = m.group(0)
    if tok[0] == '"':
        return tok
    if tok == ",":
        return ""
    return _PY_LITERALS[tok]


def _repair(text: str) -> str:
    """Drop trailing commas and map Python ``None/True/False`` to JSON, outside strings only."""
    if not _NEEDS_REPAIR.search(text):
        return text
    return _REPAIR.sub(_repair_sub, text)


def _attempt(text: str) -> tuple[bool, Any]:
    ok, value = _loads(text)
    if ok:
        return ok, value
    repaired = _repair(text)
    if repaired is not text and repaired != text:
        return _loads(repaired)
    return False, None


def _match_end(text: str, start: int) -> int:
    """Index just past the bracket that closes the one at ``start``, or -1.

    String-aware (quotes and escapes) and iterative; a mismatched closer or
    nesting deeper than ``_MAX_DEPTH`` fails the candidate.
    """
    stack: list[str] = []
    in_str = False
    pos = start
    while True:
        m = (_STR_SPECIAL if in_str else _SPECIAL).search(text, pos)
        if m is None:
            return -1
        ch = m.group()
        i = m.start()
        if in_str:
            if ch == "\\":
                pos = i + 2
                continue
            in_str = False  # closing quote
        elif ch == '"':
            in_str = True
        elif ch == "{" or ch == "[":
            if len(stack) >= _MAX_DEPTH:
                return -1
            stack.append("}" if ch == "{" else "]")
        elif ch == "}" or ch == "]":
            if not stack or stack.pop() != ch:
                return -1
            if not stack:
                return i + 1
        pos = i + 1


def _candidates(text: str, openers: str) -> list[str]:
    """Balanced bracket slices of ``text`` (in order), then the reference fallback slice."""
    out: list[str] = []
    rx = re.compile("[" + re.escape(openers) + "]")
    pos = 0
    tries = 0
    while tries < _MAX_CANDIDATES:
        m = rx.search(text, pos)
        if m is None:
            break
        tries += 1
        start = m.start()
        end = _match_end(text, start)
        if end != -1:
            out.append(text[start:end])
            pos = end
        else:
            pos = start + 1
    # Last resort (the reference behaviour): first opener to the last closer.
    for opener, closer in (("{", "}"), ("[", "]")):
        if opener in openers:
            s, e = text.find(opener), text.rfind(closer)
            if s != -1 and e > s:
                out.append(text[s : e + 1])
    return out


def _parse(text: Any, openers: str, accept: type | tuple[type, ...] | None) -> Any:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    sources: list[str] = []
    if "```" in stripped:
        for m in _FENCE.finditer(stripped):
            body = m.group(1).strip()
            if body:
                sources.append(body)
            if len(sources) >= _MAX_FENCES:
                break
    sources.append(stripped)

    seen: set[str] = set()
    # 1. A whole source (the reply, or a fenced block) that is JSON as written or after repair.
    for src in sources:
        seen.add(src)
        ok, value = _attempt(src)
        if ok and (accept is None or isinstance(value, accept)):
            return value
    # 2. Bracketed slices inside each source.
    for src in sources:
        for cand in _candidates(src, openers):
            if cand in seen:
                continue
            seen.add(cand)
            ok, value = _attempt(cand)
            if ok and (accept is None or isinstance(value, accept)):
                return value
    return None


def parse_json(text: str) -> Any | None:
    """Parse the JSON value in a model reply, or return None on failure.

    Tries the reply as written, then the contents of ```json fences, then the
    first balanced ``{...}`` / ``[...]`` slices (prose around them is ignored).
    Each candidate is tried as written and then with repairs applied outside
    string literals only: trailing commas are removed and Python
    ``None``/``True``/``False`` become ``null``/``true``/``false``. Raw control
    characters inside strings are accepted. String contents are never rewritten.

    A reply that is entirely one JSON scalar (``42``, ``"yes"``) returns that
    scalar; embedded values are only found as objects or arrays.
    """
    return _parse(text, "{[", None)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Like :func:`parse_json`, but only a JSON object (dict) qualifies."""
    value = _parse(text, "{", dict)
    return value if isinstance(value, dict) else None
