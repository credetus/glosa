"""Small text helpers shared across glosa (stdlib only, cheap to import)."""

from __future__ import annotations

import os
import re
import unicodedata

__all__ = [
    "MAX_NAME_BYTES",
    "clean_title",
    "clip",
    "estimate_tokens",
    "normalize_filename",
    "sanitize_filename",
    "scrub_surrogates",
    "truncate_filename",
]

# --------------------------------------------------------------------------- tokens


def estimate_tokens(text: str | None) -> int:
    """Cheap, dependency-free token estimate.

    About 4 ASCII characters per token, and 1 token per non-ASCII character
    (CJK and other scripts tokenize much denser). Deliberately conservative
    (slight over-estimate), so budget checks err on the safe side.
    """
    if not text:
        return 0
    n = len(text)
    try:
        text.encode("ascii")
        non_ascii = 0
    except UnicodeEncodeError:
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return (n - non_ascii + 3) // 4 + non_ascii


# --------------------------------------------------------------------------- sanitizing

_SURROGATES = re.compile(r"[\ud800-\udfff]")
# C0/C1 controls except \t \n \r, plus line/paragraph separators and bidi
# embedding/override/isolate controls (Trojan-source style spoofing).
_TITLE_CONTROLS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069\u2028\u2029\ufeff]"
)
_WS_RUN = re.compile(r"\s+")


def scrub_surrogates(text: str) -> str:
    """Replace lone surrogates (invalid in UTF-8) with U+FFFD."""
    if not text:
        return text
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return _SURROGATES.sub("\ufffd", text)


def clean_title(text: object, max_chars: int = 300) -> str:
    """Normalize a heading/bookmark title for storage and display.

    Removes surrogates, control and bidi-override characters, collapses
    whitespace, and caps the length (on a character boundary).
    """
    s = scrub_surrogates(str(text) if text is not None else "")
    s = _TITLE_CONTROLS.sub(" ", s)
    s = _WS_RUN.sub(" ", s).strip()
    if len(s) > max_chars:
        s = s[: max(1, max_chars - 1)].rstrip() + "\u2026"
    return s


def clip(text: str, max_chars: int) -> str:
    """Collapse whitespace and clip to ``max_chars`` with a ``... (+N chars)`` marker."""
    s = _WS_RUN.sub(" ", text or "").strip()
    if len(s) <= max_chars:
        return s
    return f"{s[:max_chars]}... (+{len(s) - max_chars} chars)"


# --------------------------------------------------------------------------- file names
# Ported from pageindex naming v1 (MIT, Copyright (c) 2025 Vectify AI).

MAX_NAME_BYTES = 180
_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_ILLEGAL = re.compile(r'[<>:"/\\|?*]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?$", re.I)
# The JavaScript whitespace set, narrower than Python's \s.
_WHITESPACE = re.compile(
    r"[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+"
)
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"'})


def normalize_filename(name: str) -> str:
    """Normalize Unicode, quote variants and whitespace; preserve case."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", name).translate(_QUOTES)).strip(" ")


def _prefix(value: str, max_bytes: int) -> str:
    return value.encode("utf-8")[: max(0, max_bytes)].decode("utf-8", errors="ignore")


def truncate_filename(name: str, max_bytes: int = MAX_NAME_BYTES, *, suffix: str = "") -> str:
    """Fit a name, its extension and a collision suffix into ``max_bytes`` of UTF-8."""
    base, ext = os.path.splitext(name)
    candidate = base + suffix + ext
    if len(candidate.encode("utf-8")) <= max_bytes:
        return candidate
    import hashlib  # lazy: OpenSSL's hashlib costs ~2 MB and only long names need it

    digest = hashlib.md5(name.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    ending = "_" + digest + suffix
    budget = max_bytes - len(ending.encode("utf-8"))
    if budget < 4:
        raise ValueError("Filename byte limit is too small for its suffix")
    first_bytes = len((base[:1] or "_").encode("utf-8"))
    ext = _prefix(ext, budget - first_bytes).rstrip(" .")
    base = _prefix(base, budget - len(ext.encode("utf-8"))) or "_"
    return base + ending + ext


def sanitize_filename(name: str, max_bytes: int = MAX_NAME_BYTES) -> str:
    """Return a clean, legal display name for a document."""
    name = _CONTROLS.sub("_", _SURROGATES.sub("\ufffd", name))
    name = _ILLEGAL.sub("_", normalize_filename(name)).rstrip(" .") or "untitled"
    if _RESERVED.fullmatch(name):
        name = "_" + name
    return truncate_filename(name, max_bytes)
