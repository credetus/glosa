"""Thread-safe token-usage accumulator (OpenAI usage shape)."""

from __future__ import annotations

import threading
from typing import Any

__all__ = ["Usage", "empty_usage", "normalize_usage"]


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        return max(0, int(value))
    except (OverflowError, ValueError):
        return 0


def empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }


def normalize_usage(raw: Any) -> dict[str, Any]:
    """Map a server ``usage`` object (any OpenAI-compatible flavour) to the canonical shape."""
    out = empty_usage()
    if not isinstance(raw, dict):
        return out
    pt = _int(raw.get("prompt_tokens", raw.get("input_tokens")))
    ct = _int(raw.get("completion_tokens", raw.get("output_tokens")))
    tt = _int(raw.get("total_tokens")) or pt + ct
    ptd = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    ctd = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    if not isinstance(ptd, dict):
        ptd = {}
    if not isinstance(ctd, dict):
        ctd = {}
    cached = _int(ptd.get("cached_tokens", raw.get("cache_read_input_tokens")))
    cache_write = _int(ptd.get("cache_write_tokens", raw.get("cache_creation_input_tokens")))
    out["prompt_tokens"] = pt
    out["completion_tokens"] = ct
    out["total_tokens"] = tt
    out["prompt_tokens_details"] = {"cached_tokens": cached, "cache_write_tokens": cache_write}
    out["completion_tokens_details"] = {"reasoning_tokens": _int(ctd.get("reasoning_tokens"))}
    return out


class Usage:
    """Sums usage across many (possibly concurrent) requests.

    ``to_dict()`` returns the canonical shape; with ``entries=True`` it also
    carries ``request_usage_entries`` (one canonical dict per request, plus the
    ``model`` that served it), as the chat API reports.
    """

    __slots__ = ("_entries", "_keep_entries", "_lock", "_total", "requests")

    def __init__(self, *, keep_entries: bool = False) -> None:
        self._lock = threading.Lock()
        self._total = empty_usage()
        self._keep_entries = keep_entries
        self._entries: list[dict[str, Any]] = []
        self.requests = 0

    def add(self, raw: Any, *, model: str | None = None) -> dict[str, Any]:
        entry = normalize_usage(raw)
        with self._lock:
            t = self._total
            t["prompt_tokens"] += entry["prompt_tokens"]
            t["completion_tokens"] += entry["completion_tokens"]
            t["total_tokens"] += entry["total_tokens"]
            t["prompt_tokens_details"]["cached_tokens"] += entry["prompt_tokens_details"]["cached_tokens"]
            t["prompt_tokens_details"]["cache_write_tokens"] += entry["prompt_tokens_details"]["cache_write_tokens"]
            t["completion_tokens_details"]["reasoning_tokens"] += entry["completion_tokens_details"]["reasoning_tokens"]
            self.requests += 1
            if self._keep_entries:
                e = dict(entry)
                if model:
                    e["model"] = model
                self._entries.append(e)
        return entry

    def to_dict(self, *, entries: bool | None = None) -> dict[str, Any]:
        with self._lock:
            t = self._total
            out = {
                "prompt_tokens": t["prompt_tokens"],
                "completion_tokens": t["completion_tokens"],
                "total_tokens": t["total_tokens"],
                "prompt_tokens_details": dict(t["prompt_tokens_details"]),
                "completion_tokens_details": dict(t["completion_tokens_details"]),
            }
            if entries if entries is not None else self._keep_entries:
                out["request_usage_entries"] = [dict(e) for e in self._entries]
        return out

    def __repr__(self) -> str:
        return f"Usage(requests={self.requests}, total_tokens={self._total['total_tokens']})"
