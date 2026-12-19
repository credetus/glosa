"""Flash memory behaviour: plain-data results, early document release, shared
token data, and (on Windows, with the corpus present) the peak working set of
a fresh-process extraction."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import find_corpus_pdf

_PLAIN = (dict, list, str, int, float, bool, type(None))


def _assert_plain(value: object, path: str = "result") -> None:
    """Every container and leaf is exactly a builtin plain type (no subclasses, no engine objects)."""
    stack = [(value, path)]
    while stack:
        item, where = stack.pop()
        assert type(item) in _PLAIN, f"{where}: {type(item).__name__}"
        if type(item) is dict:
            for key, child in item.items():
                assert type(key) is str, f"{where}: key {type(key).__name__}"
                stack.append((child, f"{where}.{key}"))
        elif type(item) is list:
            stack.extend((child, f"{where}[{index}]") for index, child in enumerate(item))


def _pdf(name: str) -> Path:
    path = find_corpus_pdf(name)
    if path is None:
        pytest.skip(f"{name} is not available locally")
    return path


def test_result_is_plain_and_close_document_matches() -> None:
    import pypdfium2

    from glosa.flash import extract_toc

    path = _pdf("attention.pdf")
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        kept = extract_toc(pdf)
        assert len(pdf) == 15  # left open by default
    finally:
        pdf.close()
    _assert_plain(kept)

    pdf = pypdfium2.PdfDocument(str(path))
    try:
        closed = extract_toc(pdf, close_document=True)
        assert pdf.raw is None  # closed by the call, after the last page was read
    finally:
        pdf.close()  # a second close is a no-op
    assert closed == kept
    assert extract_toc(path) == kept
    for flag in (False, True):
        pdf = pypdfium2.PdfDocument(str(path))
        try:
            assert extract_toc(pdf, use_embedded_toc=False, close_document=flag) == extract_toc(
                path, use_embedded_toc=False
            )
        finally:
            pdf.close()


def test_close_document_on_blank_document() -> None:
    import pypdfium2

    from glosa.flash import extract_toc

    pdf = pypdfium2.PdfDocument.new()
    for _ in range(2):
        pdf.new_page(612, 792).close()
    result = extract_toc(pdf, close_document=True)
    assert pdf.raw is None
    pdf.close()
    assert result["page_texts"] == ["", ""] and result["structure"] == []
    _assert_plain(result)


def test_shared_token_data_matches_unshared() -> None:
    """Token texts pooled per extraction and anchors shared per span give the same tokens as fresh ones."""
    import pypdfium2

    from glosa.flash.pages import build_pages
    from glosa.flash.tokens import LineTokenizer
    from glosa.flash.tokens.tokenizer import shared_token_strings, tokenize_block

    pdf = pypdfium2.PdfDocument(str(_pdf("bitcoin.pdf")))
    try:
        pages, _stats = build_pages(pdf)
    finally:
        pdf.close()
    blocks = [block for page in pages for block in page.output_slot]
    assert blocks

    def fresh(block):
        tokenizer = LineTokenizer()
        tokenizer.strings = None
        for line in block.primary_slot:
            tokenizer.add_line(line)
        return list(tokenizer.tokens())

    seen: dict[str, str] = {}
    with shared_token_strings():
        for block in blocks:
            block.tokens_cache = None
            shared = list(tokenize_block(block))
            plain = fresh(block)
            assert len(shared) == len(plain)
            for a, b in zip(shared, plain):
                assert (a.type, a.str, a.boundary_slot, a.primary_slot, a.secondary_slot) == (
                    b.type, b.str, b.boundary_slot, b.primary_slot, b.secondary_slot
                )
                assert [(r.line, r.anchor_span) for r in a.anchor_ranges] == [
                    (r.line, r.anchor_span) for r in b.anchor_ranges
                ]
                assert type(a.anchor_ranges) is tuple
                # one string object per distinct text inside the pool
                assert seen.setdefault(a.str, a.str) is a.str
    with shared_token_strings():
        pass
    from glosa.flash.tokens import tokenizer as tokenizer_module

    assert getattr(tokenizer_module._POOL, "strings", None) is None  # released after the extraction


def test_page_graph_is_freed_without_the_cycle_collector() -> None:
    """Nothing the layout graph reaches sits in a reference cycle: it is freed by
    reference counting when extract_toc returns, not at some later collection."""
    import gc

    import pypdfium2

    from glosa.flash import extract_toc

    path = _pdf("deepseek-r1.pdf")
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        gc.collect()
        gc.disable()
        try:
            result = extract_toc(pdf)
            unreachable = gc.collect()
        finally:
            gc.enable()
    finally:
        pdf.close()
    assert result["structure"]
    # A few small closures and ctypes array types remain (hundreds of objects);
    # the page graph alone is tens of thousands.
    assert unreachable < 3000, unreachable


_CHILD = r"""
import ctypes, ctypes.wintypes, json, sys
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
def peak():
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / 1048576
import glosa.flash
from glosa.flash import data
tables = sorted(data._CACHE)
import pypdfium2
mode = sys.argv[2]
if mode == "path":
    result = glosa.flash.extract_toc(sys.argv[1])
else:
    pdf = pypdfium2.PdfDocument(sys.argv[1])
    result = glosa.flash.extract_toc(pdf, close_document=True)
print(json.dumps({"peak_mb": peak(), "tables": tables, "nodes": len(result["structure"])}))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="working-set probe uses the Win32 API")
@pytest.mark.parametrize("mode", ["path", "close"])
def test_fresh_process_peak_working_set(mode: str) -> None:
    path = _pdf("deepseek-r1.pdf")
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _CHILD, str(path), mode],
        capture_output=True, text=True, timeout=300, env=env, check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["tables"] == []  # importing glosa.flash loads no data
    assert out["nodes"] > 0
    assert out["peak_mb"] <= 70.0, out
