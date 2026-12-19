"""Measure glosa's peak memory per scenario, each in a fresh Python process.

Usage::

    uv run python scripts/bench_memory.py [--pdf PATH] [--repeat N]

Every scenario runs in its own subprocess and reports that process's peak
working set (Windows: ``PeakWorkingSetSize`` from ``GetProcessMemoryInfo``;
elsewhere: ``ru_maxrss``). The mock OpenAI-compatible server
(``tests/mock_llm.py``) runs in this parent process, so neither it nor its
recorded requests count against a scenario. No real model server is used and
no environment variables are read.

Scenarios:

* bare: an empty interpreter (the baseline);
* import: ``import glosa``;
* reads: a client on a prebuilt library: list, get, structure, outline, pages,
  tree with text;
* chat: one ``chat()`` with two tool calls, then a streamed run;
* flash parse: the no-LLM flash parse of the PDF (open, extract, prepare);
* submit: a full ``submit_document`` of the PDF (flash mode, mock model).

The default PDF is deepseek-r1.pdf (86 pages) from the local corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"


def _corpus_dirs(root: Path) -> list[Path]:
    """Folders searched for corpus PDFs: ``.cache/corpus``, then any folders listed
    in ``GLOSA_CORPUS_DIRS`` (os.pathsep-separated). The ``local`` corpus PDFs are
    not downloaded, so they are found only in one of these."""
    dirs = [root / ".cache" / "corpus"]
    dirs += [Path(d) for d in os.environ.get("GLOSA_CORPUS_DIRS", "").split(os.pathsep) if d]
    return dirs


CORPUS = _corpus_dirs(ROOT)

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TESTS))

PEAK = r"""
import json, sys
def _peak_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        psapi = ctypes.WinDLL("psapi")
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
"""

SCENARIOS: dict[str, str] = {
    "bare": "pass",
    "import": "import glosa",
    "reads": """
import glosa
c = glosa.GlosaClient(index={"model": "m", "storage_path": ARGS["store"], "backend": {"base_url": ARGS["url"], "api_key": "k"}})
docs = c.list_documents()["documents"]
for d in docs:
    c.get_document(d["id"])
    c.get_document_structure(d["id"])
    c.get_outline(d["id"])
    c.get_page_content(d["id"], "1-10")
    c.get_tree(d["id"], include_text=True)
c.close()
""",
    "chat": """
import glosa
c = glosa.GlosaClient(index={"model": "m", "storage_path": ARGS["store"], "backend": {"base_url": ARGS["url"], "api_key": "k"}})
doc_id = c.list_documents()["documents"][0]["id"]
answer = c.chat("What does the document say about training?", doc_id=doc_id, citations=True)
assert answer.startswith("The document"), answer
text = "".join(c.chat("And the results?", doc_id=doc_id, stream=True))
assert text.endswith("."), text
c.close()
""",
    "flash parse": """
from glosa.config import DEFAULT_LIMITS
from glosa.flash import extract_toc
from glosa.flash.api import prepare_structure, flash_rejection_reason
from glosa.pdf import PDFIUM_LOCK, open_pdf
with PDFIUM_LOCK:
    pdf = open_pdf(ARGS["pdf"], DEFAULT_LIMITS)
    try:
        result = extract_toc(pdf, limits=DEFAULT_LIMITS, close_document=True)
    finally:
        pdf.close()
structure, source = prepare_structure(result)
assert flash_rejection_reason(structure, source) is None
""",
    "submit": """
import glosa, warnings
warnings.simplefilter("ignore")
c = glosa.GlosaClient(index={"model": "m", "storage_path": ARGS["fresh"], "backend": {"base_url": ARGS["url"], "api_key": "k"}})
c.submit_document(ARGS["pdf"])
c.close()
""",
}

#: Targets from the design plan (MB): bare-relative ones are added to the measured bare peak.
TARGETS = {"import": ("bare +", 2), "reads": ("bare +", 8), "chat": ("<=", 40), "flash parse": ("<=", 70), "submit": ("<=", 85)}


def _find_pdf(name: str) -> Path | None:
    for folder in CORPUS:
        path = folder / name
        if path.is_file():
            return path
    return None


def _chat_reply(req: dict[str, Any]) -> dict[str, Any]:
    """Stateless chat script: structure, then a page read, then a cited answer."""
    from mock_llm import chat_response, plausible_reply, sse_chunks

    body = req.get("json") or {}
    if not body.get("tools"):
        return plausible_reply(req)
    messages = body.get("messages") or []
    tool_turns = sum(1 for m in messages if m.get("role") == "tool")
    names = [m.get("content", "") for m in messages if m.get("role") == "user"]
    doc = "document.pdf"
    for text in names:
        if '"' in str(text) and ".pdf" in str(text):
            doc = str(text).split('"')[1]
            break
    calls = [
        {"name": "get_document_structure", "arguments": {"doc_name": doc}},
        {"name": "get_page_content", "arguments": {"doc_name": doc, "pages": "1-3"}},
    ]
    if tool_turns < len(calls):
        call = {"id": f"call_{tool_turns}", **calls[tool_turns]}
        if body.get("stream"):
            return {"sse": sse_chunks(tool_calls=[call])}
        return chat_response("", tool_calls=[call])
    answer = f'The document describes its training pipeline <cite doc="{doc}" page="2"/>.'
    if body.get("stream"):
        return {"sse": sse_chunks(*[answer[i : i + 16] for i in range(0, len(answer), 16)])}
    return chat_response(answer)


def _run(name: str, args: dict[str, str]) -> tuple[float, float]:
    code = PEAK + f"\nARGS = json.loads({json.dumps(json.dumps(args))})\n" + SCENARIOS[name] + "\nprint(json.dumps({'peak': _peak_mb()}))\n"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    env["PYTHONPATH"] = str(SRC)
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=args["cwd"], env=env, capture_output=True, text=True, timeout=600
    )
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise SystemExit(f"scenario {name!r} failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])["peak"], elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pdf", type=Path, default=None, help="PDF for the parse and submit scenarios")
    parser.add_argument("--repeat", type=int, default=3, help="runs per scenario (the median is reported)")
    opts = parser.parse_args()
    pdf = opts.pdf or _find_pdf("deepseek-r1.pdf")
    if pdf is None or not pdf.is_file():
        raise SystemExit("deepseek-r1.pdf not found; pass --pdf PATH")

    import glosa
    from mock_llm import MockLLM

    server = MockLLM().start()
    server.default = _chat_reply
    with tempfile.TemporaryDirectory(prefix="glosa-bench-") as tmp:
        store = Path(tmp) / "library"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            builder = glosa.GlosaClient(
                index={"model": "m", "storage_path": str(store), "backend": server.backend()}
            )
            builder.submit_document(pdf)
            builder.close()
        rows = []
        bare = 0.0
        for name in SCENARIOS:
            peaks, times = [], []
            for i in range(max(1, opts.repeat)):
                fresh = Path(tmp) / f"fresh-{name.replace(' ', '_')}-{i}"
                args = {"store": str(store), "fresh": str(fresh), "pdf": str(pdf), "url": server.base_url, "cwd": tmp}
                peak, elapsed = _run(name, args)
                peaks.append(peak)
                times.append(elapsed)
                server.requests.clear()
            peak = statistics.median(peaks)
            if name == "bare":
                bare = peak
            rows.append((name, peak, peak - bare, statistics.median(times)))
        server.stop()

    print(f"glosa {glosa.__version__}, Python {sys.version.split()[0]}, {sys.platform}; PDF: {pdf.name}")
    print(f"peak working set, median of {max(1, opts.repeat)} fresh processes\n")
    print(f"| {'scenario':<12} | {'peak MB':>8} | {'over bare':>9} | {'wall s':>6} | target |")
    print(f"|{'-' * 14}|{'-' * 10}|{'-' * 11}|{'-' * 8}|{'-' * 8}|")
    for name, peak, over, wall in rows:
        target = TARGETS.get(name)
        if target is None:
            verdict = ""
        elif target[0] == "bare +":
            verdict = f"+{target[1]} {'ok' if over <= target[1] else 'OVER'}"
        else:
            verdict = f"{target[1]} {'ok' if peak <= target[1] else 'OVER'}"
        print(f"| {name:<12} | {peak:8.1f} | {over:+9.1f} | {wall:6.2f} | {verdict} |")


if __name__ == "__main__":
    main()
