#!/usr/bin/env python3
"""Generate the flash-mode parity goldens from the reference implementation.

The reference is pageindex 0.8.13 ``flash.main.extract_toc(path, workers=1,
use_embedded_toc=...)``, run read-only from an interpreter that has it
installed: ``--ref-python``, else ``$GLOSA_REF_PYTHON``, else this interpreter
when it has pageindex. Every corpus
PDF (``tests/golden/corpus.json``) is run for ``use_embedded_toc`` in
(True, False) under two configurations:

* ``patched``: the PyPDF2 repair channel is disabled and the page view box is
  taken from PDFium's ``FPDF_GetPageBoundingBox``. glosa replicates exactly
  this configuration, so these are the parity goldens:
  ``tests/golden/<stem>.<toc|notoc>.json``.
* ``stock``: no patches, to measure what dropping PyPDF2 costs:
  ``tests/golden/stock/<stem>.<toc|notoc>.json`` plus ``stock/summary.json``.

Goldens store page-text hashes and lengths only (the documents are
copyrighted). Full page texts and per-page span dumps go to the gitignored
``.cache/golden_debug/``. ``tests/golden/README.md`` documents the patch.

This file is both the orchestrator (stdlib only, any Python >= 3.10) and the
worker (``--worker``), which runs inside the reference interpreter as
``python -I -B make_golden.py --worker ...``, one process per run. The worker
imports only ``pageindex.flash.*``: it registers a bare stand-in for the
top-level ``pageindex`` package, so ``pageindex/__init__.py`` and with it
``pageindex.utils`` (which calls ``load_dotenv`` at import) never run. Workers
also run in a working directory outside this project, with no ``.env`` above
it, and with a scrubbed environment.

Usage::

    <ref python> -I -B scripts/make_golden.py --cwd <dir outside the project>
    uv run python scripts/make_golden.py --ref-python <ref python> --cwd <dir>
    ... --check                   # regenerate into a temp dir, byte-compare, exit 1 on drift
    ... --workers-check gpt4.pdf  # stock: workers=1 vs the default worker count
    ... --diagnostic              # extra configurations, written to the debug dir only
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden"
CORPUS_JSON = GOLDEN_DIR / "corpus.json"
CORPUS_DIR = ROOT / ".cache" / "corpus"
DEBUG_DIR = ROOT / ".cache" / "golden_debug"
REF_PYTHON_ENV = "GLOSA_REF_PYTHON"  # path of the reference interpreter
CORPUS_DIRS_ENV = "GLOSA_CORPUS_DIRS"  # extra folders holding the 'local' corpus PDFs

REFERENCE_CALL = "pageindex.flash.main.extract_toc(path, workers=1, use_embedded_toc=...)"
FLAGS: tuple[tuple[str, bool], ...] = (("toc", True), ("notoc", False))
CONFIGS = ("patched", "stock")
DIAGNOSTICS = {
    "nopypdf2": "PyPDF2 off; the reference's own view-box fallback (non-inheriting PDFium "
    "box getters, US-Letter default)",
    "stockbox": "PyPDF2 off; view box emulating stock, _page_view_rect(page, B, None), so "
    "only the PyPDF2 text repair differs from stock",
    "hyphen": "patched plus U+0002 -> '-' at span emission (the reference's pre-PyPDF2 "
    "_DROP_CHARS entry)",
}
WORKER_TIMEOUT = 1800.0
LETTER = (0.0, 0.0, 612.0, 792.0)
ENV_ALLOW = (
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "HOME",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "LANG",
    "LC_ALL",
)
FORBIDDEN_MODULES = ("dotenv", "pageindex.utils", "pageindex.client", "litellm")


# =========================================================================== #
# Shared helpers
# =========================================================================== #


def f32_shortest(value: float) -> float:
    """Shortest decimal that rounds to the same float32 as ``value``.

    ``value`` is a float32 widened to double (PDFium reports page boxes as
    float32). PDF files write boxes as short decimals that PyPDF2 parses as
    float64 (``841.89``) while PDFium hands back ``841.8900146484375``; the
    shortest round-tripping decimal (at most 9 significant digits) recovers
    the written number. Non-finite values pass through unchanged.
    """
    if not math.isfinite(value):
        return value
    for digits in range(1, 10):
        cand = float(f"{value:.{digits}g}")
        try:
            if struct.unpack("<f", struct.pack("<f", cand))[0] == value:
                return cand
        except OverflowError:  # rounding pushed past FLT_MAX
            continue
    return value


def f32(value: float) -> float:
    """``value`` rounded to float32 (OverflowError past FLT_MAX)."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def text_sha256(text: str) -> str:
    """sha256 of the UTF-8 page text (lone surrogates, if any, via surrogatepass)."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _num(value: float, ndigits: int) -> float | str:
    return round(value, ndigits) if math.isfinite(value) else repr(value)


def _norm_box(box: Any) -> tuple[float, float, float, float] | None:
    """The reference's ``_page_view_rect.norm``: ordered corners, or None if empty."""
    if box is None:
        return None
    x0, y0, x1, y1 = box
    out = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return out if (out[2] - out[0] > 0 and out[3] - out[1] > 0) else None


def pdfjs_view(media: Any, crop: Any) -> tuple[float, float, float, float]:
    """pdf.js ``Page.view`` from inherited boxes: CropBox clamped to MediaBox.

    A missing MediaBox is US Letter, a missing CropBox is the MediaBox, and an
    empty intersection falls back to the MediaBox. This is what the reference
    means to compute; its stock code differs when the CropBox is absent (it
    then takes PDFium's non-inheriting CropBox getter, see README).
    """
    med = _norm_box(media) or LETTER
    crp = _norm_box(crop) or med
    if crp == med:
        return med
    x0, y0 = max(crp[0], med[0]), max(crp[1], med[1])
    x1, y1 = min(crp[2], med[2]), min(crp[3], med[3])
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return med
    return (x0, y0, x1, y1)


# =========================================================================== #
# Worker (runs inside the reference interpreter)
# =========================================================================== #


class _PyPDF2Disabled:
    """Stand-in for the ``PyPDF2`` module alias: every reader open raises.

    ``parse_charlevel_meta`` opens PyPDF2 inside ``try/except Exception`` and
    falls back to ``pdf_doc = None``, which is the reference's own no-PyPDF2 path.
    """

    calls = 0

    @classmethod
    def PdfReader(cls, *_args: Any, **_kwargs: Any) -> Any:  # same name as PyPDF2.PdfReader
        cls.calls += 1
        raise RuntimeError("PyPDF2 channel disabled (glosa golden generation)")


def _assert_outside_project(cwd: Path) -> None:
    cwd = cwd.resolve()
    if cwd == ROOT or ROOT in cwd.parents:
        raise SystemExit(f"refusing to run the reference with a working directory inside {ROOT}")


def _install_reference_stub() -> str:
    """Register a bare ``pageindex`` package so only ``pageindex.flash.*`` executes.

    Returns the installed pageindex version.
    """
    import importlib.machinery
    import importlib.metadata
    import importlib.util

    if "pageindex" in sys.modules:
        raise RuntimeError("pageindex was imported before the stand-in was installed")
    spec = importlib.util.find_spec("pageindex")  # locates the package, does not execute it
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("pageindex is not installed in this interpreter (use --ref-python)")
    stub = types.ModuleType("pageindex", "stand-in: pageindex/__init__.py is never executed")
    stub.__path__ = list(spec.submodule_search_locations)
    stub.__package__ = "pageindex"
    stub_spec = importlib.machinery.ModuleSpec("pageindex", None, is_package=True)
    stub_spec.submodule_search_locations = stub.__path__
    stub.__spec__ = stub_spec
    sys.modules["pageindex"] = stub
    return importlib.metadata.version("pageindex")


def _reference_modules() -> dict[str, Any]:
    import pageindex.flash.main as main_mod
    import pageindex.flash.parser_pdfium_charlevel.char_extract as char_extract
    import pageindex.flash.parser_pdfium_charlevel.pipeline as pipeline
    import pageindex.flash.parser_pdfium_charlevel.text_normalize as text_normalize
    import pageindex.flash.parser_pdfium_parallel as parallel

    loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(f"unexpected modules imported: {loaded}")
    return {
        "main": main_mod,
        "pipeline": pipeline,
        "char_extract": char_extract,
        "parallel": parallel,
        "text_normalize": text_normalize,
    }


def _bbox_snapped(page: Any) -> tuple[float, ...] | None:
    """``f32_shortest`` of each ``page.get_bbox()`` value, or None if PDFium fails."""
    try:
        return tuple(f32_shortest(float(v)) for v in page.get_bbox())
    except Exception:
        return None


def make_view_rect_from_bbox(orig_page_view_rect: Callable[..., Any]) -> Callable[..., Any]:
    """The patched ``_page_view_rect``: PDFium's inherited box replaces PyPDF2's.

    B = ``f32_shortest`` of ``page.get_bbox()`` (FPDF_GetPageBoundingBox: the
    CropBox clamped to the MediaBox, both inherited through /Parent, with
    PDFium's US-Letter default for a missing MediaBox). B is passed to the
    reference ``_page_view_rect`` as BOTH the inherited MediaBox and CropBox,
    so the result is B normalized, and a degenerate B falls through to the
    reference's own non-inheriting fallback chain. The caller's arguments are
    ignored (they are None once PyPDF2 is disabled).
    """

    def view_rect_from_bbox(page: Any, med_raw: Any = None, crop_raw: Any = None) -> Any:
        box = _bbox_snapped(page)
        return orig_page_view_rect(page, box, box)

    return view_rect_from_bbox


def make_view_rect_stock_emulation(orig_page_view_rect: Callable[..., Any]) -> Callable[..., Any]:
    """Diagnostic: B as the inherited MediaBox, no inherited CropBox, like stock.

    The reference then takes PDFium's non-inheriting CropBox getter (which
    falls back to the page's own MediaBox, then US Letter), reproducing the
    stock box including its quirks.
    """

    def view_rect_stock_emulation(page: Any, med_raw: Any = None, crop_raw: Any = None) -> Any:
        return orig_page_view_rect(page, _bbox_snapped(page), None)

    return view_rect_stock_emulation


def apply_config(mods: dict[str, Any], config: str) -> dict[str, Any]:
    """Patch the reference for ``config``; return counters filled while it runs."""
    pipeline, parallel, char_extract = mods["pipeline"], mods["parallel"], mods["char_extract"]
    if config not in CONFIGS and config not in DIAGNOSTICS:
        raise ValueError(f"unknown config {config!r}")
    if config != "stock":
        pipeline._pypdf2 = _PyPDF2Disabled
        parallel._pypdf2 = _PyPDF2Disabled  # worker-process path; unused with workers=1
    if config in ("patched", "hyphen"):
        pipeline._page_view_rect = make_view_rect_from_bbox(char_extract._page_view_rect)
    elif config == "stockbox":
        pipeline._page_view_rect = make_view_rect_stock_emulation(char_extract._page_view_rect)
    if config in ("patched", "hyphen"):
        # glosa maps PDFium's U+0002 line-end hyphen marker to '-' (see
        # glosa.flash.parser_pdfium_charlevel.text_normalize._DROP_CHARS), so
        # PATCHED applies it too; "hyphen" is now identical to PATCHED.
        table = dict(mods["text_normalize"]._DROP_CHARS)
        table[0x02] = "-"
        pipeline._DROP_CHARS = table

    counters = {"pages_with_pypdf2": 0, "pages_without_pypdf2": 0}
    orig_pass1 = pipeline._page_pass1

    def page_pass1_counted(pdf: Any, pdf_doc: Any, *args: Any, **kwargs: Any) -> Any:
        counters["pages_with_pypdf2" if pdf_doc is not None else "pages_without_pypdf2"] += 1
        return orig_pass1(pdf, pdf_doc, *args, **kwargs)

    pipeline._page_pass1 = page_pass1_counted
    return counters


def _span_record(span: Any) -> list[Any]:
    """[text, x0, y0, x1, y1, font_size, font_name]: PDF space, y up, rounded."""
    return [
        span.text,
        _num(span.left_edge(), 3),
        _num(span.bottom_edge(), 3),
        _num(span.right_edge(), 3),
        _num(span.top_edge(), 3),
        _num(span.font_size, 4),
        span.font_name,
    ]


def install_capture(mods: dict[str, Any], want_spans: bool) -> dict[str, Any]:
    """Wrap ``parse_charlevel_meta`` (as the sequential driver sees it) to record its output."""
    parallel = mods["parallel"]
    orig = parallel.parse_charlevel_meta
    captured: dict[str, Any] = {}

    def capture(doc_handle: Any) -> Any:
        parsed, page_meta = orig(doc_handle)
        captured["view_boxes"] = [list(vb) if vb is not None else None for vb, _rot in page_meta]
        captured["rotations"] = [rot for _vb, rot in page_meta]
        if want_spans:
            captured["spans"] = [[_span_record(s) for s in (page or [])] for page in parsed]
        return parsed, page_meta

    parallel.parse_charlevel_meta = capture
    return captured


def _env_info(pageindex_version: str) -> dict[str, str]:
    import pypdfium2

    return {
        "reference": f"pageindex {pageindex_version}",
        "pypdfium2": str(getattr(pypdfium2, "PYPDFIUM_INFO", "?")),
        "pdfium": str(getattr(pypdfium2, "PDFIUM_INFO", "?")),
        "python": ".".join(map(str, sys.version_info[:3])),
    }


def worker_run(
    pdf_path: str, config: str, toc: bool, workers: int | None, want_spans: bool, result_path: Path
) -> None:
    """One reference run; writes the raw result (page texts included) as JSON."""
    version = _install_reference_stub()
    mods = _reference_modules()
    if config != "stock" and workers != 1:
        raise SystemExit(
            "patched configurations need workers=1 (spawned worker processes "
            "would not inherit the patches)"
        )
    counters = apply_config(mods, config)
    captured = install_capture(mods, want_spans)
    t0 = time.perf_counter()
    result = mods["main"].extract_toc(pdf_path, workers=workers, use_embedded_toc=toc)
    seconds = time.perf_counter() - t0
    if config != "stock" and counters["pages_with_pypdf2"]:
        raise RuntimeError("the PyPDF2 channel was not disabled")
    out = {
        "config": config,
        "use_embedded_toc": toc,
        "workers": workers,
        "structure": result["structure"],
        "toc_source": result["toc_source"],
        "doc_title": result["doc_title"],
        "has_abstract_or_references_section": result["has_abstract_or_references_section"],
        "page_texts": result["page_texts"],
        "view_boxes": captured.get("view_boxes"),
        "rotations": captured.get("rotations"),
        "spans": captured.get("spans"),
        "counters": counters,
        "pypdf2_reader_calls": _PyPDF2Disabled.calls,
        "env": _env_info(version),
        "seconds": round(seconds, 3),
    }
    # ASCII transport keeps any lone surrogate intact through json.loads.
    result_path.write_text(json.dumps(out, ensure_ascii=True), encoding="ascii")


def worker_viewbox(pdf_path: str, result_path: Path) -> None:
    """Per page: the stock PyPDF2-derived view box vs the PDFium-only candidates."""
    _install_reference_stub()
    mods = _reference_modules()
    import PyPDF2
    import pypdfium2 as pdfium
    from pageindex.flash.parser_pdfium_charlevel.pdf_objects import _PdfDoc

    char_extract = mods["char_extract"]
    inherited_box, page_view_rect = char_extract._inherited_box, char_extract._page_view_rect
    patched_rect = make_view_rect_from_bbox(page_view_rect)
    stockbox_rect = make_view_rect_stock_emulation(page_view_rect)
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        pdf_doc = _PdfDoc(PyPDF2.PdfReader(pdf_path))
    except Exception:
        pdf_doc = None
    pages = []
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                try:  # exactly as pipeline._page_pass1 computes it with PyPDF2 available
                    med = inherited_box(pdf_doc, i, "MediaBox") if pdf_doc is not None else None
                    crop = inherited_box(pdf_doc, i, "CropBox") if pdf_doc is not None else None
                    stock = page_view_rect(page, med, crop)
                except Exception:
                    med = crop = stock = None
                pages.append(
                    {
                        "inherited_media": med,
                        "inherited_crop": crop,
                        "own_media": page.get_mediabox(fallback_ok=False),
                        "own_crop": page.get_cropbox(fallback_ok=False),
                        "stock": stock,
                        "intended": pdfjs_view(med, crop),
                        "fallback": page_view_rect(page, None, None),
                        "bbox_raw": tuple(page.get_bbox()),
                        "patched": patched_rect(page),
                        "stockbox": stockbox_rect(page),
                    }
                )
            finally:
                page.close()
    finally:
        if pdf_doc is not None:
            pdf_doc.close()
        pdf.close()
    result_path.write_text(
        json.dumps({"pypdf2_opened": pdf_doc is not None, "pages": pages}), encoding="ascii"
    )


def worker_main(args: argparse.Namespace) -> int:
    sys.dont_write_bytecode = True  # never write .pyc files into the reference venv
    _assert_outside_project(Path.cwd())
    result_path = Path(args.result)
    if args.mode == "viewbox":
        worker_viewbox(args.pdf, result_path)
    else:
        workers = None if args.workers == "default" else int(args.workers)
        worker_run(args.pdf, args.mode, args.toc == "toc", workers, args.spans, result_path)
    return 0


# =========================================================================== #
# Orchestrator
# =========================================================================== #


def default_ref_python() -> Path | None:
    """``$GLOSA_REF_PYTHON``, else this interpreter if it has pageindex, else None."""
    import importlib.util

    configured = os.environ.get(REF_PYTHON_ENV, "").strip()
    if configured:
        return Path(configured)
    if importlib.util.find_spec("pageindex") is not None:
        return Path(sys.executable)
    return None


def corpus_path(doc: dict[str, Any]) -> Path:
    """Downloads live in CORPUS_DIR. A 'local' document is the first file of its
    name in CORPUS_DIR or a ``GLOSA_CORPUS_DIRS`` folder (CORPUS_DIR when none)."""
    if doc.get("source") == "local":
        extra = os.environ.get(CORPUS_DIRS_ENV, "").split(os.pathsep)
        for folder in (CORPUS_DIR, *(Path(d) for d in extra if d)):
            if (folder / doc["name"]).is_file():
                return folder / doc["name"]
    return CORPUS_DIR / doc["name"]


def dotenv_ancestor(cwd: Path) -> Path | None:
    """First ``.env`` in ``cwd`` or an ancestor (existence check only, never opened)."""
    for d in (cwd, *cwd.parents):
        if (d / ".env").exists():
            return d / ".env"
    return None


def scrubbed_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in ENV_ALLOW}
    env["PYTHONIOENCODING"] = "utf-8"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"  # only matters for spawned stock workers
    return env


class Runner:
    """Starts worker processes in the reference interpreter."""

    def __init__(
        self, ref_python: Path, cwd: Path, scratch: Path, timeout: float = WORKER_TIMEOUT
    ) -> None:
        self.ref_python = ref_python
        self.cwd = cwd
        self.scratch = scratch
        self.timeout = timeout
        self.env = scrubbed_env()

    def run(
        self, pdf: Path, mode: str, *, toc: str = "toc", workers: str = "1", spans: bool = False
    ) -> dict[str, Any]:
        fd, name = tempfile.mkstemp(dir=self.scratch, prefix="run-", suffix=".json")
        os.close(fd)
        result = Path(name)
        cmd = [
            str(self.ref_python),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--worker",
            "--mode",
            mode,
            "--pdf",
            str(pdf),
            "--toc",
            toc,
            "--workers",
            workers,
            "--result",
            str(result),
        ]
        if spans:
            cmd.append("--spans")
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.cwd,
                env=self.env,
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
            if proc.returncode != 0:
                tail = proc.stderr.decode("utf-8", "replace")[-3000:]
                raise RuntimeError(
                    f"worker failed ({pdf.name}, {mode}, {toc}): exit {proc.returncode}\n{tail}"
                )
            return json.loads(result.read_text(encoding="ascii"))
        finally:
            result.unlink(missing_ok=True)


def load_corpus(
    corpus_json: Path, only: set[str] | None, log: Callable[[str], None]
) -> list[tuple[dict[str, Any], Path]]:
    """Corpus entries whose local file exists and matches the recorded sha256."""
    docs = json.loads(corpus_json.read_text(encoding="utf-8"))["documents"]
    picked = []
    for doc in docs:
        if only and doc["name"] not in only:
            continue
        path = corpus_path(doc)
        if not path.is_file():
            log(f"SKIP {doc['name']}: missing ({path}); run scripts/fetch_corpus.py")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != doc["sha256"]:
            log(f"SKIP {doc['name']}: sha256 {digest} does not match corpus.json")
            continue
        picked.append((doc, path))
    return picked


def stem_of(name: str) -> str:
    return name[:-4] if name.lower().endswith(".pdf") else name


def dump_json(path: Path, obj: Any, *, indent: int | None = 1) -> None:
    """Deterministic UTF-8 JSON with a trailing newline, written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        obj,
        ensure_ascii=False,
        indent=indent,
        separators=(",", ": ") if indent is not None else (",", ":"),
    )
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n", errors="surrogatepass") as fh:
        fh.write(text + "\n")
    os.replace(tmp, path)


def golden_record(doc: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """The committed golden: everything except the page texts themselves."""
    texts = raw["page_texts"]
    return {
        "name": doc["name"],
        "pdf_sha256": doc["sha256"],
        "config": raw["config"],
        "reference": raw["env"]["reference"],
        "call": REFERENCE_CALL,
        "pypdfium2": raw["env"]["pypdfium2"],
        "pdfium": raw["env"]["pdfium"],
        "use_embedded_toc": raw["use_embedded_toc"],
        "page_count": len(texts),
        "toc_source": raw["toc_source"],
        "doc_title": raw["doc_title"],
        "has_abstract_or_references_section": raw["has_abstract_or_references_section"],
        "pages_parsed_with_pypdf2": raw["counters"]["pages_with_pypdf2"],
        "structure": raw["structure"],
        "page_text_sha256": [text_sha256(t) for t in texts],
        "page_text_len": [len(t) for t in texts],
        "page_view_boxes": raw["view_boxes"],
    }


def write_debug(debug_dir: Path, config: str, stem: str, flag: str, raw: dict[str, Any]) -> None:
    """Full page texts, and (toc runs) one JSON line of spans per page."""
    base = debug_dir / config
    dump_json(base / f"{stem}.{flag}.page_texts.json", raw["page_texts"])
    if raw.get("spans") is None:
        return
    lines = []
    for i, spans in enumerate(raw["spans"]):
        lines.append(
            json.dumps(
                {
                    "page": i + 1,
                    "view_box": raw["view_boxes"][i] if raw["view_boxes"] else None,
                    "rotation": raw["rotations"][i] if raw["rotations"] else None,
                    "spans": spans,
                },
                ensure_ascii=False,
            )
        )
    path = base / f"{stem}.spans.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n", errors="surrogatepass") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Structure comparison
# --------------------------------------------------------------------------- #


def flatten(
    structure: Iterable[dict[str, Any]], max_depth: int = 64
) -> list[tuple[int, Any, Any, Any]]:
    """Preorder (depth, title, start_index, end_index) rows, built iteratively."""
    rows: list[tuple[int, Any, Any, Any]] = []
    stack = [(0, node) for node in reversed(list(structure))]
    while stack:
        depth, node = stack.pop()
        rows.append((depth, node.get("title"), node.get("start_index"), node.get("end_index")))
        if depth < max_depth:
            stack.extend((depth + 1, child) for child in reversed(node.get("nodes") or []))
    return rows


def compare_structures(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, int]:
    """Align two trees on (depth, title) rows and classify the differences.

    ``same``: identical rows; ``pages``: same depth and title, other pages;
    ``title``: rows replaced in place; ``only_a`` / ``only_b``: unmatched rows.
    """
    ra, rb = flatten(a), flatten(b)
    sm = difflib.SequenceMatcher(None, [r[:2] for r in ra], [r[:2] for r in rb], autojunk=False)
    out = {"same": 0, "pages": 0, "title": 0, "only_a": 0, "only_b": 0}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for x, y in zip(ra[i1:i2], rb[j1:j2]):
                out["same" if x == y else "pages"] += 1
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            out["title"] += n
            out["only_a"] += (i2 - i1) - n
            out["only_b"] += (j2 - j1) - n
        elif tag == "delete":
            out["only_a"] += i2 - i1
        else:
            out["only_b"] += j2 - j1
    return out


def summarize_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two golden records (a = candidate, b = baseline)."""
    rows_a, rows_b = flatten(a["structure"]), flatten(b["structure"])
    hash_a, hash_b = a["page_text_sha256"], b["page_text_sha256"]
    return {
        "a": {
            "nodes": len(rows_a),
            "depth": 1 + max((r[0] for r in rows_a), default=-1),
            "toc_source": a["toc_source"],
        },
        "b": {
            "nodes": len(rows_b),
            "depth": 1 + max((r[0] for r in rows_b), default=-1),
            "toc_source": b["toc_source"],
        },
        "identical_structure": rows_a == rows_b,
        "same_toc_source": a["toc_source"] == b["toc_source"],
        "same_doc_title": a["doc_title"] == b["doc_title"],
        "same_has_abstract_or_references_section": (
            a["has_abstract_or_references_section"] == b["has_abstract_or_references_section"]
        ),
        "node_diff": compare_structures(a["structure"], b["structure"]),
        "page_texts_differ": sum(1 for x, y in zip(hash_a, hash_b) if x != y)
        + abs(len(hash_a) - len(hash_b)),
        "view_boxes_differ": sum(
            1 for x, y in zip(a["page_view_boxes"] or [], b["page_view_boxes"] or []) if x != y
        ),
    }


def viewbox_summary(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """How each PDFium-only candidate compares with the PyPDF2-derived boxes."""

    def same(x: Any, y: Any) -> bool:
        return x is not None and y is not None and list(x) == list(y)

    def same32(x: Any, y: Any) -> bool:
        try:
            return x is not None and y is not None and [f32(v) for v in x] == [f32(v) for v in y]
        except OverflowError:
            return False

    def count(cand: str, ref: str, cmp: Callable[[Any, Any], bool] = same) -> int:
        return sum(1 for p in pages if cmp(p[cand], p[ref]))

    def distinct(key: str) -> list[Any]:
        return [json.loads(s) for s in sorted({json.dumps(p[key]) for p in pages})]

    return {
        "pages": len(pages),
        "own_mediabox_pages": sum(1 for p in pages if p["own_media"] is not None),
        "own_cropbox_pages": sum(1 for p in pages if p["own_crop"] is not None),
        "inherited_only_mediabox_pages": sum(
            1 for p in pages if p["own_media"] is None and p["inherited_media"] is not None
        ),
        "patched_equals_intended": count("patched", "intended"),
        "patched_equals_stock": count("patched", "stock"),
        "patched_equals_stock_f32": count("patched", "stock", same32),
        "bbox_raw_equals_stock": count("bbox_raw", "stock"),
        "bbox_raw_equals_stock_f32": count("bbox_raw", "stock", same32),
        "fallback_equals_stock": count("fallback", "stock"),
        "fallback_equals_stock_f32": count("fallback", "stock", same32),
        "stockbox_equals_stock": count("stockbox", "stock"),
        "stock_equals_intended": count("stock", "intended"),
        "stock_boxes": distinct("stock"),
        "intended_boxes": distinct("intended"),
        "patched_boxes": distinct("patched"),
        "fallback_boxes": distinct("fallback"),
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def generate(
    runner: Runner,
    corpus: list[tuple[dict[str, Any], Path]],
    out_dir: Path,
    debug_dir: Path,
    *,
    jobs: int,
    viewbox: bool,
    diagnostics: Iterable[str],
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Run every (document, config, flag), write goldens + debug dumps, return summaries."""
    diagnostics = tuple(diagnostics)
    configs = CONFIGS + diagnostics
    tasks: list[tuple[str, str, str]] = []  # (name, mode, flag)
    for doc, _path in corpus:
        tasks.extend((doc["name"], config, flag) for config in configs for flag, _toc in FLAGS)
        if viewbox:
            tasks.append((doc["name"], "viewbox", "toc"))
    paths = {doc["name"]: path for doc, path in corpus}

    def one(task: tuple[str, str, str]) -> tuple[tuple[str, str, str], dict[str, Any]]:
        name, mode, flag = task
        raw = runner.run(
            paths[name], mode, toc=flag, workers="1", spans=(mode != "viewbox" and flag == "toc")
        )
        log(f"done {name} {mode} {flag}" + (f" ({raw['seconds']} s)" if "seconds" in raw else ""))
        return task, raw

    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for task, raw in pool.map(one, tasks):
            results[task] = raw

    summary: dict[str, Any] = {
        "call": REFERENCE_CALL,
        "a": "patched",
        "b": "stock",
        "documents": [],
    }
    diag_summary: dict[str, Any] = {
        "diagnostics": {d: DIAGNOSTICS[d] for d in diagnostics},
        "documents": [],
    }
    viewboxes: dict[str, Any] = {}
    for doc, _path in corpus:
        name, stem = doc["name"], stem_of(doc["name"])
        entry: dict[str, Any] = {"name": name}
        diag_entry: dict[str, Any] = {"name": name}
        for flag, _toc in FLAGS:
            records = {}
            for config in configs:
                raw = results.pop((name, config, flag))
                rec = golden_record(doc, raw)
                records[config] = rec
                if config == "patched":
                    dump_json(out_dir / f"{stem}.{flag}.json", rec)
                elif config == "stock":
                    dump_json(out_dir / "stock" / f"{stem}.{flag}.json", rec)
                else:
                    dump_json(debug_dir / config / f"{stem}.{flag}.json", rec)
                write_debug(debug_dir, config, stem, flag, raw)
            entry[flag] = summarize_pair(records["patched"], records["stock"])
            diag_entry[flag] = {
                d: {
                    "vs_stock": summarize_pair(records[d], records["stock"]),
                    "vs_patched": summarize_pair(records[d], records["patched"]),
                }
                for d in diagnostics
            }
        if viewbox:
            vb = results.pop((name, "viewbox", "toc"))
            viewboxes[name] = {"pypdf2_opened": vb["pypdf2_opened"], **viewbox_summary(vb["pages"])}
            dump_json(debug_dir / "viewbox" / f"{stem}.json", vb)
        summary["documents"].append(entry)
        diag_summary["documents"].append(diag_entry)
    dump_json(out_dir / "stock" / "summary.json", summary)
    if viewbox:
        dump_json(debug_dir / "viewbox_summary.json", viewboxes)
    if diagnostics:
        dump_json(debug_dir / "diagnostic_summary.json", diag_summary)
    return {
        "summary": summary,
        "viewbox": viewboxes if viewbox else None,
        "diagnostic": diag_summary if diagnostics else None,
    }


def print_report(report: dict[str, Any], log: Callable[[str], None]) -> None:
    log("")
    log("PATCHED (a) vs STOCK (b). node diffs: pages-only / title / only-a / only-b")
    log(
        f"{'document':<16} {'flag':<5} | {'patched':<21} | {'stock':<21} | same | "
        f"{'node diffs':<15} | text-diff pages | view-box-diff pages"
    )
    for entry in report["summary"]["documents"]:
        for flag, _toc in FLAGS:
            e = entry[flag]
            a, b, d = e["a"], e["b"], e["node_diff"]
            log(
                f"{entry['name']:<16} {flag:<5} | {a['nodes']:>4} {a['toc_source']:<16} | "
                f"{b['nodes']:>4} {b['toc_source']:<16} | {'yes' if e['identical_structure'] else 'NO':<4} | "
                f"{d['pages']:>3}/{d['title']:>3}/{d['only_a']:>3}/{d['only_b']:>3} | "
                f"{e['page_texts_differ']:>15} | {e['view_boxes_differ']:>4}"
            )
    if report.get("viewbox"):
        log("")
        log("View box per page: equal counts (exact; f32 = equal after float32 rounding)")
        log(
            f"{'document':<16} pages inh-only | patched==intended patched==stock(f32) "
            f"bbox_raw==stock(f32) fallback==stock(f32) stockbox==stock"
        )
        for name, v in report["viewbox"].items():
            log(
                f"{name:<16} {v['pages']:>5} {v['inherited_only_mediabox_pages']:>8} | "
                f"{v['patched_equals_intended']:>16} {v['patched_equals_stock']:>14}({v['patched_equals_stock_f32']:>3}) "
                f"{v['bbox_raw_equals_stock']:>15}({v['bbox_raw_equals_stock_f32']:>3}) "
                f"{v['fallback_equals_stock']:>15}({v['fallback_equals_stock_f32']:>3}) "
                f"{v['stockbox_equals_stock']:>15}"
            )
    if report.get("diagnostic"):
        log("")
        log("Diagnostics vs STOCK: identical structures / text-diff pages per flag (toc, notoc)")
        for entry in report["diagnostic"]["documents"]:
            parts = []
            for d in report["diagnostic"]["diagnostics"]:
                cells = []
                for flag, _toc in FLAGS:
                    e = entry[flag][d]["vs_stock"]
                    cells.append(
                        f"{'=' if e['identical_structure'] else 'x'}{e['page_texts_differ']}"
                    )
                parts.append(f"{d}: {' '.join(cells)}")
            log(f"{entry['name']:<16} " + " | ".join(parts))


def workers_check(
    runner: Runner, doc: dict[str, Any], path: Path, debug_dir: Path, log: Callable[[str], None]
) -> bool:
    """Stock config: workers=1 vs the default worker count must give identical output."""
    one = runner.run(path, "stock", toc="toc", workers="1")
    many = runner.run(path, "stock", toc="toc", workers="default")
    keys = (
        "structure",
        "toc_source",
        "doc_title",
        "has_abstract_or_references_section",
        "page_texts",
    )
    diffs = [k for k in keys if one[k] != many[k]]
    report = {
        "name": doc["name"],
        "pages": len(one["page_texts"]),
        "seconds_workers_1": one["seconds"],
        "seconds_default": many["seconds"],
        "identical": not diffs,
        "differing_fields": diffs,
        "pages_parsed_in_parent_default": many["counters"]["pages_with_pypdf2"],
    }
    dump_json(debug_dir / f"workers_check.{stem_of(doc['name'])}.json", report)
    log(
        f"workers check {doc['name']}: {'IDENTICAL' if not diffs else 'DIFFERENT: ' + ', '.join(diffs)}"
        f" (workers=1 {one['seconds']} s, default {many['seconds']} s; pages parsed in the "
        f"parent process with the default: {report['pages_parsed_in_parent_default']})"
    )
    return not diffs


def golden_files(base: Path) -> set[str]:
    """Relative paths of generated golden JSON files under ``base``."""
    return {p.relative_to(base).as_posix() for p in base.rglob("*.json") if p.name != "corpus.json"}


def compare_trees(expected: Path, actual: Path, names: Iterable[str] | None = None) -> list[str]:
    """Generated golden files that differ, or exist on one side only."""
    exp, act = golden_files(expected), golden_files(actual)
    if names is not None:
        stems = {stem_of(n) for n in names}

        def keep(rel: str) -> bool:
            leaf = rel.rsplit("/", 1)[-1]
            return leaf.split(".", 1)[0] in stems or leaf == "summary.json"

        exp, act = {r for r in exp if keep(r)}, {r for r in act if keep(r)}
    bad = sorted(exp ^ act)
    for rel in sorted(exp & act):
        if (expected / rel).read_bytes() != (actual / rel).read_bytes():
            bad.append(rel)
    return bad


def orchestrate(args: argparse.Namespace) -> int:
    log = print
    ref_python = Path(args.ref_python) if args.ref_python else default_ref_python()
    if ref_python is None:
        raise SystemExit(
            f"no reference interpreter: pass --ref-python or set {REF_PYTHON_ENV} "
            "to a Python that has pageindex 0.8.13 installed"
        )
    if not ref_python.is_file():
        raise SystemExit(f"reference interpreter not found: {ref_python}")
    cwd = (
        Path(args.cwd).resolve() if args.cwd else Path(tempfile.mkdtemp(prefix="glosa-golden-cwd-"))
    )
    _assert_outside_project(cwd)
    env_file = dotenv_ancestor(cwd)
    if env_file is not None:
        raise SystemExit(f"refusing: a .env exists at {env_file}; pick a --cwd without one")
    debug_dir = Path(args.debug_dir).resolve()
    debug_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="transport-", dir=debug_dir))
    try:
        runner = Runner(ref_python, cwd, scratch)
        corpus = load_corpus(Path(args.corpus), set(args.only) if args.only else None, log)
        if not corpus:
            raise SystemExit("no usable corpus documents")
        if args.workers_check:
            match = [(d, p) for d, p in corpus if d["name"] == args.workers_check]
            if not match:
                raise SystemExit(f"{args.workers_check} is not in the usable corpus")
            return 0 if workers_check(runner, *match[0], debug_dir, log) else 1
        if args.check:
            tmp_out = Path(tempfile.mkdtemp(prefix="check-out-", dir=debug_dir))
            tmp_dbg = Path(tempfile.mkdtemp(prefix="check-dbg-", dir=debug_dir))
            try:
                generate(
                    runner,
                    corpus,
                    tmp_out,
                    tmp_dbg,
                    jobs=args.jobs,
                    viewbox=False,
                    diagnostics=(),
                    log=log,
                )
                if args.only:  # summary.json then only covers the selected documents
                    bad = [
                        r
                        for r in compare_trees(Path(args.out), tmp_out, args.only)
                        if not r.endswith("summary.json")
                    ]
                else:
                    bad = compare_trees(Path(args.out), tmp_out)
                for rel in bad:
                    log(f"DRIFT {rel}")
                log(
                    "check: "
                    + ("goldens reproduce byte for byte" if not bad else f"{len(bad)} files differ")
                )
                return 1 if bad else 0
            finally:
                shutil.rmtree(tmp_out, ignore_errors=True)
                shutil.rmtree(tmp_dbg, ignore_errors=True)
        report = generate(
            runner,
            corpus,
            Path(args.out),
            debug_dir,
            jobs=args.jobs,
            viewbox=not args.no_viewbox,
            diagnostics=tuple(DIAGNOSTICS) if args.diagnostic else (),
            log=log,
        )
        print_report(report, log)
        return 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate flash parity goldens from the reference.")
    ap.add_argument(
        "--ref-python",
        help="interpreter with pageindex 0.8.13 installed "
        f"(default: ${REF_PYTHON_ENV}, else this one if it has pageindex)",
    )
    ap.add_argument(
        "--cwd",
        help="working directory for the reference (outside the project, "
        "no .env above it; default: a fresh temp dir)",
    )
    ap.add_argument("--corpus", default=str(CORPUS_JSON))
    ap.add_argument("--out", default=str(GOLDEN_DIR), help="golden output directory")
    ap.add_argument("--debug-dir", default=str(DEBUG_DIR))
    ap.add_argument(
        "--only", action="append", metavar="NAME", help="limit to this PDF (repeatable)"
    )
    ap.add_argument("--jobs", type=int, default=4, help="reference processes run at once")
    ap.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temp dir and byte-compare with --out",
    )
    ap.add_argument(
        "--workers-check",
        metavar="NAME",
        help="stock config: compare workers=1 with the default worker count",
    )
    ap.add_argument("--no-viewbox", action="store_true", help="skip the per-page view-box check")
    ap.add_argument(
        "--diagnostic",
        action="store_true",
        help="also run the diagnostic configurations "
        + ", ".join(DIAGNOSTICS)
        + " (debug dir only)",
    )
    # worker side (internal)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=(*CONFIGS, *DIAGNOSTICS, "viewbox"), help=argparse.SUPPRESS)
    ap.add_argument("--pdf", help=argparse.SUPPRESS)
    ap.add_argument("--toc", choices=("toc", "notoc"), default="toc", help=argparse.SUPPRESS)
    ap.add_argument("--workers", default="1", help=argparse.SUPPRESS)
    ap.add_argument("--spans", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--result", help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return worker_main(args)
    return orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
