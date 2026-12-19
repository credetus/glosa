#!/usr/bin/env python3
"""Record where glosa's flash outlines deliberately differ from the pageindex goldens.

glosa matches a detected heading against every bookmark that starts on its
page or the page before, where pageindex 0.8.13 compares it with the last one
only (see ``glosa.flash.embedded_toc._matching_anchor``). For a PDF whose
bookmarks share pages, or target the page before their numbered headings,
glosa's ``structure`` therefore differs from the reference golden
``tests/golden/<stem>.toc.json``, which stays exactly what pageindex returns.

This script runs ``glosa.flash.extract_toc`` on every corpus PDF present
locally whose reference outline comes from its bookmarks, and writes
``tests/golden/deviations/<stem>.toc.json`` where the structures differ. A
deviation file whose document now matches the reference is removed. Nothing
is recorded unless everything else (page texts, ``doc_title``,
``toc_source``, the abstract flag) still equals the reference, so a parity
break cannot be filed as a deviation. ``tests/test_flash_golden.py`` checks
the result.

Usage::

    uv run python scripts/record_deviations.py
    uv run python scripts/record_deviations.py --only deepseek-r1.pdf --only deepseek-v3.pdf

Local-only corpus PDFs are looked up in the folders listed in
``GLOSA_CORPUS_DIRS``, as for ``make_golden.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_golden as mg

DEVIATIONS_DIR = mg.GOLDEN_DIR / "deviations"
BOOKMARK_SOURCES = ("bookmarks", "hybrid")
REASON = (
    "glosa matches a detected heading against every bookmark that starts on its page or the "
    "page before, where a section number in front of the title also counts; pageindex 0.8.13 "
    "compares it with the last bookmark only, so it files headings under the wrong bookmark "
    "as duplicates"
)

Extract = Callable[[str], dict[str, Any]]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _extract(path: str) -> dict[str, Any]:
    from glosa.flash import extract_toc

    return extract_toc(path, use_embedded_toc=True)


def record_one(
    doc: dict[str, Any],
    pdf: Path,
    golden_dir: Path = mg.GOLDEN_DIR,
    extract: Extract = _extract,
) -> str:
    """Write or remove the deviation file of one document; returns what happened."""
    golden = json.loads((golden_dir / f"{mg.stem_of(doc['name'])}.toc.json").read_text(encoding="utf-8"))
    target = golden_dir / "deviations" / f"{mg.stem_of(doc['name'])}.toc.json"
    if golden["toc_source"] not in BOOKMARK_SOURCES:
        return "no bookmarks: nothing to record"
    result = extract(str(pdf))
    for key, got, want in (
        ("toc_source", result["toc_source"], golden["toc_source"]),
        ("doc_title", result["doc_title"], golden["doc_title"]),
        (
            "has_abstract_or_references_section",
            result["has_abstract_or_references_section"],
            golden["has_abstract_or_references_section"],
        ),
        ("page texts", [_sha(t) for t in result["page_texts"]], golden["page_text_sha256"]),
    ):
        if got != want:
            raise SystemExit(f"{doc['name']}: {key} differs from the reference; not a deliberate deviation")
    if result["structure"] == golden["structure"]:
        if target.is_file():
            target.unlink()
            return "matches the reference: deviation removed"
        return "matches the reference"
    mg.dump_json(
        target,
        {
            "name": doc["name"],
            "pdf_sha256": doc["sha256"],
            "use_embedded_toc": True,
            "reason": REASON,
            "structure": result["structure"],
        },
    )
    return "deviation recorded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", action="append", metavar="NAME", help="only this corpus file (repeatable)")
    args = parser.parse_args(argv)
    only = set(args.only) if args.only else None
    docs = mg.load_corpus(mg.CORPUS_JSON, only, print)
    if only:
        missing = only - {doc["name"] for doc, _ in docs}
        if missing:
            print(f"not recorded (missing or wrong sha256): {', '.join(sorted(missing))}")
    for doc, pdf in docs:
        print(f"{doc['name']}: {record_one(doc, pdf)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
