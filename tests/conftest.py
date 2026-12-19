from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from mock_llm import MockLLM

# Never let a developer's real OPENAI_* settings leak into unit tests.
for _k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_INDEX_MODEL", "OPENAI_CHAT_MODEL"):
    if not os.environ.get("GLOSA_LIVE_TESTS"):
        os.environ.pop(_k, None)

def _corpus_dirs(root: Path) -> list[Path]:
    """Folders searched for corpus PDFs: ``.cache/corpus``, then any folders listed
    in ``GLOSA_CORPUS_DIRS`` (os.pathsep-separated). The ``local`` corpus PDFs are
    not downloaded, so they are found only in one of these."""
    dirs = [root / ".cache" / "corpus"]
    dirs += [Path(d) for d in os.environ.get("GLOSA_CORPUS_DIRS", "").split(os.pathsep) if d]
    return dirs


CORPUS_DIRS = _corpus_dirs(Path(__file__).resolve().parents[1])


@pytest.fixture
def mock_llm() -> Iterator[MockLLM]:
    srv = MockLLM().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return tmp_path / "store"


def find_corpus_pdf(name: str) -> Path | None:
    for d in CORPUS_DIRS:
        p = d / name
        if p.is_file():
            return p
    return None
