"""``import glosa`` and constructing a client stay cheap.

Each check runs in a fresh interpreter so earlier imports in the test process
do not hide a regression.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
HEAVY = ("httpx", "pypdfium2", "sqlite3", "_sqlite3", "glosa.flash", "glosa.llm.http", "glosa.store")


def _run(code: str, cwd: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


_PROBE = """
import json, sys
{body}
heavy = {heavy!r}
print(json.dumps({{"loaded": [m for m in heavy if m in sys.modules],
                   "glosa": sorted(m for m in sys.modules if m.startswith("glosa"))}}))
"""


def test_import_glosa_is_light(tmp_path: Path) -> None:
    out = _run(_PROBE.format(body="import glosa", heavy=HEAVY), tmp_path)
    assert out["loaded"] == []
    assert set(out["glosa"]) <= {"glosa", "glosa._version", "glosa.errors"}


@pytest.mark.parametrize(
    "body",
    [
        "import glosa\nc = glosa.GlosaClient()",
        "import glosa\nc = glosa.GlosaClient(index={'model': 'm', 'storage_path': 'lib', "
        "'backend': {'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'k'}}, chat={'model': 'c'}, "
        "instructions='x', limits={'max_pages': 10})\nrepr(c)\nc.index_model\nc.close()",
        "from glosa import GlosaClient, ChatStream, GlosaError, md_to_tree\nGlosaClient()",
        "import glosa.utils\nimport glosa.tree\nimport glosa.text",
    ],
    ids=["default", "configured", "names", "utils"],
)
def test_client_construction_is_light(tmp_path: Path, body: str) -> None:
    out = _run(_PROBE.format(body=body, heavy=HEAVY), tmp_path)
    assert out["loaded"] == []
    assert not (tmp_path / "lib").exists() and not (tmp_path / ".glosa").exists()


def test_library_reads_skip_http_and_pdf(tmp_path: Path) -> None:
    body = (
        "import glosa\nc = glosa.GlosaClient(index={'storage_path': 'lib'})\n"
        "c.list_documents()\nc.agent_instructions()\nc.citation_prompt()\nc.as_openai_tools()"
    )
    out = _run(_PROBE.format(body=body, heavy=("httpx", "pypdfium2", "glosa.flash", "glosa.llm.http")), tmp_path)
    assert out["loaded"] == []
