"""Build the sdist and wheel, check what they ship, and install the wheel in a fresh venv.

Marked ``slow``: it runs ``uv build`` (and, when available, ``twine check``
and an offline ``uv pip install``). Skips when ``uv`` is not on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UV = shutil.which("uv")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(UV is None, reason="uv is not on PATH"),
]

FORBIDDEN_PARTS = {".env", ".cache", "scripts", "__pycache__", ".venv", ".git", ".pytest_cache"}


def _uv(*args: str, cwd: Path = ROOT, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    assert UV is not None
    return subprocess.run(
        [UV, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
    )


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out = tmp_path_factory.mktemp("dist")
    proc = _uv("build", "--out-dir", str(out))
    assert proc.returncode == 0, proc.stderr[-3000:]
    sdists = list(out.glob("glosa-*.tar.gz"))
    wheels = list(out.glob("glosa-*.whl"))
    assert len(sdists) == 1 and len(wheels) == 1
    return {"sdist": sdists[0], "wheel": wheels[0]}


def _bad(names: list[str]) -> list[str]:
    bad = []
    for name in names:
        parts = name.replace("\\", "/").split("/")
        if FORBIDDEN_PARTS & set(parts) or any(p.startswith(".env") for p in parts):
            bad.append(name)
        elif "/tests/golden" in "/" + name or name.endswith((".pyc", ".pdf", ".db")):
            bad.append(name)
    return bad


def test_sdist_contents(dist: dict[str, Path]) -> None:
    with tarfile.open(dist["sdist"]) as tar:
        names = tar.getnames()
    assert _bad(names) == []
    root = names[0].split("/")[0]
    for required in ("pyproject.toml", "README.md", "LICENSE", "CHANGELOG.md", "PKG-INFO",
                     "src/glosa/__init__.py", "src/glosa/py.typed", "tests/mock_llm.py"):
        assert f"{root}/{required}" in names, required


def test_wheel_contents(dist: dict[str, Path]) -> None:
    from glosa import __version__

    assert dist["wheel"].name == f"glosa-{__version__}-py3-none-any.whl"
    with zipfile.ZipFile(dist["wheel"]) as whl:
        names = whl.namelist()
        metadata = whl.read(f"glosa-{__version__}.dist-info/METADATA").decode("utf-8")
    assert _bad(names) == []
    assert all(n.startswith(("glosa/", f"glosa-{__version__}.dist-info/")) for n in names)
    assert not any(n.startswith("tests/") for n in names)
    for required in (
        "glosa/py.typed",
        "glosa/flash/data/boilerplate_phrases.json",
        "glosa/flash/data/dictionaries.json",
        "glosa/flash/data/normalized_unicodes.json",
        "glosa/flash/data/script_bucket_table.bin",
        "glosa/client.py",
        "glosa/llm/http.py",
    ):
        assert required in names, required
    requires = [line for line in metadata.splitlines() if line.startswith("Requires-Dist:")]
    deps = sorted(line.split(":", 1)[1].split(">")[0].split("<")[0].split(";")[0].strip().lower() for line in requires)
    assert deps == ["httpx", "pypdfium2"]
    assert "Requires-Python: >=3.10" in metadata
    assert "Description-Content-Type: text/markdown" in metadata
    assert "PageIndex" in metadata  # the attribution survives in the long description


def test_twine_check(dist: dict[str, Path]) -> None:
    probe = subprocess.run([sys.executable, "-m", "twine", "--version"], capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        pytest.skip("twine is not installed in this environment")
    proc = subprocess.run(
        [sys.executable, "-m", "twine", "check", "--strict", str(dist["sdist"]), str(dist["wheel"])],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert proc.stdout.count("PASSED") == 2


def test_wheel_installs_and_imports(dist: dict[str, Path], tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    proc = _uv("venv", "--python", sys.executable, str(venv), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    proc = _uv("pip", "install", "--offline", "--python", str(python), str(dist["wheel"]), cwd=tmp_path)
    if proc.returncode != 0:
        pytest.skip("the dependencies are not in the uv cache (offline install failed)")
    smoke = (
        "import sys, glosa\n"
        "assert 'httpx' not in sys.modules and 'pypdfium2' not in sys.modules\n"
        "c = glosa.GlosaClient(index={'storage_path': 'lib'})\n"
        "assert c.list_documents()['total'] == 0\n"
        "import glosa.llm.http, glosa.pdf, glosa.flash\n"
        "from importlib.resources import files\n"
        "assert files('glosa.flash').joinpath('data', 'dictionaries.json').is_file()\n"
        "assert files('glosa').joinpath('py.typed').is_file()\n"
        "print(glosa.__version__, glosa.__file__)\n"
    )
    run = subprocess.run(
        [str(python), "-I", "-c", smoke], cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stderr[-3000:]
    version, location = run.stdout.split()
    from glosa import __version__

    assert version == __version__
    assert str(venv) in location  # the installed copy, not the source tree
