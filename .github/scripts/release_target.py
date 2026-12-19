"""Say where a release tag publishes, and refuse a tag that does not match the package.

Usage (from the project root)::

    uv run python .github/scripts/release_target.py v0.2.1rc1

The tag must be ``v`` followed by the version in ``src/glosa/_version.py``,
written in its canonical PEP 440 form. A pre-release (``a``, ``b``, ``rc`` or
``.dev``, such as ``0.2.1rc1``) goes to TestPyPI; any other version goes to
PyPI. In GitHub Actions the result is also written to ``$GITHUB_OUTPUT`` as
``version`` and ``index`` (``testpypi`` or ``pypi``).
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

VERSION_FILE = Path(__file__).resolve().parents[2] / "src" / "glosa" / "_version.py"


def read_version(path: Path = VERSION_FILE) -> str:
    """Return the string assigned to ``__version__`` in ``path``, without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise ValueError(f"no __version__ string in {path}")


def release_target(tag: str, version: str) -> str:
    """Return ``"testpypi"`` or ``"pypi"`` for ``tag``; raise ValueError if it must not publish."""
    try:
        parsed = Version(version)
    except InvalidVersion:
        raise ValueError(f"{version!r} in _version.py is not a valid version") from None
    if parsed.local is not None:
        raise ValueError(f"{version!r} has a local part (+...), which package indexes refuse")
    if str(parsed) != version:
        raise ValueError(f"write the version in _version.py as {str(parsed)!r}, not {version!r}")
    if tag != f"v{version}":
        raise ValueError(f"the tag {tag!r} does not match the version {version!r}: tag it 'v{version}'")
    return "testpypi" if parsed.is_prerelease else "pypi"


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    try:
        version = read_version()
        index = release_target(argv[0], version)
    except ValueError as exc:
        print(f"::error::{exc}" if os.environ.get("GITHUB_ACTIONS") else f"error: {exc}")
        return 1
    print(f"{argv[0]}: glosa {version} goes to {'TestPyPI' if index == 'testpypi' else 'PyPI'}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as f:
            f.write(f"version={version}\nindex={index}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
