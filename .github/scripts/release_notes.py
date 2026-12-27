"""Print the CHANGELOG.md section of a version, as the notes of its GitHub release.

Usage (from the project root)::

    python .github/scripts/release_notes.py 0.2.1

The section starts at the heading ``## <version>`` (``## 0.2.1 - 2026-12-20``
or ``## [0.2.1]``) and runs to the next ``## `` heading. The script exits 1
when there is no such section or it is empty. The release workflow runs it
before publishing a final release, so a version cannot reach PyPI without
its changelog entry. Standard library only.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"

# The link definitions Keep a Changelog puts at the end ("[0.2.1]: https://...")
_LINK_DEFINITION = re.compile(r"^\[[^\]]+\]:\s")


def section(text: str, version: str) -> str:
    """Return the body of ``version``'s section in ``text``; raise ValueError without one."""
    heading = re.compile(rf"^## \[?{re.escape(version)}\]?(?:\s|$)")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not heading.match(line):
            continue
        body = []
        for line in lines[i + 1:]:
            if line.startswith("## ") or _LINK_DEFINITION.match(line):
                break
            body.append(line)
        notes = "\n".join(body).strip()
        if not notes:
            raise ValueError(f"the CHANGELOG.md section of {version} is empty")
        return notes + "\n"
    raise ValueError(f"CHANGELOG.md has no '## {version}' section: add one before tagging v{version}")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    try:
        notes = section(CHANGELOG.read_text(encoding="utf-8"), argv[0])
    except ValueError as exc:
        print(f"::error::{exc}" if os.environ.get("GITHUB_ACTIONS") else f"error: {exc}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(notes.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
