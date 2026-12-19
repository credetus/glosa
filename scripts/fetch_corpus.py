#!/usr/bin/env python3
"""Fetch the public PDF corpus used by the flash parity goldens.

Downloads a handful of public PDFs into ``.cache/corpus/`` (gitignored) and
writes ``tests/golden/corpus.json``. Two ``local`` PDFs are not downloaded:
put copies in ``.cache/corpus/`` or in a folder listed in ``GLOSA_CORPUS_DIRS``
(os.pathsep-separated), where they are used in place and never copied. No
local path is ever written to ``corpus.json``. Every file must start with ``%PDF-``, stay under the size cap and,
when a digest is pinned below, match its sha256. Anything else is skipped and
reported, and an existing good file is never replaced by a bad download.

Usage (from the project root)::

    uv run python scripts/fetch_corpus.py            # fetch what is missing
    uv run python scripts/fetch_corpus.py --offline  # verify local files, rewrite corpus.json
    uv run python scripts/fetch_corpus.py --only attention.pdf --force

Downloading needs only the standard library. The descriptive fields of
``corpus.json`` (pages, bookmarks, page size, box inheritance) come from
pypdfium2 when it is importable; otherwise they are kept from the previous
``corpus.json`` or left null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, BinaryIO

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / ".cache" / "corpus"
CORPUS_JSON = ROOT / "tests" / "golden" / "corpus.json"

MAX_BYTES = 60 * 1024 * 1024  # per downloaded file, archive member included
TIMEOUT = 60.0  # seconds, per blocking socket operation
MAX_REDIRECTS = 5
CHUNK = 64 * 1024
PDF_MAGIC = b"%PDF-"
USER_AGENT = "glosa-corpus-fetch/0.2 (python-urllib)"
ALLOWED_SCHEMES = ("https", "http")
CORPUS_COMMENT = (
    "Flash parity corpus, written by scripts/fetch_corpus.py. Downloaded files live in "
    ".cache/corpus/ (gitignored); 'local' entries are not downloaded and are looked up by "
    "name in .cache/corpus/ and the folders listed in GLOSA_CORPUS_DIRS."
)
CORPUS_DIRS_ENV = "GLOSA_CORPUS_DIRS"


@dataclass(frozen=True)
class Source:
    """One corpus document: a URL to download, an archive member, or a local file."""

    name: str
    description: str
    url: str | None = None
    member: str | None = None  # path of the PDF inside the .tar.xz archive at ``url``
    local: bool = False  # not downloadable: found by name, used in place, never copied
    sha256: str | None = None  # pinned sha256 of the PDF bytes
    archive_sha256: str | None = None  # pinned sha256 of the archive (member sources)

    @property
    def kind(self) -> str:
        if self.local:
            return "local"
        return "archive" if self.member else "download"


SOURCES: tuple[Source, ...] = (
    Source(
        "attention.pdf",
        "Attention Is All You Need (arXiv 1706.03762v7). US Letter, bookmarks.",
        url="https://arxiv.org/pdf/1706.03762v7",
        sha256="bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697",
    ),
    Source(
        "bitcoin.pdf",
        "Bitcoin whitepaper. Short, US Letter, no bookmarks, no printed TOC.",
        url="https://bitcoin.org/bitcoin.pdf",
        sha256="b1674191a88ec5cdd733e4240a81803105dc412d6c6708d53ab94fc248f4f553",
    ),
    Source(
        "bert.pdf",
        "BERT (arXiv 1810.04805v2). Two-column, A4 with a per-page MediaBox, no bookmarks.",
        url="https://arxiv.org/pdf/1810.04805v2",
        sha256="5692a5514787a8c6727b4ff3b726a3385798bc68e12138d1d4af83947e2acf6e",
    ),
    Source(
        "gpt4.pdf",
        "GPT-4 Technical Report (arXiv 2303.08774v6). Long report, US Letter, bookmarks.",
        url="https://arxiv.org/pdf/2303.08774v6",
        sha256="c33a66dadca2388d7b172d6293b00dc32b71110c6f38fafe0d41112e61be7774",
    ),
    Source(
        "darkmatter.pdf",
        "Particle dark matter review (arXiv hep-ph/0404175v2). Long, printed TOC, NO bookmarks.",
        url="https://arxiv.org/pdf/hep-ph/0404175v2",
        sha256="e557c12ee8a9402d158fe184b4d9fb8b899449d3f12156d6cf41f21d466db196",
    ),
    Source(
        "uscons.pdf",
        "US Constitution pocket edition (GPO, House Document 110-50). Printed TOC, NO "
        "bookmarks, MediaBox inherited from the page tree.",
        url="https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/pdf/CDOC-110hdoc50.pdf",
        sha256="7f29c4a79e310cc7bcee5f3fd07fb1367e463bd4530fa5d854ebdd4fd4402e57",
    ),
    Source(
        "ecma404.pdf",
        "ECMA-404 The JSON Data Interchange Syntax, 2nd edition (2017). A4, printed TOC, "
        "NO bookmarks.",
        url="https://ecma-international.org/wp-content/uploads/ECMA-404_2nd_edition_december_2017.pdf",
        sha256="760a6f77c38172f4de333412292eaed092f33852592ca0cce9b7535a6e415fcf",
    ),
    Source(
        "etsi303645.pdf",
        "ETSI EN 303 645 V2.1.1 (consumer IoT security). A4, printed TOC and bookmarks, "
        "per-page CropBox.",
        url="https://www.etsi.org/deliver/etsi_en/303600_303699/303645/02.01.01_60/en_303645v020101p.pdf",
        sha256="4a484c2e3a7c746cd1d655ae39b617f970696f34860266598b2b1b775d7a7bd3",
    ),
    Source(
        "fontspec.pdf",
        "fontspec manual from the frozen TeX Live 2024 archive. XeLaTeX output: A4 with the "
        "MediaBox inherited from the page tree, printed TOC and bookmarks.",
        url="https://ftp.math.utah.edu/pub/tex/historic/systems/texlive/2024/tlnet-final/archive/fontspec.doc.tar.xz",
        member="doc/latex/fontspec/fontspec.pdf",
        sha256="bee494a5a8a27a6fd96bb35aea887003bf81cf3dcae8142ade6e8efd1b5b5782",
        archive_sha256="53a0cb66656d5fd680cf16be9a7acd47f8c1e5bfa56b9454262cd0360e951cac",
    ),
    Source(
        "deepseek-r1.pdf",
        "DeepSeek-R1 report (local copy, not downloaded). A4, bookmarks.",
        local=True,
        sha256="b191b0a365a64b4ab2791d117069ed17a2933d03554a662ced58b37df52018f4",
    ),
    Source(
        "deepseek-v3.pdf",
        "DeepSeek-V3 report (local copy, not downloaded). A4, printed TOC and bookmarks.",
        local=True,
        sha256="812a3fd645c80725354de9d831a6785503007a60681461407f64e97305fa9330",
    ),
)


class FetchError(Exception):
    """A source could not be fetched or failed validation."""


# --------------------------------------------------------------------------- #
# Download primitives
# --------------------------------------------------------------------------- #


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow at most MAX_REDIRECTS redirects, and only to http(s) URLs."""

    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if scheme not in ALLOWED_SCHEMES:
            raise FetchError(f"refusing a redirect to a {scheme or 'schemeless'} URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def make_opener() -> urllib.request.OpenerDirector:
    """Default urllib handlers (environment proxies, https) with bounded redirects."""
    return urllib.request.build_opener(_SafeRedirects())


def check_url(url: str) -> None:
    """Reject anything but an absolute http(s) URL with a host."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() not in ALLOWED_SCHEMES or not parts.netloc:
        raise FetchError(f"not an http(s) URL: {url!r}")


def copy_capped(src: IO[bytes], dst: IO[bytes], *, max_bytes: int) -> tuple[int, str, bytes]:
    """Copy ``src`` to ``dst`` in chunks; return (size, sha256 hex, first 5 bytes).

    Raises FetchError as soon as more than ``max_bytes`` have been read.
    """
    digest = hashlib.sha256()
    size = 0
    head = b""
    while True:
        chunk = src.read(CHUNK)
        if not chunk:
            break
        size += len(chunk)
        if size > max_bytes:
            raise FetchError(f"larger than the {max_bytes} byte cap")
        if len(head) < len(PDF_MAGIC):
            head = (head + chunk)[: len(PDF_MAGIC)]
        digest.update(chunk)
        dst.write(chunk)
    return size, digest.hexdigest(), head


def download_to(
    url: str,
    dst: BinaryIO,
    *,
    max_bytes: int = MAX_BYTES,
    timeout: float = TIMEOUT,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[int, str, bytes]:
    """Stream ``url`` into ``dst`` with a timeout and a size cap; see copy_capped."""
    check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with (opener or make_opener()).open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise FetchError(f"HTTP {status}")
            length = (resp.headers.get("Content-Length") or "").strip()
            if length.isdigit() and int(length) > max_bytes:
                raise FetchError(f"Content-Length {int(length)} exceeds the {max_bytes} byte cap")
            return copy_capped(resp, dst, max_bytes=max_bytes)
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:  # urllib refuses non-http(s)/ftp targets and loops itself
            raise FetchError(f"redirect refused or unresolved (HTTP {exc.code})") from None
        raise FetchError(f"HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise FetchError(f"network error: {exc.reason}") from None
    except (TimeoutError, OSError) as exc:
        raise FetchError(f"network error: {exc.__class__.__name__}: {exc}") from None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def has_pdf_magic(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(PDF_MAGIC)) == PDF_MAGIC


def check_pdf_bytes(size: int, sha: str, head: bytes, pinned: str | None) -> None:
    """Validate what copy_capped reported against the PDF magic and the pin."""
    if size == 0 or head != PDF_MAGIC:
        raise FetchError("does not start with %PDF-")
    if pinned and sha != pinned:
        raise FetchError(f"sha256 mismatch: got {sha}, pinned {pinned}")


def _temp_in(directory: Path, suffix: str) -> tuple[BinaryIO, Path]:
    fd, name = tempfile.mkstemp(dir=directory, prefix=".fetch-", suffix=suffix)
    return os.fdopen(fd, "wb"), Path(name)


def fetch_download(
    src: Source,
    dest: Path,
    *,
    max_bytes: int = MAX_BYTES,
    timeout: float = TIMEOUT,
    opener: urllib.request.OpenerDirector | None = None,
) -> str:
    """Download a plain PDF URL and install it as ``dest`` atomically; return its sha256."""
    if not src.url:
        raise FetchError("no URL")
    fh, tmp = _temp_in(dest.parent, ".part")
    try:
        with fh:
            size, sha, head = download_to(
                src.url, fh, max_bytes=max_bytes, timeout=timeout, opener=opener
            )
        check_pdf_bytes(size, sha, head, src.sha256)
        os.replace(tmp, dest)
        return sha
    finally:
        tmp.unlink(missing_ok=True)


def extract_member(
    archive: Path, member: str, dst: BinaryIO, *, max_bytes: int = MAX_BYTES
) -> tuple[int, str, bytes]:
    """Copy one regular-file member of a .tar.xz into ``dst``.

    Nothing is extracted to disk by member name, so hostile member paths or
    links cannot escape; the member size is capped before and while reading.
    """
    import lzma  # stdlib, but optional in some Python builds

    try:
        with tarfile.open(archive, mode="r:xz") as tf:
            try:
                info = tf.getmember(member)
            except KeyError:
                raise FetchError(f"archive has no member {member!r}") from None
            if not info.isfile():
                raise FetchError(f"archive member {member!r} is not a regular file")
            if info.size > max_bytes:
                raise FetchError(f"archive member is {info.size} bytes, over the cap")
            stream = tf.extractfile(info)
            if stream is None:
                raise FetchError(f"cannot read archive member {member!r}")
            with stream:
                return copy_capped(stream, dst, max_bytes=max_bytes)
    except (tarfile.TarError, lzma.LZMAError, EOFError) as exc:
        raise FetchError(f"bad archive: {exc.__class__.__name__}: {exc}") from None


def fetch_archive_member(
    src: Source,
    dest: Path,
    *,
    max_bytes: int = MAX_BYTES,
    timeout: float = TIMEOUT,
    opener: urllib.request.OpenerDirector | None = None,
) -> str:
    """Download a .tar.xz, check its pin, and install one member as ``dest``."""
    if not (src.url and src.member):
        raise FetchError("no URL or archive member")
    afh, atmp = _temp_in(dest.parent, ".tar.xz.part")
    ptmp: Path | None = None
    try:
        with afh:
            download_to(src.url, afh, max_bytes=max_bytes, timeout=timeout, opener=opener)
        if src.archive_sha256:
            asha = sha256_file(atmp)
            if asha != src.archive_sha256:
                raise FetchError(
                    f"archive sha256 mismatch: got {asha}, pinned {src.archive_sha256}"
                )
        pfh, ptmp = _temp_in(dest.parent, ".part")
        with pfh:  # closed before the unlink/replace below (required on Windows)
            size, sha, head = extract_member(atmp, src.member, pfh, max_bytes=max_bytes)
        check_pdf_bytes(size, sha, head, src.sha256)
        os.replace(ptmp, dest)
        return sha
    finally:
        atmp.unlink(missing_ok=True)
        if ptmp is not None:
            ptmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Corpus bookkeeping
# --------------------------------------------------------------------------- #


def search_dirs(corpus_dir: Path = CORPUS_DIR) -> list[Path]:
    """``corpus_dir``, then the folders listed in ``GLOSA_CORPUS_DIRS`` (os.pathsep-separated)."""
    extra = os.environ.get(CORPUS_DIRS_ENV, "").split(os.pathsep)
    return [corpus_dir, *(Path(d) for d in extra if d)]


def local_path(src: Source, corpus_dir: Path = CORPUS_DIR) -> Path:
    """Downloads live in ``corpus_dir``. A local source is the first search folder
    that holds a file of its name (``corpus_dir`` when none does)."""
    if src.local:
        for folder in search_dirs(corpus_dir):
            if (folder / src.name).is_file():
                return folder / src.name
    return corpus_dir / src.name


def verify_local(src: Source, path: Path) -> str:
    """Check an existing file (magic and pinned digest); return its sha256."""
    if not path.is_file():
        raise FetchError(f"missing: {path}")
    if not has_pdf_magic(path):
        raise FetchError(f"{path.name} does not start with %PDF-")
    sha = sha256_file(path)
    if src.sha256 and sha != src.sha256:
        raise FetchError(f"sha256 mismatch for {path.name}: got {sha}, pinned {src.sha256}")
    return sha


def describe_pdf(path: Path) -> dict[str, Any]:
    """Page count, bookmark count, first-page size and MediaBox inheritance (pypdfium2)."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return {}
    pdf = pdfium.PdfDocument(str(path))
    try:
        n_pages = len(pdf)
        bookmarks = sum(1 for _ in pdf.get_toc(max_depth=64))
        inherited = False
        size = None
        for i in range(n_pages):
            page = pdf[i]
            try:
                if i == 0:
                    left, bottom, right, top = page.get_bbox()
                    size = [round(right - left, 3), round(top - bottom, 3)]
                # FPDFPage_GetMediaBox does not inherit: None means the box
                # only exists on a /Pages ancestor.
                if page.get_mediabox(fallback_ok=False) is None:
                    inherited = True
            finally:
                page.close()
        return {
            "pages": n_pages,
            "bookmarks": bookmarks,
            "page_size": size,
            "mediabox_inherited": inherited,
        }
    finally:
        pdf.close()


def corpus_entry(
    src: Source, path: Path, sha: str, previous: dict[str, Any] | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": src.name, "source": src.kind}
    if src.kind != "local":  # a local entry records no path: it is found by name
        entry["url"] = src.url
        if src.member:
            entry["archive_member"] = src.member
    entry["sha256"] = sha
    entry["bytes"] = path.stat().st_size
    info = describe_pdf(path)
    for key in ("pages", "bookmarks", "page_size", "mediabox_inherited"):
        entry[key] = info[key] if key in info else (previous or {}).get(key)
    entry["description"] = src.description
    return entry


def load_previous(path: Path) -> dict[str, dict[str, Any]]:
    """Entries of an existing corpus.json by name ({} when absent or unreadable)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    docs = data.get("documents") if isinstance(data, dict) else None
    return {d["name"]: d for d in docs or [] if isinstance(d, dict) and "name" in d}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    os.replace(tmp, path)


def fetch_one(
    src: Source,
    *,
    corpus_dir: Path = CORPUS_DIR,
    force: bool = False,
    offline: bool = False,
    max_bytes: int = MAX_BYTES,
    timeout: float = TIMEOUT,
    log: Callable[[str], None] = print,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[Path, str]:
    """Make ``src`` available locally and verified; return (path, sha256)."""
    path = local_path(src, corpus_dir)
    if src.kind == "local" and not path.is_file():
        raise FetchError(
            f"not downloadable: put a copy in {corpus_dir} or a folder listed in {CORPUS_DIRS_ENV}"
        )
    if src.kind == "local" or offline:
        sha = verify_local(src, path)
        log(f"ok    {src.name}: verified in place")
        return path, sha
    if path.is_file() and not force:
        try:
            sha = verify_local(src, path)
            log(f"ok    {src.name}: present, verified")
            return path, sha
        except FetchError as exc:
            log(f"stale {src.name}: {exc}; downloading again")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    fetch = fetch_archive_member if src.member else fetch_download
    sha = fetch(src, path, max_bytes=max_bytes, timeout=timeout, opener=opener)
    log(f"got   {src.name}: {path.stat().st_size} bytes, sha256 {sha}")
    return path, sha


def run(
    sources: Iterable[Source] = SOURCES,
    *,
    selected: set[str] | None = None,
    corpus_dir: Path = CORPUS_DIR,
    corpus_json: Path = CORPUS_JSON,
    force: bool = False,
    offline: bool = False,
    max_bytes: int = MAX_BYTES,
    timeout: float = TIMEOUT,
    log: Callable[[str], None] = print,
    opener: urllib.request.OpenerDirector | None = None,
) -> list[tuple[str, str]]:
    """Fetch/verify sources and rewrite corpus.json; return [(name, error)] failures.

    Sources outside ``selected`` (when given) are only re-verified offline.
    A source that fails keeps its previous corpus.json entry, so a flaky
    network never silently drops a document the goldens depend on.
    """
    previous = load_previous(corpus_json)
    entries: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for src in sources:
        chosen = selected is None or src.name in selected
        try:
            path, sha = fetch_one(
                src,
                corpus_dir=corpus_dir,
                force=force and chosen,
                offline=offline or not chosen,
                max_bytes=max_bytes,
                timeout=timeout,
                log=log,
                opener=opener,
            )
            entries.append(corpus_entry(src, path, sha, previous.get(src.name)))
        except FetchError as exc:
            if chosen:
                failures.append((src.name, str(exc)))
                log(f"SKIP  {src.name}: {exc}")
            if src.name in previous:
                entries.append(previous[src.name])
    write_json(corpus_json, {"comment": CORPUS_COMMENT, "documents": entries})
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch the flash parity PDF corpus.")
    ap.add_argument(
        "--only",
        action="append",
        metavar="NAME",
        help="fetch only this document (repeatable); the rest are re-verified offline",
    )
    ap.add_argument(
        "--force", action="store_true", help="download again even if a verified copy exists"
    )
    ap.add_argument("--offline", action="store_true", help="no network: verify local files only")
    ap.add_argument("--timeout", type=float, default=TIMEOUT, help="socket timeout in seconds")
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES, help="size cap per file")
    args = ap.parse_args(argv)
    selected = None
    if args.only:
        unknown = set(args.only) - {s.name for s in SOURCES}
        if unknown:
            ap.error(f"unknown corpus names: {sorted(unknown)}")
        selected = set(args.only)
    failures = run(
        SOURCES,
        selected=selected,
        force=args.force,
        offline=args.offline,
        max_bytes=args.max_bytes,
        timeout=args.timeout,
    )
    for name, err in failures:
        print(f"FAILED {name}: {err}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
