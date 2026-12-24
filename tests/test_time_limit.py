"""A caller's exception (a time limit raised by a signal handler) is never contained as a page or tool failure."""

from __future__ import annotations

import ast
import json
import signal
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pypdfium2
import pytest

import glosa
from glosa import GlosaClient, GlosaError
from glosa.errors import is_foreign
from glosa.pdf import PDFIUM_LOCK
from glosa.store import DocStore
from mock_llm import MockLLM, chat_response
from test_flash_security import bookmark_outline, document, normal_page


class TimeLimit(Exception):
    """The shape of celery's SoftTimeLimitExceeded: a plain Exception."""


class RuntimeLimit(RuntimeError):
    """A limit class that derives from a class a broken page can raise."""


LIMITS = [TimeLimit, RuntimeLimit, TimeoutError, Exception]


@pytest.fixture
def pdf(tmp_path: Path) -> str:
    tiny = b"BT /F1 1 Tf 1 0 0 1 72 60 Tm (tiny) Tj ET\n"  # held open and read twice
    pages = [normal_page("1 Alpha"), tiny + normal_page("2 Beta"), normal_page("3 Gamma")]
    marks = bookmark_outline([b"1 Alpha", b"2 Beta", b"3 Gamma"], [0, 1, 2])
    path = tmp_path / "doc.pdf"
    path.write_bytes(document(pages, outlines=999, extra=marks))
    return str(path)


@pytest.fixture
def client(mock_llm: MockLLM, store_dir: Path) -> GlosaClient:
    mock_llm.default = lambda req: chat_response('{"summary": "A summary."}')
    index = {"model": "m", "storage_path": store_dir, "backend": mock_llm.backend()}
    return GlosaClient(index=index, chat={"model": "m"})


def short_page(title: bytes) -> bytes:
    lines = [b"BT /F1 18 Tf 1 0 0 1 72 720 Tm (%s) Tj ET\n" % title]
    for i in range(4):
        lines.append(b"BT /F1 10 Tf 1 0 0 1 72 %d Tm (Body text of this page.) Tj ET\n" % (690 - 12 * i))
    return b"".join(lines)


def empty(client: GlosaClient) -> None:
    for doc in client.list_documents()["documents"]:
        client.delete_document(doc["id"])


def lock_is_free() -> bool:
    got: list[bool] = []

    def probe() -> None:
        got.append(PDFIUM_LOCK.acquire(blocking=False))
        if got[0]:
            PDFIUM_LOCK.release()

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return got[0]


def chain(exc: BaseException | None) -> list[type[BaseException]]:
    out: list[type[BaseException]] = []
    while exc is not None:
        out.append(type(exc))
        exc = exc.__cause__ or exc.__context__
    return out


@pytest.mark.parametrize(
    ("exc", "foreign"),
    [
        (ValueError(), False), (RecursionError(), False), (MemoryError(), False), (OSError(), False),
        (struct.error(), False), (pypdfium2.PdfiumError("x"), False), (GlosaError("x"), False),
        (TimeLimit(), True), (RuntimeLimit(), True), (TimeoutError(), True),
        (Exception("time is up"), True),
    ],
)
def test_is_foreign(exc: Exception, foreign: bool) -> None:
    assert is_foreign(exc) is foreign


PIPELINE = "parser_pdfium_charlevel.pipeline."


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize(
    "target",
    [
        PIPELINE + "_page_bbox", PIPELINE + "_f32_shortest", PIPELINE + "_page_view_rect",
        PIPELINE + "_page_pass1", PIPELINE + "_extract_raw_chars", PIPELINE + "_page_pass2",
        PIPELINE + "_page_spans", "pages._page_view", "pages.compute_doc_stats", "pages._cluster",
        "main._outline", "main.block_text", "embedded_toc.apply_bookmarks", "embedded_toc.cap_title",
    ],
)
def test_no_stage_contains_a_limit(
    client: GlosaClient, pdf: str, target: str, limit: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    def expired(*args: Any, **kwargs: Any) -> Any:
        raise limit("time is up")

    with monkeypatch.context() as patch:
        patch.setattr(f"glosa.flash.{target}", expired)
        with pytest.raises(GlosaError) as info:
            client.submit_document(pdf)
    assert type(info.value.__cause__) is limit and info.value.usage is not None
    assert client.list_documents()["total"] == 0 and lock_is_free()
    client.submit_document(pdf)  # the next document is indexed as usual
    assert client.list_documents()["total"] == 1


def test_a_limit_in_any_function_reaches_the_caller(client: GlosaClient, pdf: str) -> None:
    """Raise at the first call of one function after another of the parse and the layout."""
    pages = [short_page(b"1 Alpha"), short_page(b"2 Beta"), short_page(b"3 Gamma")]
    Path(pdf).write_bytes(document(pages))  # little text: each run parses it again
    client.submit_document(pdf)
    empty(client)
    seen: dict[Any, None] = {}
    stop: Any = None

    def trace(frame: Any, event: str, arg: Any) -> None:  # sees every call, no lines
        code = frame.f_code
        if code not in seen and frame.f_globals.get("__name__", "").startswith("glosa.flash"):
            seen[code] = None
            if code is stop:
                raise TimeLimit("time is up")  # also ends the tracing

    def run(at: Any) -> BaseException | None:
        nonlocal stop
        stop = at
        seen.clear()
        before = sys.gettrace()
        sys.settrace(trace)
        try:
            client.submit_document(pdf)
        except GlosaError as exc:
            return exc
        finally:
            sys.settrace(before)
        return None

    assert run(None) is None
    functions = [code for code in seen if "<" not in code.co_name]
    assert len(functions) > 100
    empty(client)
    for code in functions[:: len(functions) // 40]:
        exc = run(code)
        assert TimeLimit in chain(exc), f"swallowed in {code.co_qualname if hasattr(code, 'co_qualname') else code.co_name}"
        assert client.list_documents()["total"] == 0 and lock_is_free()


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_a_signal_at_any_moment_reaches_the_caller(client: GlosaClient, pdf: str) -> None:
    client.submit_document(pdf)  # imports are done: an alarm must not land in one
    start = time.monotonic()
    client.submit_document(pdf)
    span = time.monotonic() - start
    empty(client)
    fired = False

    def expired(*args: Any) -> None:
        nonlocal fired
        fired = True
        raise TimeLimit("time is up")

    before = signal.signal(signal.SIGALRM, expired)
    try:
        for i in range(40):
            fired, caught = False, None
            signal.setitimer(signal.ITIMER_REAL, span * (i + 1) / 60)
            try:
                client.submit_document(pdf)
            except GlosaError as exc:
                caught = exc
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if fired:
                assert caught is not None and client.list_documents()["total"] == 0 and lock_is_free()
            empty(client)
    finally:
        signal.signal(signal.SIGALRM, before)


@pytest.mark.parametrize("limit", LIMITS)
def test_tools_and_chat_raise_a_limit(
    client: GlosaClient, pdf: str, mock_llm: MockLLM, limit: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    client.submit_document(pdf)

    def expired(*args: Any, **kwargs: Any) -> Any:
        raise limit("time is up")

    with monkeypatch.context() as patch:
        patch.setattr(DocStore, "list_documents", expired)
        patch.setattr(DocStore, "delete_document", expired)
        with pytest.raises(limit):
            client.call_tool("browse_documents", {})
        with pytest.raises(limit):  # not reported as "Deletion failed"
            client.call_tool("remove_document", {"doc_names": ["doc.pdf"]}, include_management=True)
        calls = [{"id": "c1", "name": "browse_documents", "arguments": {}}]
        mock_llm.default = lambda req: chat_response(None, tool_calls=calls)
        sent = len(mock_llm.requests)
        with pytest.raises(limit):
            client.chat("q")
        assert len(mock_llm.requests) == sent + 1  # the model was not asked again
    assert "errorCode" not in json.loads(client.call_tool("browse_documents", {}))


# Broad handlers that contain nothing: (file, function).
_RERAISE = {
    ("indexer.py", "submit_document"),  # wraps it; the original stays the __cause__
    ("chat.py", "events"),  # raises, unless the stream was closed
    ("llm/http.py", "_run"),  # raises, unless the stream was closed
    ("llm/http.py", "_shut"),  # best effort
    ("llm/http.py", "_abort"),  # best effort, in the thread that closes a stream
}


def test_every_broad_handler_lets_foreign_exceptions_through() -> None:
    root = Path(glosa.__file__).parent
    broad = set()
    for path in root.rglob("*.py"):
        for func in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(func, ast.FunctionDef):
                continue
            for node in ast.walk(func):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                # OSError too: a TimeoutError, the usual time limit, is one
                caught = "Exception" if node.type is None else ast.unparse(node.type)
                if not {"Exception", "OSError"} & set(caught.strip("()").split(", ")):
                    continue
                first = ast.unparse(node.body[0]).split("\n    ")
                if first != [f"if is_foreign({node.name}):", "raise"]:
                    broad.add((path.relative_to(root).as_posix(), func.name))
    assert broad <= _RERAISE, sorted(broad - _RERAISE)
