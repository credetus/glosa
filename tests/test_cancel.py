"""Ending a run early: a foreign exception (a time limit) or a fatal error must not wait for the model."""

import gc
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import httpx
import pytest

import glosa.standard as ST
import glosa.summarize as S
from glosa.config import Backend, IndexConfig, Limits
from glosa.errors import CallCancelled, GlosaError, LLMError
from glosa.indexer import submit_document
from glosa.llm.http import LLMClient, RunClient
from glosa.llm.retry import reraise_caller_timeout
from glosa.store import DocStore
from mock_llm import chat_response, plausible_reply, sse_chunks

MSGS = [{"role": "user", "content": "hi"}]
httpx.create_ssl_context()  # slow the first time, and a limit must not land there


class TimeLimit(Exception):
    """Stands in for celery.exceptions.SoftTimeLimitExceeded."""


class Hang:
    """A mock_llm handler that never answers until released; counts its requests."""

    def __init__(self, when=lambda req: True):
        self.when, self.release, self.started = when, threading.Event(), threading.Semaphore(0)

    def __call__(self, req):
        if self.when(req):
            self.started.release()
            self.release.wait(30)
            return {"close": True}
        return plausible_reply(req)


@pytest.fixture
def hang(mock_llm):
    handler = mock_llm.default = Hang()
    yield handler
    handler.release.set()


@pytest.fixture(scope="module")
def make_pdf_for_limits(tmp_path_factory):
    import pypdfium2.raw as pdfium

    doc = pdfium.FPDF_CreateNewDocument()
    for n in range(1, 7):
        pg = pdfium.FPDFPage_New(doc, n - 1, 612, 792)
        lines = [(f"{n}. Chapter {n}", 18.0, 740)]
        lines += [(f"Sentence {k} of chapter {n} says something about topic {n * k} in plain words.", 10.0, 715 - 12 * k) for k in range(50)]
        for text, size, y in lines:
            obj = pdfium.FPDFPageObj_NewTextObj(doc, b"Helvetica", size)
            raw = (text + "\0").encode("utf-16-le")
            buf = (pdfium.FPDF_WCHAR * (len(raw) // 2)).from_buffer_copy(raw)
            pdfium.FPDFText_SetText(obj, buf)
            pdfium.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 72, y)
            pdfium.FPDFPage_InsertObject(pg, obj)
        pdfium.FPDFPage_GenerateContent(pg)
        pdfium.FPDF_ClosePage(pg)
    import pypdfium2

    path = tmp_path_factory.mktemp("limits") / "chapters.pdf"
    pypdfium2.PdfDocument(doc).save(str(path))
    return path


def glosa_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("glosa-")]


def gone(timeout=1.0):
    end = time.monotonic() + timeout
    while glosa_threads() and time.monotonic() < end:
        time.sleep(0.01)
    return glosa_threads() == []


def in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as exc:
            out["error"] = exc
        out["at"] = time.monotonic()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


@pytest.fixture
def limit_after(monkeypatch):
    """Raise ``exc`` in the waiting thread as a signal handler would, once ``ready()``."""

    def install(exc, ready):
        real = S.SimpleQueue

        class Queue:
            def __init__(self):
                self.q = real()
                self.put, self.empty = self.q.put, self.q.empty

            def get(self, timeout=None):
                if threading.current_thread() is threading.main_thread() and ready():
                    raise exc
                return self.q.get(timeout=0.02) if timeout else self.q.get()

        monkeypatch.setattr(S, "SimpleQueue", Queue)

    return install


@pytest.mark.parametrize("reuse", [False, True])
def test_cancel_ends_calls_in_flight_and_only_its_own(mock_llm, reuse):
    base = LLMClient(Backend.from_value(mock_llm.backend()))
    mine, other = base.scoped(), base.scoped()
    if reuse:  # the hanging call then runs on a kept-alive connection
        mock_llm.default = lambda req: chat_response("ok")
        for client in (mine, other):
            client.complete(MSGS, model="m")
        assert len(mine._streams) == 1
    hang = mock_llm.default = Hang(lambda req: req["json"]["model"] == "hang")
    calls = [in_thread(lambda: mine.complete(MSGS, model="hang"))]
    assert hang.started.acquire(timeout=20)
    calls.append(in_thread(lambda: other.complete(MSGS, model="hang")))
    calls.append(in_thread(lambda: base.complete(MSGS, model="hang")))
    assert hang.started.acquire(timeout=20) and hang.started.acquire(timeout=20)
    started = time.monotonic()
    mine.cancel()
    calls[0][0].join(5)
    assert calls[0][1]["at"] - started < 1 and isinstance(calls[0][1]["error"], CallCancelled)
    time.sleep(0.1)
    assert calls[1][0].is_alive() and calls[2][0].is_alive()  # nobody else's call ended
    sent = len(mock_llm.requests)
    with pytest.raises(CallCancelled):
        mine.complete(MSGS, model="m")
    assert len(mock_llm.requests) == sent and mine._http_client is None
    assert other.complete(MSGS, model="m").content and base.complete(MSGS, model="m").content
    other.cancel()
    hang.release.set()
    base.close()


def test_cancel_ends_the_wait_before_a_retry(mock_llm):
    mock_llm.default = lambda req: {"status": 503, "headers": {"retry-after": "30"}, "json": {}}
    run = LLMClient(Backend.from_value(mock_llm.backend())).scoped()
    thread, out = in_thread(lambda: run.complete(MSGS, model="m"))
    while not mock_llm.requests:
        time.sleep(0.01)
    time.sleep(0.1)
    started = time.monotonic()
    run.cancel()
    thread.join(5)
    assert out["at"] - started < 1 and isinstance(out["error"], CallCancelled)
    assert len(mock_llm.requests) == 1


def test_a_connection_opened_after_cancel_carries_no_request(mock_llm):
    mock_llm.default = lambda req: chat_response("ok")
    run = LLMClient(Backend.from_value(mock_llm.backend())).scoped()
    trace = run._trace

    def late(event, info):  # cancel() lands while the connection is being made
        if event.endswith("connect_tcp.complete"):
            run.cancel()
        trace(event, info)

    run._trace = late
    with pytest.raises(CallCancelled):
        run.complete(MSGS, model="m")
    assert mock_llm.requests == []


def test_scoped_client_keeps_the_settings(mock_llm):
    base = LLMClient(Backend.from_value(mock_llm.backend()), max_retries=3, sleep=lambda s: None)
    run = base.scoped()
    assert isinstance(run, RunClient) and (run.max_retries, run._sleep) == (3, base._sleep)
    assert run._lock is not base._lock and not hasattr(base, "cancel")
    with S.run_scope(run) as same:
        assert same is run


def test_only_a_plain_client_is_scoped(mock_llm):
    class Mine(LLMClient):
        pass

    for llm in (Mine(Backend.from_value(mock_llm.backend())), object()):
        with S.run_scope(llm) as same:
            assert same is llm


@pytest.mark.parametrize("exc", [TimeLimit("limit"), TimeoutError("limit"), KeyboardInterrupt()])
@pytest.mark.parametrize("where", ["flash", "standard", "description"])
def test_time_limit_leaves_submit_at_once(mock_llm, make_pdf_for_limits, tmp_path, limit_after, where, exc):
    only = "one-sentence description" if where == "description" else ""
    hang = mock_llm.default = Hang(lambda req: only in req["json"]["messages"][-1]["content"])
    limit_after(exc, lambda: hang.started._value > 0)
    base = LLMClient(Backend.from_value(mock_llm.backend()))
    store = DocStore(str(tmp_path / "lib"))
    started = time.monotonic()
    with pytest.raises((GlosaError, KeyboardInterrupt)) as info:
        submit_document(make_pdf_for_limits, mode="standard" if where == "standard" else "flash",
                        store=store, llm=base, cfg=IndexConfig(model="m"), limits=Limits())
    assert time.monotonic() - started < 10
    assert exc in (info.value, info.value.__cause__)
    assert gone()  # nothing left for the interpreter to wait for at exit
    time.sleep(0.2)  # the server may still be counting a request sent before the limit
    sent = len(mock_llm.requests)
    time.sleep(0.4)
    assert len(mock_llm.requests) == sent
    hang.release.set()


def test_a_fatal_error_does_not_wait_for_hanging_calls(mock_llm):
    hang = mock_llm.default = Hang()
    tree = [{"title": f"L{i}", "start_index": i, "end_index": i} for i in range(1, 5)]
    pages = ["word " * 400] * 4
    mock_llm.enqueue(lambda req: (hang.started.acquire(timeout=20), {"status": 401, "json": {}})[1])
    started = time.monotonic()
    with S.run_scope(LLMClient(Backend.from_value(mock_llm.backend()))) as llm:
        with pytest.raises(LLMError):
            S.summarize_tree(tree, pages, llm=llm, model="m", usage=None, concurrency=4)
        assert time.monotonic() - started < 5
        assert glosa_threads() == []  # one of glosa's own errors: the workers were joined
    hang.release.set()


def test_finished_returns_each_future_once_and_those_dropped_by_shutdown():
    release = threading.Event()
    pool, done = ThreadPoolExecutor(1), S.Finished()
    running, queued = done.watch(pool.submit(release.wait, 10)), done.watch(pool.submit(int))
    pool.shutdown(wait=False, cancel_futures=True)
    assert done.wait() == [queued] and queued.cancelled()
    release.set()
    assert done.wait() == [running]


def test_split_threads_end_after_an_interrupt(limit_after):
    """Dropped look-ahead steps used to leave the split threads waiting for good."""
    release, busy = threading.Event(), threading.Semaphore(0)

    def step(i):
        busy.release()
        release.wait(10)

    run = ST._Run(["some words " * 60] * 20, llm=None, model="m", usage=None, concurrency=2,
                  cfg=IndexConfig(max_page_num_each_node=2, max_token_num_each_node=10))
    run._split_node = lambda node: run._map(step, [(i,) for i in range(8)])
    limit_after(TimeLimit(), lambda: busy._value >= 2)
    roots = [{"title": "a", "start_index": 1, "end_index": 10}, {"title": "b", "start_index": 11, "end_index": 20}]
    try:
        with pytest.raises(TimeLimit) as info:
            run._split_large(roots)
        run.close(info.value)
    finally:
        release.set()
    assert gone(3.0)


# ---------------------------------------------------------------------------
# chat: calls run on the caller's thread, where httpx takes a TimeoutError for its own


def _network_error(raise_it):
    """``raise_it``'s TimeoutError as httpx reports it."""
    try:
        try:
            raise_it()
        except TimeoutError as exc:
            raise httpx.ReadTimeout("timed out") from exc
    except httpx.ReadTimeout as exc:
        return exc


class Handlers:
    def method(self, signum, frame):
        raise TimeoutError("time is up")


def deep_handler(*args):
    Handlers().method(*args)


def renamed_handler(sig, _):
    raise TimeoutError("time is up")


@pytest.mark.parametrize("handler", [Handlers().method, deep_handler, renamed_handler, partial(renamed_handler, 14)])
def test_a_handlers_timeout_is_told_from_the_networks(handler):
    def interrupted():
        frame = sys._getframe()
        handler(frame) if isinstance(handler, partial) else handler(14, frame)

    with pytest.raises(TimeoutError, match="time is up"):
        reraise_caller_timeout(_network_error(interrupted))

    def network():
        raise TimeoutError("timed out")

    reraise_caller_timeout(_network_error(network))  # returns: it is retried as before


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
@pytest.mark.parametrize("stream", [False, True])
def test_a_timeout_error_from_a_handler_ends_a_chat(mock_llm, tmp_path, hang, stream):
    from glosa import GlosaClient

    backend = mock_llm.backend()
    client = GlosaClient(index={"storage_path": str(tmp_path)}, chat={"model": "m", "backend": backend})

    def expired(signum, frame):
        raise TimeoutError("time is up")

    def ask():
        answer = client.chat("q", stream=stream)
        return "".join(answer) if stream else answer

    hang.when = lambda req: False
    assert ask()  # the imports are done: an alarm must not land in one
    hang.when = lambda req: True
    before = signal.signal(signal.SIGALRM, expired)
    try:
        for _ in range(3):
            sent = len(mock_llm.requests)
            signal.setitimer(signal.ITIMER_REAL, 0.2)
            started = time.monotonic()
            with pytest.raises(TimeoutError, match="time is up"):
                ask()
            assert time.monotonic() - started < 2
            assert len(mock_llm.requests) == sent + 1  # not retried
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    hang.when = lambda req: False
    assert ask()  # the connection pool still works


def test_a_network_timeout_in_a_chat_is_retried(mock_llm):
    hang = mock_llm.default = Hang(lambda req: len(mock_llm.requests) == 1)
    client = LLMClient(Backend.from_value(mock_llm.backend(timeout=0.3)), sleep=lambda s: None)
    assert client.complete(MSGS, model="m").content and len(mock_llm.requests) == 2
    hang.release.set()


def test_a_dropped_stream_closes_its_response(mock_llm):
    mock_llm.default = lambda req: {"sse": sse_chunks("one", "two", "three")}
    client = LLMClient(Backend.from_value(mock_llm.backend()))
    handle = client.stream(MSGS, model="m")
    next(handle)
    resp = handle._response
    assert not resp.is_closed
    del handle
    gc.collect()
    assert resp.is_closed
