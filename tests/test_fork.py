"""A process forked while other threads use glosa can still use it (POSIX)."""

from __future__ import annotations

import _thread
import contextlib
import faulthandler
import gc
import logging
import os
import random
import signal
import sys
import threading
import time

import pytest

import glosa.pdf as pdf
import glosa.store as store_mod
from glosa import GlosaClient
from glosa.config import Backend
from glosa.flash import _lazy, data
from glosa.llm import http, retry
from glosa.llm.http import LLMClient
from glosa.store import DocStore


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_child_does_not_inherit_a_held_lock() -> None:
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with pdf.PDFIUM_LOCK, _lazy._BUILD_LOCK, data._LOCK, retry._REFUSED_LOCK:
            held.set()
            done.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(10)
    try:
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            ok = all(
                lock.acquire(blocking=False)
                for lock in (pdf.PDFIUM_LOCK, _lazy._BUILD_LOCK, data._LOCK, retry._REFUSED_LOCK)
            )
            os._exit(0 if ok else 1)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        assert not pdf.PDFIUM_LOCK.acquire(blocking=False)  # the parent's lock is untouched
    finally:
        done.set()
        thread.join()


DOC = dict(pages=["text"] * 3, tree=[], description=None, mode="flash", toc_source=None, metadata=None)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("reading", [False, True])
def test_documents_added_on_both_sides_of_a_fork_are_all_kept(tmp_path, reading) -> None:
    """Also when another thread has the library open: the child must not share its locks."""
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)
    held, done = threading.Event(), threading.Event()

    def read() -> None:
        with store.session():
            store.list_documents()
            held.set()
            done.wait(30)
            assert store.list_documents()[1] >= 1  # its connection was closed for the fork

    thread = threading.Thread(target=read)
    if reading:
        thread.start()
        held.wait(10)
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)
        code = 1
        try:
            for i in range(10):
                store.add_document(name=f"child{i}.pdf", **DOC)
            code = 0
        finally:
            os._exit(code)
    done.set()
    if reading:
        thread.join()
    for i in range(10):
        store.add_document(name=f"parent{i}.pdf", **DOC)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert DocStore(tmp_path / "lib").list_documents()[1] == 21


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_fork_waits_for_a_write_under_way(tmp_path) -> None:
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)
    writing = threading.Event()

    def pages():
        yield "one"
        writing.set()
        time.sleep(0.5)
        yield "two"

    thread = threading.Thread(target=lambda: store.add_document(name="slow.pdf", **{**DOC, "pages": pages()}))
    thread.start()
    writing.wait(10)
    pid = os.fork()
    if pid == 0:
        signal.alarm(20)
        code = 1
        try:
            store.add_document(name="child.pdf", **DOC)
            code = 0 if store.list_documents()[1] == 3 else 2
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    thread.join()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_clients_lock_is_free_in_the_child(tmp_path) -> None:
    client = GlosaClient(index={"storage_path": str(tmp_path / "lib")})
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with client._lock:
            held.set()
            done.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(10)
    try:
        pid = os.fork()
        if pid == 0:
            signal.alarm(20)
            code = 1
            try:
                code = client.list_documents()["total"]
            finally:
                os._exit(code)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    finally:
        done.set()
        thread.join()


class Limit(Exception):
    """What a caller's signal handler raises."""


@pytest.fixture
def no_hang(capfd):
    """End the test run with a traceback when the main thread is stuck for good."""
    with capfd.disabled():
        stderr = os.dup(2)
    faulthandler.dump_traceback_later(60, exit=True, file=stderr)
    yield
    faulthandler.cancel_dump_traceback_later()
    os.close(stderr)


class Armed:
    """A signal handler that raises, once, and only while :meth:`run` runs something."""

    on = False

    def __call__(self, *_: object) -> None:
        if self.on:
            self.on = False
            raise Limit

    def run(self, work) -> None:
        try:
            try:
                self.on = True
                work()
            finally:
                self.on = False
        except Limit:
            pass


def _interrupt_often(work, times: int) -> None:
    """Run ``work`` over and over while a signal handler raises in it at random moments."""
    armed, stop, rng = Armed(), threading.Event(), random.Random(1)

    def interrupt() -> None:
        while not stop.wait(rng.uniform(0.0002, 0.002)):
            _thread.interrupt_main()

    old = signal.signal(signal.SIGINT, armed)
    thread = threading.Thread(target=interrupt)
    thread.start()
    def until_interrupted() -> None:
        while True:
            work()

    try:
        for _ in range(times):
            armed.run(until_interrupted)
    finally:
        stop.set()
        thread.join()
        signal.signal(signal.SIGINT, old)


def _still_usable(store: DocStore) -> bool:
    """Can another thread use the library?"""
    seen: list[int] = []
    thread = threading.Thread(target=lambda: seen.append(store.list_documents()[1]), daemon=True)
    thread.start()
    thread.join(10)
    return seen == [1]


@pytest.mark.usefixtures("no_hang")
@pytest.mark.parametrize("what", ["gate", "calls", "session"])
def test_a_time_limit_inside_a_store_call_does_not_block_the_library(tmp_path, what) -> None:
    store = DocStore(tmp_path / "lib")
    doc_id, _ = store.add_document(name="first.pdf", **DOC)

    def work() -> None:
        if what == "gate":
            call = store_mod._FORK_GATE.enter()
            del call
        elif what == "calls":
            store.list_documents()
        else:
            with store.session():
                for _ in range(20):
                    store.page_count(doc_id)

    _interrupt_often(work, 100)
    assert _still_usable(store)
    gc.collect()
    assert not store_mod._FORK_GATE.calls


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.usefixtures("no_hang")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_time_limit_during_a_fork_does_not_block_the_library(tmp_path) -> None:
    """Python drops what a signal handler raises inside a fork hook, and goes on."""
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)

    def fork() -> None:
        signal.setitimer(signal.ITIMER_REAL, random.uniform(0.0001, 0.003))
        if os.fork() == 0:
            os._exit(0)

    armed = Armed()
    old = signal.signal(signal.SIGALRM, armed)
    try:
        for _ in range(150):
            armed.run(fork)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        while logging._lock._is_owned():  # one may have struck in logging's own fork hook
            logging._lock.release()
        with contextlib.suppress(ChildProcessError):  # no more children
            while True:
                os.wait()
    assert _still_usable(store)


def test_a_signal_handler_may_use_the_library(tmp_path) -> None:
    store = DocStore(tmp_path / "lib")
    doc_id, _ = store.add_document(name="first.pdf", **DOC)
    seen = []
    old = signal.signal(signal.SIGINT, lambda *_: seen.append(store.page_count(doc_id)))
    try:
        gate = store_mod._FORK_GATE
        real = gate._busy
        for _ in range(50):
            call = gate.enter()
            _thread.interrupt_main()
            assert real() == {threading.get_ident()}
            del call
    finally:
        signal.signal(signal.SIGINT, old)
    assert seen and set(seen) == {3}


def test_a_call_inside_another_one_of_the_same_session_works(tmp_path) -> None:
    """From a signal handler, or from the pages given to add_document."""
    store = DocStore(tmp_path / "lib")
    first, _ = store.add_document(name="first.pdf", **DOC)

    def pages():
        yield str(store.page_count(first))
        yield str(store.list_documents()[1])

    with store.session():
        second, _ = store.add_document(name="second.pdf", **{**DOC, "pages": pages()})
        assert [text for _, text in store.get_pages(second, [1, 2])] == ["3", "1"]
        assert store.list_documents()[1] == 2


def test_a_session_left_open_by_a_thread_that_ended_is_closed(tmp_path) -> None:
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)
    left = []

    def begin() -> None:
        session = store.session()
        session.__enter__()
        store.list_documents()
        left.append(session)

    thread = threading.Thread(target=begin)
    thread.start()
    thread.join()
    assert len(store_mod._FORK_GATE.pinned) <= 1
    left.clear()
    gc.collect()
    assert not store_mod._FORK_GATE.pinned


@pytest.mark.parametrize("thread", ["same", "another"])
@pytest.mark.parametrize("what", ["session", "_connection", "_connect", "_reading"])
def test_what_an_interrupted_call_left_does_not_disturb_a_later_one(tmp_path, what, thread) -> None:
    """A signal handler can raise just as a ``with`` block begins. What it began then ends with
    the exception, here in the middle of a later call."""
    store = DocStore(tmp_path / "lib")
    doc_id, _ = store.add_document(name="first.pdf", **DOC)
    left = [store.session()]
    left[0].__enter__()
    store.page_count(doc_id)
    if what != "session":
        left.append(getattr(store, what)(**({} if what == "_reading" else {"create": False})))
        left[1].__enter__()

    def pages():
        if thread == "same":
            left.clear()
        else:
            other = threading.Thread(target=left.clear)
            other.start()
            other.join()
        yield from (1, 2)

    with store.session():
        assert store.page_count(doc_id) == 3
        assert [number for number, _ in store.get_pages(doc_id, pages())] == [1, 2]
        assert store.page_count(doc_id) == 3
    assert store._pin() is None  # nothing is left open


def test_a_client_subclass_may_define_equality(tmp_path) -> None:
    class Mine(GlosaClient):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, Mine)

    one, two = (Mine(index={"storage_path": str(tmp_path / "lib")}) for _ in range(2))
    assert one == two and one.list_documents()["total"] == 0


def test_an_llm_client_subclass_may_define_equality() -> None:
    class Mine(LLMClient):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, Mine)

    one, two = (Mine(Backend.from_value({"base_url": "http://127.0.0.1:9/v1", "api_key": "k"})) for _ in range(2))
    assert one == two and sum(ref() is one or ref() is two for ref in list(http._CLIENTS)) == 2


def _slow_write(store: DocStore, seconds: float) -> threading.Thread:
    """A write in another thread that is under way when this returns, and lasts so long."""
    writing = threading.Event()

    def pages():
        yield "one"
        writing.set()
        time.sleep(seconds)
        yield "two"

    thread = threading.Thread(target=lambda: store.add_document(name="slow.pdf", **{**DOC, "pages": pages()}))
    thread.start()
    writing.wait(10)
    return thread


def _child_adds(store: DocStore, name: str) -> int:
    """Fork; the child stores three documents. Returns its exit code."""
    pid = os.fork()
    if pid == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(20)
        code = 1
        try:
            for i in range(3):
                store.add_document(name=f"{name}-{i}.pdf", **DOC)
            code = 0
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.usefixtures("no_hang")
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("forks", [1, 2])
def test_a_time_limit_does_not_end_the_wait_for_a_write_before_a_fork(tmp_path, forks) -> None:
    """It used to: the child was then forked in the middle of the write, and lost documents."""
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)
    armed, codes = Armed(), []
    old = signal.signal(signal.SIGALRM, armed)
    writer = _slow_write(store, 0.8)
    other = threading.Thread(target=lambda: codes.append(_child_adds(store, "other")))
    started = time.monotonic()
    try:
        if forks == 2:  # this thread then waits for its turn
            other.start()
            time.sleep(0.1)
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        armed.run(lambda: codes.append(_child_adds(store, "mine")))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        writer.join()
        if forks == 2:
            other.join()
    assert codes == [0] * forks and time.monotonic() - started < 10
    assert store.list_documents()[1] == 2 + 3 * forks


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_fork_closes_what_an_interrupted_call_left_open(tmp_path) -> None:
    store = DocStore(tmp_path / "lib")
    store.add_document(name="first.pdf", **DOC)
    left = store._connection(create=True)  # not registered as a call
    conn = left.__enter__()
    assert _child_adds(store, "child") == 0
    assert conn.closed_for_fork and store.list_documents()[1] == 4
    with contextlib.suppress(Limit):
        left.__exit__(Limit, Limit(), None)


def test_closing_a_connection_does_not_wait_for_a_fork_that_waits(tmp_path) -> None:
    """The fork may wait for a write that waits for the connection's transaction."""
    gate = store_mod._ForkGate()
    entered = threading.Event()

    def close() -> None:
        call = gate.enter(closing=True)
        entered.set()
        del call

    gate.fork_lock.acquire()
    threading.Thread(target=close).start()
    assert entered.wait(10)
    entered.clear()
    gate.last_lock.acquire()  # now the fork waits no more
    threading.Thread(target=close).start()
    assert not entered.wait(0.2)
    gate.last_lock.release()
    assert entered.wait(10)


def test_an_exception_does_not_keep_another_threads_call_under_way() -> None:
    gate = store_mod._ForkGate()
    begun, end = threading.Event(), threading.Event()

    def other() -> None:
        call = gate.enter()
        begun.set()
        end.wait(10)
        del call

    def trace(frame, event, arg):
        if event == "return" and frame.f_code is store_mod._ForkGate._busy.__code__:
            raise Limit  # as a signal handler may, anywhere
        return trace

    thread = threading.Thread(target=other)
    thread.start()
    begun.wait(10)
    before = sys.gettrace()
    try:
        sys.settrace(trace)
        gate._busy()
    except Limit as exc:
        kept = exc
    finally:
        sys.settrace(before)
    end.set()
    thread.join()
    assert kept.__traceback__ is not None and not gate.calls
