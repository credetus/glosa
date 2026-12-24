"""A process forked while other threads use glosa can still use it (POSIX)."""

from __future__ import annotations

import os
import signal
import threading
import time

import pytest

import glosa.pdf as pdf
from glosa import GlosaClient
from glosa.flash import _lazy, data
from glosa.llm import retry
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
