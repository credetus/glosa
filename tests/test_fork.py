"""A process forked while another thread parses a PDF can still index (POSIX)."""

from __future__ import annotations

import os
import signal
import threading

import pytest

import glosa.pdf as pdf
from glosa.flash import _lazy, data
from glosa.llm import retry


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
