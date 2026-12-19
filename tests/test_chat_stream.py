"""Tests for glosa.chat streaming: ChatStream views, weave, close/cancel and chunk streams."""

from __future__ import annotations

import json
import threading
import time

import pytest

from glosa.chat import CUT_SHORT, MODEL_TAG, ChatStream, ChunkStream, run_chat, weave
from glosa.errors import GlosaError, LLMError
from glosa.llm import LLMClient
from glosa.llm import retry as retry_mod
from mock_llm import sse_chunks

SYSTEM = "SYSTEM PROMPT"
PAGE_ARGS = {"doc_name": "a.pdf", "pages": "1"}
PAGE_ARGS_JSON = json.dumps(PAGE_ARGS)
PAGE_OUT = json.dumps({"success": True, "content": [{"page": 1, "text": "page one text"}]})


def spec(name: str) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": {"type": "object"}},
    }


class FakeRunner:
    """Stands in for glosa.tools.ToolRunner: .specs and .call(name, arguments) -> str."""

    def __init__(self, outputs: dict | None = None) -> None:
        self.specs = [spec("get_page_content"), spec("browse_documents")]
        self.calls: list[tuple[str, object]] = []
        self.outputs = outputs or {}

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        out = self.outputs.get(name)
        if callable(out):
            return out(arguments)
        if out is not None:
            return out
        return json.dumps({"success": True, "tool": name, "n": len(self.calls)})


@pytest.fixture(autouse=True)
def _fresh_memo():
    retry_mod.clear_refused()
    yield
    retry_mod.clear_refused()


@pytest.fixture
def llm(mock_llm):
    client = LLMClient(mock_llm.backend(), lane="chat", sleep=lambda s: None)
    yield client
    client.close()


def chat(llm, runner, messages="What is it?", **kw):
    kw.setdefault("model", "m1")
    kw.setdefault("system_prompt", SYSTEM)
    return run_chat(messages, llm=llm, runner=runner, **kw)


def bodies(mock) -> list[dict]:
    return [r["json"] for r in mock.requests]


def content_chunk(text: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "mock-model",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }


def script_two_turns(mock_llm) -> None:
    """Turn 1: thinking, narration and one tool call. Turn 2: the answer."""
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                "Checking.",
                reasoning=["Let me ", "look."],
                tool_calls=[{"id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS}],
            )
        },
        {"sse": sse_chunks("The answer ", "is 42.")},
    )


# --------------------------------------------------------------------------- views


def test_stream_is_lazy(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(), stream=True)
    assert isinstance(s, ChatStream)
    _ = s.events  # reading the attribute starts nothing
    time.sleep(0.05)
    assert mock_llm.requests == []
    assert next(s) == "[thinking] Let me "
    assert len(mock_llm.requests) == 1
    s.close()


def test_text_view_weaves_the_process(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(outputs={"get_page_content": PAGE_OUT}), stream=True)
    text = "".join(s)
    assert text == (
        "[thinking] Let me look."
        "\n\nChecking."
        f"\n\n[tool_call] get_page_content {PAGE_ARGS_JSON}"
        f"\n[tool_result] get_page_content: {PAGE_OUT}"
        "\n\nThe answer is 42."
    )
    assert len(mock_llm.requests) == 2
    body = bodies(mock_llm)[0]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}


def test_show_process_false_yields_answer_deltas_only(mock_llm, llm):
    script_two_turns(mock_llm)
    pieces = list(chat(llm, FakeRunner(), stream=True, show_process=False))
    assert pieces == ["Checking.", "The answer ", "is 42."]


def test_show_process_options(mock_llm, llm):
    script_two_turns(mock_llm)
    out = "x" * 50
    s = chat(
        llm,
        FakeRunner(outputs={"get_page_content": out}),
        stream=True,
        show_process={"thinking": False, "max_chars": 10},
    )
    text = "".join(s)
    assert "[thinking]" not in text
    assert text == (
        "Checking."
        f"\n\n[tool_call] get_page_content {PAGE_ARGS_JSON[:10]}... (+{len(PAGE_ARGS_JSON) - 10} chars)"
        "\n[tool_result] get_page_content: xxxxxxxxxx... (+40 chars)"
        "\n\nThe answer is 42."
    )


def test_events_view(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(outputs={"get_page_content": PAGE_OUT}), stream=True)
    events = list(s.events)
    done = events.pop()
    assert events == [
        {"type": "thinking", "delta": "Let me "},
        {"type": "thinking", "delta": "look."},
        {"type": "answer", "delta": "Checking."},
        {"type": "tool_call", "call_id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS},
        {"type": "tool_result", "call_id": "c1", "name": "get_page_content", "output": PAGE_OUT},
        {"type": "answer", "delta": "The answer "},
        {"type": "answer", "delta": "is 42."},
    ]
    assert done["type"] == "done"
    assert done["finish_reason"] == "stop"
    assert done["usage"]["total_tokens"] == 30
    assert len(done["usage"]["request_usage_entries"]) == 2
    msgs = done["messages"]
    assert [m["role"] for m in msgs] == ["assistant", "tool", "assistant"]
    assert msgs[0] == {
        "role": "assistant",
        "content": "Checking.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_page_content", "arguments": PAGE_ARGS_JSON},
            }
        ],
        "reasoning_content": "Let me look.",
        MODEL_TAG: "m1",
    }
    assert msgs[1] == {"role": "tool", "tool_call_id": "c1", "content": PAGE_OUT}
    assert msgs[2] == {"role": "assistant", "content": "The answer is 42.", MODEL_TAG: "m1"}
    # The stream's own accessors agree.
    assert s.messages == msgs
    assert s.finish_reason == "stop"
    assert s.usage["total_tokens"] == 30


def test_events_tool_output_is_not_clipped(mock_llm, llm):
    big = "y" * 10_000
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                tool_calls=[{"id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS}]
            )
        },
        {"sse": sse_chunks("ok")},
    )
    events = list(chat(llm, FakeRunner(outputs={"get_page_content": big}), stream=True).events)
    assert [e["output"] for e in events if e["type"] == "tool_result"] == [big]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("not json", "not json"), ("[1, 2]", "[1, 2]"), ("", ""), ('{"a": 1}', {"a": 1})],
)
def test_event_arguments_dict_only_when_json_object(mock_llm, llm, raw, expected):
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                tool_calls=[{"id": "c1", "name": "browse_documents", "arguments": raw}]
            )
        },
        {"sse": sse_chunks("ok")},
    )
    runner = FakeRunner()
    events = list(chat(llm, runner, stream=True).events)
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["arguments"] == expected
    assert runner.calls == [("browse_documents", raw)]  # the runner always gets the raw string


def test_server_without_tool_call_ids_gets_synthesized_matching_ids(mock_llm, llm):
    chunk = content_chunk("")
    chunk["choices"][0]["delta"] = {
        "tool_calls": [
            {
                "index": 0,
                "type": "function",
                "function": {"name": "browse_documents", "arguments": "{}"},
            }
        ]
    }
    finish = content_chunk("")
    finish["choices"][0]["delta"] = {}
    finish["choices"][0]["finish_reason"] = "tool_calls"
    mock_llm.enqueue({"sse": [chunk, finish]}, {"sse": sse_chunks("ok")})
    events = list(chat(llm, FakeRunner(), stream=True).events)
    call = next(e for e in events if e["type"] == "tool_call")
    result = next(e for e in events if e["type"] == "tool_result")
    assert call["call_id"].startswith("call_") and result["call_id"] == call["call_id"]
    sent = bodies(mock_llm)[1]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == call["call_id"]
    assert sent[-1]["tool_call_id"] == call["call_id"]


def test_thinking_from_the_reasoning_field_too(mock_llm, llm):
    """Servers that stream ``delta.reasoning`` (not reasoning_content) show thinking too,
    and the field goes back under its own name within the run."""

    def delta(d: dict, finish: str | None = None) -> dict:
        c = content_chunk("")
        c["choices"][0]["delta"] = d
        c["choices"][0]["finish_reason"] = finish
        return c

    call = {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": "browse_documents", "arguments": "{}"},
    }
    mock_llm.enqueue(
        {
            "sse": [
                delta({"reasoning": "Hmm, "}),
                delta({"reasoning": "browse."}),
                delta({"tool_calls": [call]}),
                delta({}, "tool_calls"),
            ]
        },
        {"sse": sse_chunks("Found it.")},
    )
    s = chat(llm, FakeRunner(), stream=True)
    events = list(s.events)
    assert [e for e in events if e["type"] == "thinking"] == [
        {"type": "thinking", "delta": "Hmm, "},
        {"type": "thinking", "delta": "browse."},
    ]
    replayed = bodies(mock_llm)[1]["messages"][2]
    assert replayed["role"] == "assistant" and replayed["reasoning"] == "Hmm, browse."
    assert "reasoning_content" not in replayed
    assert events[-1]["messages"][0]["reasoning"] == "Hmm, browse."


def test_reasoning_replayed_within_stream_run(mock_llm, llm):
    script_two_turns(mock_llm)
    list(chat(llm, FakeRunner(), stream=True))
    assistant = bodies(mock_llm)[1]["messages"][2]
    assert assistant["reasoning_content"] == "Let me look."
    assert assistant["content"] == "Checking."


# --------------------------------------------------------------------------- single view


def test_single_view_text_then_events(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(), stream=True)
    next(s)
    with pytest.raises(GlosaError, match="one run serves one view"):
        next(iter(s.events))
    s.close()


def test_single_view_events_then_text(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(), stream=True)
    next(iter(s.events))
    with pytest.raises(GlosaError, match="one run serves one view"):
        next(s)
    s.close()


def test_dropped_events_iterator_does_not_cancel(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(), stream=True)
    first = next(iter(s.events))  # the iterator is dropped right away
    assert first == {"type": "thinking", "delta": "Let me "}
    rest = list(s.events)
    assert rest[0] == {"type": "thinking", "delta": "look."}
    assert rest[-1]["type"] == "done"
    assert len(mock_llm.requests) == 2


def test_exhausted_text_view_stays_exhausted(mock_llm, llm):
    mock_llm.enqueue({"sse": sse_chunks("hi")})
    s = chat(llm, FakeRunner(), stream=True, show_process=False)
    assert list(s) == ["hi"]
    assert list(s) == []
    assert len(mock_llm.requests) == 1


# --------------------------------------------------------------------------- close / cancel


def test_close_before_iteration_sends_nothing(mock_llm, llm):
    script_two_turns(mock_llm)
    s = chat(llm, FakeRunner(), stream=True)
    s.close()
    s.close()  # idempotent
    assert list(s) == []
    time.sleep(0.05)
    assert mock_llm.requests == []


def test_close_mid_stream_closes_the_connection(mock_llm, llm):
    total = 2000
    produced: list[int] = []
    finished = threading.Event()

    def pieces():
        try:
            for i in range(total):
                produced.append(i)
                yield content_chunk(f"w{i} ")
        finally:
            finished.set()

    mock_llm.enqueue(lambda req: {"sse": pieces(), "chunk_delay": 0.005})
    runner = FakeRunner()
    s = chat(llm, runner, stream=True, show_process=False)
    assert next(s) == "w0 "
    s.close()
    # The server's write loop fails soon after the client closed the socket.
    assert finished.wait(5), "the server never saw the connection close"
    assert len(produced) < total
    assert list(s) == []
    time.sleep(0.1)
    assert len(mock_llm.requests) == 1
    assert runner.calls == []


def test_close_from_another_thread_unblocks_the_reader(mock_llm, llm):
    release = threading.Event()

    def slow():
        yield content_chunk("first ")
        release.wait(10)  # the server stalls mid-stream
        yield content_chunk("late")

    mock_llm.enqueue(lambda req: {"sse": slow()})
    s = chat(llm, FakeRunner(), stream=True, show_process=False)
    got: list[str] = []
    errors: list[BaseException] = []
    started = threading.Event()

    def consume():
        try:
            for piece in s:
                got.append(piece)
                started.set()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    try:
        assert started.wait(5)
        time.sleep(0.2)  # the consumer is now blocked reading the socket
        t0 = time.monotonic()
        s.close()
        t.join(5)
        assert not t.is_alive()
        assert time.monotonic() - t0 < 3
        assert got == ["first "]
        assert errors == []
        assert len(mock_llm.requests) == 1
    finally:
        release.set()


def test_close_during_a_tool_call_stops_the_run(mock_llm, llm):
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                tool_calls=[
                    {"id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS},
                    {"id": "c2", "name": "browse_documents", "arguments": {}},
                ]
            )
        }
    )
    mock_llm.default = lambda req: {"sse": sse_chunks("should not be requested")}
    holder: dict = {}

    def tool(_args):
        holder["stream"].close()  # same thread, while the run is executing
        return "out"

    runner = FakeRunner(outputs={"get_page_content": tool})
    s = chat(llm, runner, stream=True)
    holder["stream"] = s
    events = list(s.events)
    assert events == [
        {"type": "tool_call", "call_id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS}
    ]
    assert runner.calls == [("get_page_content", PAGE_ARGS_JSON)]
    assert len(mock_llm.requests) == 1
    assert s.messages is None


class _GateHandle:
    """A fake StreamHandle whose close from the run's cleanup blocks on a gate."""

    def __init__(self, gate: threading.Event, closing: threading.Event) -> None:
        self.gate = gate
        self.closing = closing
        self.closes = 0
        self.result = None
        self.sent = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.closes:
            raise StopIteration
        self.sent += 1
        return {"type": "content", "text": f"w{self.sent} "}

    def close(self):
        self.closes += 1
        if self.closes == 1:  # the first close: the run's cleanup, run by close()
            self.closing.set()
            self.gate.wait(5)


class _GateLLM:
    def __init__(self) -> None:
        self.gate = threading.Event()
        self.closing = threading.Event()
        self.handles: list[_GateHandle] = []

    def stream(self, messages, **kw):
        handle = _GateHandle(self.gate, self.closing)
        self.handles.append(handle)
        return handle

    def complete(self, messages, **kw):  # pragma: no cover - streams only
        raise AssertionError("not streamed")


@pytest.mark.parametrize("view", ["text", "events", "chunks"])
def test_next_racing_close_from_another_thread_stops_cleanly(view):
    """A consumer calling next() while close() (another thread) is tearing the
    run down must see the end of the stream, not 'generator already executing'."""
    fake = _GateLLM()
    kw = {"protocol": "chat_completions"} if view == "chunks" else {"show_process": False}
    s = run_chat(
        "hi", llm=fake, runner=FakeRunner(), model="m1", system_prompt=SYSTEM, stream=True, **kw
    )
    if view == "events":
        it = iter(s.events)
        assert next(it) == {"type": "answer", "delta": "w1 "}
    elif view == "text":
        it = s
        assert next(it) == "w1 "
    else:
        it = s
        assert next(it).choices[0].delta == {"role": "assistant", "content": ""}
        assert next(it).choices[0].delta.content == "w1 "
    closer = threading.Thread(target=s.close, daemon=True)
    closer.start()
    try:
        assert fake.closing.wait(5)  # close() is now inside the run's cleanup
        rest: list = []
        errors: list[BaseException] = []

        def consume():
            try:
                rest.extend(it)
            except BaseException as exc:  # recorded for the assertion
                errors.append(exc)

        consumer = threading.Thread(target=consume, daemon=True)
        consumer.start()
        time.sleep(0.1)  # the consumer reaches the stream while close() still runs
        fake.gate.set()
        consumer.join(5)
        closer.join(5)
        assert not consumer.is_alive() and not closer.is_alive()
        assert errors == []
        assert rest == []
        assert len(fake.handles) == 1  # no further model call
    finally:
        fake.gate.set()


class _ErrOnCloseHandle:
    """A fake StreamHandle: the second read blocks until close(), then fails raw."""

    def __init__(self) -> None:
        self.result = None
        self.reads = 0
        self.closed = threading.Event()
        self.blocked = threading.Event()

    def __iter__(self):
        return self

    def __next__(self):
        self.reads += 1
        if self.reads == 1:
            return {"type": "content", "text": "first "}
        self.blocked.set()
        self.closed.wait(5)
        raise ValueError("generator already executing")  # what a close race can raise

    def close(self):
        self.closed.set()


@pytest.mark.parametrize("view", ["text", "events", "chunks"])
def test_read_error_after_close_from_another_thread_is_a_clean_stop(view):
    handle = _ErrOnCloseHandle()

    class OneStream:
        def stream(self, messages, **kw):
            return handle

    kw = {"protocol": "chat_completions"} if view == "chunks" else {"show_process": False}
    s = run_chat(
        "hi", llm=OneStream(), runner=FakeRunner(), model="m1", system_prompt=SYSTEM,
        stream=True, **kw,
    )  # fmt: skip
    it = iter(s.events) if view == "events" else s
    got: list = []
    errors: list[BaseException] = []

    def consume():
        try:
            got.extend(it)
        except BaseException as exc:  # recorded for the assertion
            errors.append(exc)

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    assert handle.blocked.wait(5)  # the consumer is blocked in the second read
    s.close()
    t.join(5)
    assert not t.is_alive()
    assert errors == []
    if view == "chunks":
        assert [c.choices[0].delta.get("content") for c in got] == ["", "first "]
    else:
        assert got == (["first "] if view == "text" else [{"type": "answer", "delta": "first "}])


def test_read_error_without_close_still_raises():
    class Broken:
        result = None

        def __iter__(self):
            return self

        def __next__(self):
            raise ValueError("boom")

        def close(self):
            pass

    class OneStream:
        def stream(self, messages, **kw):
            return Broken()

    s = run_chat("hi", llm=OneStream(), runner=FakeRunner(), model="m1", system_prompt=SYSTEM,
                 stream=True)  # fmt: skip
    with pytest.raises(ValueError, match="boom"):
        list(s)


@pytest.mark.parametrize("view", ["text", "events"])
def test_reading_the_stream_from_inside_its_run_raises_not_hangs(mock_llm, llm, view):
    mock_llm.enqueue(
        {"sse": sse_chunks(tool_calls=[{"id": "c1", "name": "browse_documents", "arguments": {}}])},
        {"sse": sse_chunks("done")},
    )
    holder: dict = {}
    seen: list[BaseException] = []

    def tool(_args):
        try:
            if view == "text":
                next(holder["stream"])
            else:
                next(iter(holder["stream"].events))
        except GlosaError as exc:
            seen.append(exc)
            raise
        return "unreachable"

    s = chat(llm, FakeRunner(outputs={"browse_documents": tool}), stream=True, show_process=False)
    holder["stream"] = s
    result = threading.Thread(
        target=lambda: holder.setdefault("out", list(s) if view == "text" else list(s.events)),
        daemon=True,
    )
    result.start()
    result.join(5)
    assert not result.is_alive(), "re-entering the stream deadlocked"
    assert [e.code for e in seen] == ["STREAM_REENTRY"]
    # The tool failure reached the model as an error result; the run finished.
    sent = bodies(mock_llm)[1]["messages"][-1]
    assert sent["role"] == "tool" and json.loads(sent["content"])["errorCode"] == "INTERNAL_ERROR"
    out = holder["out"]
    assert (out == ["done"]) if view == "text" else (out[-1]["type"] == "done")


def test_abandoned_stream_is_closed_on_collection(mock_llm, llm):
    finished = threading.Event()

    def pieces():
        try:
            for i in range(2000):
                yield content_chunk(f"w{i} ")
        finally:
            finished.set()

    mock_llm.enqueue(lambda req: {"sse": pieces(), "chunk_delay": 0.005})
    s = chat(llm, FakeRunner(), stream=True, show_process=False)
    next(s)
    del s  # refcounting closes the generators, which close the response
    assert finished.wait(5)
    time.sleep(0.05)
    assert len(mock_llm.requests) == 1


# --------------------------------------------------------------------------- failures


@pytest.mark.parametrize("reason", CUT_SHORT)
def test_cut_short_stream_raises_after_the_text(mock_llm, llm, reason):
    mock_llm.enqueue({"sse": sse_chunks("partial ", "answer", finish_reason=reason)})
    s = chat(llm, FakeRunner(), stream=True, show_process=False)
    got: list[str] = []
    with pytest.raises(GlosaError) as info:
        for piece in s:
            got.append(piece)
    assert got == ["partial ", "answer"]
    err = info.value
    assert err.code == "CUT_SHORT"
    assert err.partial_answer == "partial answer"
    assert err.usage["total_tokens"] == 15
    assert len(err.usage["request_usage_entries"]) == 1


def test_cut_short_events_end_without_done(mock_llm, llm):
    mock_llm.enqueue({"sse": sse_chunks("trunc", finish_reason="length")})
    s = chat(llm, FakeRunner(), stream=True)
    got = []
    with pytest.raises(GlosaError) as info:
        for ev in s.events:
            got.append(ev)
    assert got == [{"type": "answer", "delta": "trunc"}]
    assert info.value.partial_answer == "trunc"


def test_stream_llm_error_mid_run_carries_usage(mock_llm, llm):
    mock_llm.enqueue(
        {"sse": sse_chunks(tool_calls=[{"id": "c1", "name": "browse_documents", "arguments": {}}])},
        {"sse": [content_chunk("half an ans")], "done": False},  # no finish_reason, no [DONE]
    )
    s = chat(llm, FakeRunner(), stream=True)
    got = []
    with pytest.raises(LLMError) as info:
        for ev in s.events:
            got.append(ev)
    assert got[-1] == {"type": "answer", "delta": "half an ans"}
    assert info.value.usage["total_tokens"] == 15
    assert len(info.value.usage["request_usage_entries"]) == 1


def test_stream_http_error_carries_usage(mock_llm, llm):
    mock_llm.enqueue({"status": 403, "json": {"error": {"message": "forbidden"}}})
    s = chat(llm, FakeRunner(), stream=True)
    with pytest.raises(LLMError) as info:
        list(s)
    assert info.value.status_code == 403
    assert info.value.usage["total_tokens"] == 0


def test_stream_max_turns(mock_llm, llm):
    mock_llm.default = lambda req: {
        "sse": sse_chunks(
            "step ", tool_calls=[{"id": "c1", "name": "browse_documents", "arguments": {}}]
        )
    }
    s = chat(llm, FakeRunner(), stream=True, show_process=False, max_turns=2)
    got = []
    with pytest.raises(GlosaError) as info:
        for piece in s:
            got.append(piece)
    assert got == ["step ", "step "]
    assert info.value.code == "MAX_TURNS"
    assert info.value.partial_answer == "step \n\nstep "
    assert info.value.usage["total_tokens"] == 30
    assert len(mock_llm.requests) == 2


# --------------------------------------------------------------------------- chat_completions chunks


def test_chunk_stream_shapes(mock_llm, llm):
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                "Let me check. ",
                reasoning=["hidden"],
                tool_calls=[{"id": "c1", "name": "get_page_content", "arguments": PAGE_ARGS}],
            )
        },
        {"sse": sse_chunks("Answer ", "here.")},
    )
    cs = chat(
        llm,
        FakeRunner(outputs={"get_page_content": PAGE_OUT}),
        stream=True,
        protocol="chat_completions",
    )
    assert isinstance(cs, ChunkStream)
    chunks = list(cs)
    first, *middle, finish, last = chunks
    assert first.choices[0].delta == {"role": "assistant", "content": ""}
    assert first.choices[0].finish_reason is None
    assert [c.choices[0].delta.content for c in middle] == ["Let me check. ", "Answer ", "here."]
    assert finish.choices[0].delta == {} and finish.choices[0].finish_reason == "stop"
    assert finish.choices[0].delta.content is None
    assert last.choices == []
    assert last.usage.total_tokens == 30
    assert len(last.usage.request_usage_entries) == 2
    assert [m.role for m in last.messages] == ["assistant", "tool", "assistant"]
    assert last.messages[0].reasoning_content == "hidden"
    assert last.messages[0].model == "m1"
    assert last.messages[1].content == PAGE_OUT
    assert last.messages[2] == {"role": "assistant", "content": "Answer here.", "model": "m1"}
    ids = {c.id for c in chunks}
    assert len(ids) == 1 and next(iter(ids)).startswith("chatcmpl-")
    assert all(c.object == "chat.completion.chunk" and c.model == "m1" for c in chunks)
    assert len({c.created for c in chunks}) == 1
    assert middle[0].usage is None
    assert json.loads(json.dumps(last)) == last


def test_chunk_stream_is_lazy_and_closable(mock_llm, llm):
    mock_llm.enqueue({"sse": sse_chunks("a", "b", "c")})
    cs = chat(llm, FakeRunner(), stream=True, protocol="chat_completions")
    time.sleep(0.05)
    assert mock_llm.requests == []
    assert next(cs).choices[0].delta.role == "assistant"
    assert mock_llm.requests == []  # the opening chunk needs no request
    assert next(cs).choices[0].delta.content == "a"
    assert len(mock_llm.requests) == 1
    cs.close()
    cs.close()
    assert list(cs) == []


def test_chunk_stream_reports_cut_short(mock_llm, llm):
    mock_llm.enqueue({"sse": sse_chunks("trunc", finish_reason="content_filter")})
    chunks = list(chat(llm, FakeRunner(), stream=True, protocol="chat_completions"))
    assert chunks[-2].choices[0].finish_reason == "content_filter"
    assert chunks[-1].messages[-1].content == "trunc"


def test_chunk_stream_followup(mock_llm, llm):
    mock_llm.enqueue(
        {
            "sse": sse_chunks(
                reasoning=["r1"],
                tool_calls=[{"id": "c1", "name": "browse_documents", "arguments": {}}],
            )
        },
        {"sse": sse_chunks("A1")},
        {"sse": sse_chunks("A2")},
    )
    last = list(chat(llm, FakeRunner(), "Q1", stream=True, protocol="chat_completions"))[-1]
    history = [{"role": "user", "content": "Q1"}, *last.messages, {"role": "user", "content": "Q2"}]
    assert "".join(chat(llm, FakeRunner(), history, stream=True, show_process=False)) == "A2"
    sent = bodies(mock_llm)[2]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert sent[2]["reasoning_content"] == "r1"
    assert all("model" not in m for m in sent)


# --------------------------------------------------------------------------- weave (pure)


def _events(*evs):
    return iter(list(evs))


OPTS = {"thinking": True, "tool_call": True, "tool_result": True, "max_chars": 200}


def test_weave_standalone_results_when_call_lines_hidden():
    evs = _events(
        {"type": "answer", "delta": "Looking."},
        {"type": "tool_call", "call_id": "a", "name": "t1", "arguments": {"x": 1}},
        {"type": "tool_result", "call_id": "a", "name": "t1", "output": "r1"},
        {"type": "tool_call", "call_id": "b", "name": "t2", "arguments": "raw"},
        {"type": "tool_result", "call_id": "b", "name": "t2", "output": "r2"},
        {"type": "answer", "delta": "Done."},
    )
    text = "".join(weave(evs, {**OPTS, "tool_call": False}))
    assert text == 'Looking.\n\n[tool_result] t1 {"x": 1}: r1\n[tool_result] t2 raw: r2\n\nDone.'


def test_weave_nested_results_and_hidden_results():
    evs = [
        {"type": "tool_call", "call_id": "a", "name": "t1", "arguments": {}},
        {"type": "tool_result", "call_id": "a", "name": "t1", "output": "  many   spaces\nhere "},
        {"type": "tool_call", "call_id": "b", "name": "t2", "arguments": ""},
        {"type": "tool_result", "call_id": "b", "name": "t2", "output": "r2"},
        {"type": "done", "usage": {}, "finish_reason": "stop", "messages": []},
    ]
    assert "".join(weave(iter(evs), OPTS)) == (
        "[tool_call] t1 {}\n[tool_result] t1: many spaces here\n\n[tool_call] t2\n[tool_result] t2: r2"
    )
    assert (
        "".join(weave(iter(evs), {**OPTS, "tool_result": False}))
        == "[tool_call] t1 {}\n\n[tool_call] t2"
    )
    assert "".join(weave(iter(evs), None)) == ""


def test_weave_thinking_sections():
    evs = [
        {"type": "thinking", "delta": "a"},
        {"type": "thinking", "delta": "b"},
        {"type": "answer", "delta": "X"},
        {"type": "thinking", "delta": "c"},
        {"type": "answer", "delta": "Y"},
    ]
    assert "".join(weave(iter(evs), OPTS)) == "[thinking] ab\n\nX\n\n[thinking] c\n\nY"
    # Hidden thinking does not break the answer section (as in pageindex).
    assert "".join(weave(iter(evs), {**OPTS, "thinking": False})) == "XY"


def test_weave_closes_its_source():
    closed = []

    def source():
        try:
            yield {"type": "answer", "delta": "a"}
            yield {"type": "answer", "delta": "b"}
        finally:
            closed.append(True)

    w = weave(source(), None)
    assert next(w) == "a"
    w.close()
    assert closed == [True]
