"""A tiny scriptable OpenAI-compatible server for tests (stdlib only).

Usage::

    srv = MockLLM().start()
    srv.enqueue(chat_response("hello"))              # next request gets this
    srv.enqueue({"status": 429, "headers": {"retry-after": "0.01"}, "json": {"error": "slow"}})
    srv.enqueue({"sse": sse_chunks("he", "llo")})     # streamed reply
    srv.default = lambda req: chat_response("x")     # used when the queue is empty
    ... use srv.base_url (".../v1") ...
    srv.requests  # [{"path", "headers", "json"}...]
    srv.stop()

A scripted entry is a dict with one of these shapes:
    {"status": int=200, "headers": {...}, "json": obj}          JSON reply
    {"status": int=200, "headers": {...}, "sse": [chunk|str]}   SSE reply ([DONE] appended
                                                                 unless "done": False)
    {"raw": bytes, "content_type": str, "status": int}          raw body
    {"close": True}                                             drop the connection
    {"delay": float, ...}                                       sleep first
or a callable ``f(request_dict) -> entry``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Entry = dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]


def chat_response(
    content: str | None = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    reasoning: str | None = None,
    model: str = "mock-model",
) -> dict[str, Any]:
    """A non-streaming chat.completion reply entry."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": tc.get("id", f"call_{i}"),
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": tc["arguments"] if isinstance(tc.get("arguments"), str) else json.dumps(tc.get("arguments", {})),
                },
            }
            for i, tc in enumerate(tool_calls)
        ]
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    body = {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop"),
            }
        ],
        "usage": usage
        if usage is not None
        else {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return {"status": 200, "json": body}


def sse_chunks(
    *pieces: str,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: list[str] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    model: str = "mock-model",
) -> list[dict[str, Any]]:
    """Build chat.completion.chunk dicts: reasoning deltas, content deltas, tool-call deltas,
    a finish chunk and a usage chunk (choices=[])."""

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    out = [chunk({"role": "assistant", "content": ""})]
    for r in reasoning or []:
        out.append(chunk({"reasoning_content": r}))
    for p in pieces:
        out.append(chunk({"content": p}))
    for i, tc in enumerate(tool_calls or []):
        args = tc["arguments"] if isinstance(tc.get("arguments"), str) else json.dumps(tc.get("arguments", {}))
        half = len(args) // 2
        out.append(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": tc.get("id", f"call_{i}"),
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": args[:half]},
                        }
                    ]
                }
            )
        )
        out.append(chunk({"tool_calls": [{"index": i, "function": {"arguments": args[half:]}}]}))
    out.append(chunk({}, finish_reason or ("tool_calls" if tool_calls else "stop")))
    out.append(
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )
    return out


# --------------------------------------------------------------------------- plausible replies

_PAGE_BLOCK = re.compile(r"<physical_index_(\d+)>\n(.*?)\n<physical_index_\1>", re.S)
_PAGE_TAG = re.compile(r"<physical_index_(\d+)>")


def _first_line(text: str) -> str:
    for line in text.splitlines():
        line = " ".join(line.split())
        if len(line) >= 3:
            return line[:80]
    return ""


def _heading_list(prompt: str) -> str:
    """One heading per page block in a standard-mode prompt: the page's first line."""
    out = []
    for number, body in _PAGE_BLOCK.findall(prompt):
        title = _first_line(body)
        if title:
            out.append({"structure": number, "title": title, "physical_index": f"<physical_index_{number}>"})
    return json.dumps(out)


def plausible_text(prompt: str) -> str:
    """A plausible model reply for any glosa indexing prompt (no tools involved).

    Summaries get ``{"summary"}`` (plus ``"title"`` when asked), the description
    a sentence, expand ``{"subsections": []}``, and the standard-mode prompts
    answers that make every page with text a section of its own.
    """
    if '"subsections"' in prompt:
        return json.dumps({"subsections": []})
    if "one-sentence description" in prompt:
        return "A document used to test glosa."
    if "concise description" in prompt:
        reply = {"summary": "This part of the document is summarized here."}
        if '"title"' in prompt:
            reply = {"title": "Several short sections", **reply}
        return json.dumps(reply)
    if "detect if there is a table of contents" in prompt:
        return json.dumps({"thinking": "", "toc_detected": "no"})
    if "detect if there are page numbers/indices" in prompt:
        return json.dumps({"thinking": "", "page_index_given_in_toc": "no"})
    if "check if the cleaned table of contents is complete" in prompt:
        return json.dumps({"thinking": "", "completed": "yes"})
    if "transform the whole table of contents" in prompt:
        return json.dumps({"table_of_contents": []})
    if "Please continue the table of contents JSON" in prompt:
        return "]}"
    if "add the physical_index to the table of contents" in prompt:
        return "[]"
    if "check if the title that is described in the structure is started" in prompt:
        return "[]"
    if "generate the tree structure of the document" in prompt or (
        "continue the tree structure from the previous part" in prompt
    ):
        return _heading_list(prompt)
    if "check if the given section appears or starts" in prompt:
        return json.dumps({"thinking": "", "answer": "yes"})
    if "check if the current section starts in the beginning" in prompt:
        return json.dumps({"thinking": "", "start_begin": "yes"})
    if "find the physical index of the start page" in prompt:
        tag = _PAGE_TAG.search(prompt)
        return json.dumps({"thinking": "", "physical_index": tag.group(0) if tag else None})
    return "OK"


def plausible_reply(req: dict[str, Any]) -> dict[str, Any]:
    """A ``MockLLM.default`` handler answering every indexing prompt plausibly."""
    messages = (req.get("json") or {}).get("messages") or [{}]
    content = messages[-1].get("content")
    prompt = content if isinstance(content, str) else json.dumps(content)
    return chat_response(plausible_text(prompt))


class _Handler(BaseHTTPRequestHandler):
    server: _Server  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # silence
        pass

    def do_GET(self) -> None:
        self._reply({"status": 404, "json": {"error": {"message": "not found"}}})

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            body = None
        req = {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "json": body}
        srv = self.server.owner
        with srv.lock:
            srv.requests.append(req)
            entry: Entry | None = srv.queue.popleft() if srv.queue else None
        if entry is None:
            entry = srv.default
        if entry is None:
            entry = {"status": 500, "json": {"error": {"message": "mock: no scripted response"}}}
        if callable(entry):
            entry = entry(req)
        self._reply(entry)

    def _reply(self, entry: dict[str, Any]) -> None:
        if entry.get("delay"):
            time.sleep(float(entry["delay"]))
        if entry.get("close"):
            self.close_connection = True
            try:
                self.connection.shutdown(2)
            except OSError:
                pass
            return
        status = int(entry.get("status", 200))
        headers = dict(entry.get("headers") or {})
        if "sse" in entry:
            self.send_response(status)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.send_header("connection", "close")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.close_connection = True
            try:
                for item in entry["sse"]:
                    line = item if isinstance(item, str) else "data: " + json.dumps(item) + "\n\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                    if entry.get("chunk_delay"):
                        time.sleep(float(entry["chunk_delay"]))
                if entry.get("done", True):
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        if "raw" in entry:
            data = entry["raw"] if isinstance(entry["raw"], bytes) else str(entry["raw"]).encode("utf-8")
            ctype = entry.get("content_type", "application/octet-stream")
        else:
            data = json.dumps(entry.get("json", {})).encode("utf-8")
            ctype = "application/json"
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128  # with the default of 5, Windows refuses some of many calls at once
    owner: MockLLM

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        if isinstance(sys.exc_info()[1], ConnectionError):
            return  # the client hung up (a test closed its connection): not news
        super().handle_error(request, client_address)


class MockLLM:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queue: deque[Entry] = deque()
        self.requests: list[dict[str, Any]] = []
        self.default: Entry | None = None
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> MockLLM:
        self._server = _Server(("127.0.0.1", 0), _Handler)
        self._server.owner = self
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def port(self) -> int:
        assert self._server is not None
        return self._server.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def backend(self, **extra: Any) -> dict[str, Any]:
        return {"base_url": self.base_url, "api_key": "sk-test-SECRET", **extra}

    def enqueue(self, *entries: Entry) -> None:
        with self.lock:
            self.queue.extend(entries)

    def reset(self) -> None:
        with self.lock:
            self.queue.clear()
            self.requests.clear()
            self.default = None

    def __enter__(self) -> MockLLM:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
