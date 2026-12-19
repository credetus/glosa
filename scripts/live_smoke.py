"""End-to-end smoke test of glosa against a real OpenAI-compatible server.

Run it with the server settings in the environment, for example::

    uv run --env-file .env python scripts/live_smoke.py [--flash-pdf PATH] [--standard-pdf PATH]

It reads ONLY these variables (through glosa's own fallbacks):
``OPENAI_BASE_URL``, ``OPENAI_API_KEY``, ``OPENAI_INDEX_MODEL`` and
``OPENAI_CHAT_MODEL``. It never prints or logs their values, the model's
answers or document text: only pass/fail per step, token usage and timings.
On a failure it prints the exception type and HTTP status, nothing more.

Steps, in a temporary library that is deleted at the end:

1. index deepseek-r1.pdf in flash mode;
2. index a small PDF (bitcoin.pdf) in standard mode;
3. ``md_to_tree`` with node summaries and a description;
4. ``chat`` with citations, resolved to document ids;
5. a streamed chat, read through ``.events``;
6. ``protocol="chat_completions"`` with a follow-up turn;
7. ``agent_tools()`` / ``as_openai_tools()`` in a plain tool loop.

Exit status: 0 when every step passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _corpus_dirs(root: Path) -> list[Path]:
    """Folders searched for corpus PDFs: ``.cache/corpus``, any folders listed in
    ``GLOSA_CORPUS_DIRS`` (os.pathsep-separated), and the folders of the local
    sources recorded in ``tests/golden/corpus.json`` (not shipped in the sdist)."""
    dirs = [root / ".cache" / "corpus"]
    dirs += [Path(d) for d in os.environ.get("GLOSA_CORPUS_DIRS", "").split(os.pathsep) if d]
    manifest = root / "tests" / "golden" / "corpus.json"
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8")).get("documents", [])
    except (OSError, ValueError, AttributeError):
        entries = []
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            folder = Path(entry["path"]).parent
            if folder not in dirs:
                dirs.append(folder)
    return dirs


CORPUS = _corpus_dirs(ROOT)
ENV_NAMES = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_INDEX_MODEL", "OPENAI_CHAT_MODEL")

MARKDOWN = """# Field notes

A short field guide used to test heading trees.

## Birds

Robins sing at dawn. Crows are clever and use tools to reach food.

### Migration

Many birds fly south in autumn, guided by the stars and the magnetic field.

## Trees

Oaks live for centuries. Birches have white bark and grow fast after fires.
"""


def _find(name: str) -> Path | None:
    for folder in CORPUS:
        if (folder / name).is_file():
            return folder / name
    return None


def _tokens(usage: Any) -> str:
    if not isinstance(usage, dict):
        return "-"
    return f"{usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}={usage.get('total_tokens', 0)}"


class Runner:
    def __init__(self) -> None:
        self.results: list[tuple[str, bool, float, str]] = []

    def step(self, name: str, fn: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        try:
            usage = fn()
        except Exception as exc:  # report the type and status only: no message text
            elapsed = time.perf_counter() - start
            status = getattr(exc, "status_code", None)
            detail = type(exc).__name__ + (f" (HTTP {status})" if status else "")
            if isinstance(exc, AssertionError):  # our own fixed check labels, never server text
                detail += f": {exc}"
            self.results.append((name, False, elapsed, detail))
            print(f"FAIL  {name:<34} {elapsed:7.1f}s  {detail}", flush=True)
            return None
        elapsed = time.perf_counter() - start
        self.results.append((name, True, elapsed, _tokens(usage)))
        print(f"PASS  {name:<34} {elapsed:7.1f}s  tokens {_tokens(usage)}", flush=True)
        return usage


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise AssertionError(what)


def main() -> int:
    parser = argparse.ArgumentParser(description="glosa live smoke test")
    parser.add_argument("--flash-pdf", type=Path, default=None)
    parser.add_argument("--standard-pdf", type=Path, default=None)
    opts = parser.parse_args()

    missing = [n for n in ("OPENAI_INDEX_MODEL",) if not os.environ.get(n)]
    if missing:
        print("missing environment variables: " + ", ".join(missing))
        return 1
    print("environment: " + ", ".join(f"{n}={'set' if os.environ.get(n) else 'unset'}" for n in ENV_NAMES))

    flash_pdf = opts.flash_pdf or _find("deepseek-r1.pdf")
    standard_pdf = opts.standard_pdf or _find("bitcoin.pdf")
    if flash_pdf is None or standard_pdf is None:
        print("corpus PDFs not found: pass --flash-pdf and --standard-pdf")
        return 1

    import glosa
    from glosa.config import Backend
    from glosa.llm.http import LLMClient
    from glosa.llm.usage import Usage

    warnings.simplefilter("ignore")
    run = Runner()
    state: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="glosa-live-") as tmp:
        client = glosa.GlosaClient(index={"storage_path": str(Path(tmp) / "library")})

        def flash() -> Any:
            result = client.submit_document(flash_pdf)
            state["flash"] = result["doc_id"]
            doc = client.get_document(result["doc_id"])
            tree = client.get_document_structure(result["doc_id"])
            nodes = list(glosa.utils.iter_nodes(tree))
            _check(doc["mode"] == "flash" and len(nodes) >= 5, "flash tree")
            _check(sum(1 for n in nodes if n.get("summary")) >= len(nodes) * 0.9, "flash summaries")
            _check(bool(doc["description"]), "flash description")
            return result["usage"]

        def standard() -> Any:
            result = client.submit_document(standard_pdf, mode="standard")
            state["standard"] = result["doc_id"]
            tree = client.get_document_structure(result["doc_id"])
            _check(len(list(glosa.utils.iter_nodes(tree))) >= 2, "standard tree")
            _check(client.get_document(result["doc_id"])["mode"] == "standard", "standard mode")
            return result["usage"]

        def markdown() -> Any:
            path = Path(tmp) / "notes.md"
            path.write_text(MARKDOWN, encoding="utf-8")
            usage = Usage()
            result = glosa.md_to_tree(
                path,
                if_add_node_summary="yes",
                summary_token_threshold=1,
                if_add_doc_description="yes",
                if_add_node_text="yes",
                usage=usage,
            )
            nodes = list(glosa.utils.iter_nodes(result["structure"]))
            _check(len(nodes) == 4, "markdown headings")
            _check(all(n.get("summary") or n.get("prefix_summary") for n in nodes), "markdown summaries")
            _check(bool(result.get("doc_description")), "markdown description")
            return usage.to_dict()

        def chat_citations() -> Any:
            answer = client.chat(
                "What training stages does the paper describe? Cite the pages.",
                doc_id=state["flash"],
                citations=True,
                protocol="chat_completions",
            )
            text = answer.choices[0].message.content
            _check(bool(text), "answer text")
            cited = client.get_citations(text, doc_id=state["flash"])
            _check(len(cited) > 0, "citations present")
            _check(all(c["doc_id"] == state["flash"] for c in cited), "citations resolve to the document")
            resolved = client.resolve_citations(text)
            _check(len(resolved["citations"]) == len(cited), "resolved citations")
            return answer["usage"]

        def stream_events() -> Any:
            stream = client.chat(
                "In one sentence, what is the main contribution?", doc_id=state["flash"], stream=True
            )
            events = list(stream.events)
            kinds = {e["type"] for e in events}
            _check("done" in kinds, "done event")
            _check(any(e["type"] == "answer" and e["delta"] for e in events), "answer deltas")
            return events[-1].get("usage")

        def follow_up() -> Any:
            history: list[dict[str, Any]] = [
                {"role": "user", "content": "Which consensus mechanism does the paper propose?"}
            ]
            first = client.chat(history, doc_id=state["standard"], protocol="chat_completions")
            _check(bool(first.choices[0].message.content), "first turn")
            history += first["messages"]
            history.append({"role": "user", "content": "And what does it protect against?"})
            chunks = list(
                client.chat(history, doc_id=state["standard"], protocol="chat_completions", stream=True)
            )
            text = "".join(
                c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices")
            )
            _check(bool(text), "follow-up text")
            last = chunks[-1]
            _check(last["messages"][-1]["role"] == "assistant", "follow-up history")
            usage = dict(first["usage"])
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[key] = usage.get(key, 0) + (last.get("usage") or {}).get(key, 0)
            return usage

        def tool_loop() -> Any:
            functions = {f.__name__: f for f in client.agent_tools()}
            tools = client.as_openai_tools()
            llm = LLMClient(Backend.from_value(None), lane="chat")
            usage = Usage()
            model = client.chat_model or client.index_model
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": client.agent_instructions()},
                {"role": "user", "content": client.document_context(state["standard"])},
                {"role": "user", "content": "How many pages does the bitcoin paper have, and what is its title?"},
            ]
            calls = 0
            try:
                for _ in range(8):
                    reply = llm.complete(messages, model=model, tools=tools, usage=usage)
                    if not reply.tool_calls:
                        break
                    messages.append(reply.message)
                    for call in reply.tool_calls:
                        calls += 1
                        fn = functions.get(call["function"]["name"])
                        try:
                            args = json.loads(call["function"]["arguments"] or "{}")
                        except ValueError:
                            args = {}
                        output = fn(**args) if fn and isinstance(args, dict) else '{"error": "unknown tool"}'
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            finally:
                llm.close()
            _check(calls > 0, "the model used a tool")
            _check(bool(reply.content), "final answer")
            return usage.to_dict()

        run.step("index flash (deepseek-r1)", flash)
        run.step("index standard (small PDF)", standard)
        run.step("md_to_tree with summaries", markdown)
        if "flash" in state:
            run.step("chat with citations", chat_citations)
            run.step("chat stream .events", stream_events)
        if "standard" in state:
            run.step("chat_completions + follow-up", follow_up)
            run.step("agent_tools plain tool loop", tool_loop)
        client.close()

    passed = sum(1 for r in run.results if r[1])
    total_time = sum(r[2] for r in run.results)
    print(f"\n{passed}/{len(run.results)} steps passed in {total_time:.1f}s")
    return 0 if passed == len(run.results) and len(run.results) == 7 else 1


if __name__ == "__main__":
    sys.exit(main())
