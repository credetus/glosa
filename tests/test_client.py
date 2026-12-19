"""End-to-end tests of GlosaClient against the mock OpenAI-compatible server.

Real PDFs from the local corpus are indexed (flash and standard mode) with a
mock model that answers every indexing prompt plausibly
(``mock_llm.plausible_reply``); chat runs are scripted reply by reply. Tests
that need a corpus PDF skip when it is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import glosa
from conftest import find_corpus_pdf
from glosa import GlosaClient
from glosa.errors import ConfigError, GlosaError, InvalidInputError, NotFoundError
from glosa.tree import iter_nodes, iter_with_depth
from mock_llm import MockLLM, chat_response, plausible_reply, sse_chunks

GOLDEN = Path(__file__).resolve().parent / "golden"
READ_TOOLS = ["browse_documents", "get_document", "get_document_structure", "get_page_content"]


def _corpus(name: str) -> Path:
    path = find_corpus_pdf(name)
    if path is None:
        pytest.skip(f"{name} is not available locally")
    return path


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def server() -> Iterator[MockLLM]:
    srv = MockLLM().start()
    srv.default = plausible_reply
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def srv(server: MockLLM) -> MockLLM:
    server.reset()
    server.default = plausible_reply
    return server


@pytest.fixture(scope="module")
def client(server: MockLLM, tmp_path_factory: pytest.TempPathFactory) -> Iterator[GlosaClient]:
    root = tmp_path_factory.mktemp("library")
    with GlosaClient(
        index={"model": "index-model", "backend": server.backend(), "storage_path": str(root)},
        chat={"model": "chat-model", "backend": {"headers": {"x-purpose": "query"}}},
        instructions="Always answer in English.",
    ) as c:
        yield c


@pytest.fixture(scope="module")
def v3(client: GlosaClient) -> dict[str, Any]:
    path = _corpus("deepseek-v3.pdf")
    return client.submit_document(path, metadata={"title": "DeepSeek-V3", "year": 2024})


@pytest.fixture(scope="module")
def btc(client: GlosaClient) -> dict[str, Any]:
    path = _corpus("bitcoin.pdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return client.submit_document(path, mode="standard")


def _system(req: dict[str, Any]) -> str:
    messages = req["json"]["messages"]
    assert messages[0]["role"] == "system"
    return messages[0]["content"]


def _tool_names(req: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in req["json"].get("tools") or []]


# --------------------------------------------------------------------------- indexing


def test_submit_flash_stores_the_flash_page_texts(client: GlosaClient, v3: dict) -> None:
    assert set(v3) == {"doc_id", "name", "usage"}
    assert v3["name"] == "deepseek-v3.pdf"
    assert v3["doc_id"].startswith("gl-") and len(v3["doc_id"]) == 35
    assert v3["usage"]["total_tokens"] > 0 and "prompt_tokens_details" in v3["usage"]
    doc = client.get_document(v3["doc_id"])
    assert set(doc) == {
        "id", "name", "description", "created_at", "page_count", "mode", "toc_source", "metadata",
    }
    assert doc["mode"] == "flash" and doc["toc_source"] == "bookmarks" and doc["page_count"] == 53
    assert doc["metadata"] == {"title": "DeepSeek-V3", "year": 2024}
    assert doc["description"] == "A document used to test glosa."
    assert doc["created_at"].endswith("Z")
    pages = client.get_page_content(v3["doc_id"], (1, 53))
    assert [p["page"] for p in pages] == list(range(1, 54))
    # One text source: the stored pages are exactly flash's page_texts (golden
    # hashes; the goldens are not shipped in the sdist).
    golden_path = GOLDEN / "deepseek-v3.toc.json"
    if golden_path.is_file():
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        digests = [hashlib.sha256(p["text"].encode("utf-8", "surrogatepass")).hexdigest() for p in pages]
        assert digests == golden["page_text_sha256"]


def test_flash_tree_is_well_formed(client: GlosaClient, v3: dict) -> None:
    tree = client.get_document_structure(v3["doc_id"])
    nodes = list(iter_nodes(tree))
    assert len(nodes) > 20
    assert [n["node_id"] for n in nodes] == [str(i).zfill(4) for i in range(len(nodes))]
    for node in nodes:
        assert list(node)[:4] == ["title", "node_id", "start_index", "end_index"]
        assert 1 <= node["start_index"] <= node["end_index"] <= 53
        assert node["summary"] and "text" not in node and node["title"]
        for child in node.get("nodes") or ():
            assert node["start_index"] <= child["start_index"]
            assert child["end_index"] <= node["end_index"]
    # Bookmarks drive the frame; titles are clean.
    titles = [n["title"] for n in nodes]
    assert any("Introduction" in t for t in titles)
    assert all(t == " ".join(t.split()) and len(t) <= 310 for t in titles)


def test_submit_flash_r1(client: GlosaClient, srv: MockLLM) -> None:
    path = _corpus("deepseek-r1.pdf")
    result = client.submit_document(path)
    assert result["name"] == "deepseek-r1.pdf"
    doc = client.get_document(result["doc_id"])
    assert doc["page_count"] == 86 and doc["toc_source"] in ("bookmarks", "hybrid", "detected")
    assert doc["metadata"] is None
    prompts = [r["json"]["messages"][-1]["content"] for r in srv.requests]
    assert prompts and all(r["json"]["model"] == "index-model" for r in srv.requests)
    assert any("concise description" in p for p in prompts)
    assert sum("one-sentence description" in p for p in prompts) == 1
    # Indexing requests carry the index backend's settings, never the chat ones.
    assert all("x-purpose" not in r["headers"] for r in srv.requests)
    assert all(r["headers"]["authorization"] == "Bearer sk-test-SECRET" for r in srv.requests)
    assert client.delete_document(result["doc_id"]) is True


def test_submit_standard(client: GlosaClient, btc: dict) -> None:
    doc = client.get_document(btc["doc_id"])
    assert doc["mode"] == "standard" and doc["toc_source"] is None and doc["page_count"] == 9
    tree = client.get_document_structure(btc["doc_id"])
    nodes = list(iter_nodes(tree))
    assert nodes and all(n["summary"] for n in nodes)
    assert nodes[0]["start_index"] == 1
    assert max(n["end_index"] for n in nodes) == 9
    text = client.get_page_content(btc["doc_id"], 1)[0]["text"]
    assert "Bitcoin" in text and "\r" not in text


@pytest.mark.filterwarnings("ignore:Document .* was stored as")
def test_concurrent_submits_get_unique_names(server: MockLLM, tmp_path: Path) -> None:
    path = _corpus("bitcoin.pdf")
    server.default = plausible_reply
    c = GlosaClient(index={"model": "m", "backend": server.backend(), "storage_path": str(tmp_path)})
    results: list[dict] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(c.submit_document(path))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not errors
    assert sorted(r["name"] for r in results) == ["bitcoin.pdf", "bitcoin_1.pdf"]
    listing = c.list_documents()
    assert listing["total"] == 2
    trees = [c.get_document_structure(r["doc_id"]) for r in results]
    assert trees[0] == trees[1]  # same document, same mock answers: same tree
    c.close()


def test_renamed_document_warns(server: MockLLM, tmp_path: Path) -> None:
    source = _corpus("bitcoin.pdf")
    odd = tmp_path / "bit  coin.pdf"  # the stored name collapses the spaces
    odd.write_bytes(source.read_bytes())
    server.default = plausible_reply
    c = GlosaClient(
        index={"model": "m", "backend": server.backend(), "storage_path": str(tmp_path / "s"), "optimize": "off"}
    )
    with pytest.warns(UserWarning, match='"bit  coin.pdf" was stored as "bit coin.pdf"'):
        result = c.submit_document(odd)
    assert result["name"] == "bit coin.pdf"
    assert c.get_document_id("bit coin.pdf") == result["doc_id"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # same name as the file: no warning
        again = c.submit_document(source)
    assert again["name"] == "bitcoin.pdf"


# --------------------------------------------------------------------------- library reads


def test_list_documents(client: GlosaClient, v3: dict, btc: dict) -> None:
    listing = client.list_documents()
    assert set(listing) == {"documents", "total", "limit", "offset"}
    names = [d["name"] for d in listing["documents"]]
    assert names.index("bitcoin.pdf") < names.index("deepseek-v3.pdf")  # newest first
    one = client.list_documents(limit=1, offset=1)
    assert len(one["documents"]) == 1 and one["total"] == listing["total"] and one["offset"] == 1
    assert one["documents"][0]["id"] == listing["documents"][1]["id"]
    named = client.list_documents(name="deepseek-v3.pdf")
    assert [d["id"] for d in named["documents"]] == [v3["doc_id"]] and named["total"] == 1
    with pytest.raises(InvalidInputError):
        client.list_documents(limit=0)
    with pytest.raises(InvalidInputError):
        client.list_documents(offset=-1)


def test_document_lookup(client: GlosaClient, v3: dict) -> None:
    assert client.get_document_id("deepseek-v3.pdf") == v3["doc_id"]
    assert client.get_document_id("some/folder/deepseek-v3.pdf") == v3["doc_id"]
    with pytest.raises(NotFoundError):
        client.get_document_id("nope.pdf")
    with pytest.raises(NotFoundError):
        client.get_document("gl-" + "0" * 32)
    with pytest.raises(InvalidInputError):
        client.get_document("not-an-id")


def test_get_tree_shapes(client: GlosaClient, v3: dict) -> None:
    bare = client.get_tree(v3["doc_id"])
    assert all("summary" not in n and "text" not in n for n in iter_nodes(bare))
    summarized = client.get_tree(v3["doc_id"], node_summary=True)
    assert summarized == client.get_document_structure(v3["doc_id"])
    full = client.get_tree(v3["doc_id"], node_summary=True, include_text=True)
    nodes = list(iter_nodes(full))
    assert all(isinstance(n["text"], str) and n["summary"] for n in nodes)
    assert [k for k in nodes[0] if k != "key_items"][:6] == [
        "title", "node_id", "start_index", "end_index", "summary", "text",
    ]
    # A leaf's own text is its pages, concatenated.
    leaf = next(n for n in nodes if not n.get("nodes"))
    pages = client.get_page_content(v3["doc_id"], (leaf["start_index"], leaf["end_index"]))
    assert leaf["text"] == "".join(p["text"] for p in pages)
    with pytest.raises(NotFoundError):
        client.get_tree("gl-" + "1" * 32, include_text=True)


def test_get_outline(client: GlosaClient, v3: dict) -> None:
    tree = client.get_document_structure(v3["doc_id"])
    text = client.get_outline(v3["doc_id"])
    lines = text.splitlines()
    expected = [
        "    " * depth + " ".join(n["title"].split()) + f" p.{n['start_index']}"
        for n, depth in iter_with_depth(tree)
    ]
    assert lines == expected
    as_json = client.get_outline(v3["doc_id"], format="json")
    assert as_json[0] == {"title": tree[0]["title"], "level": 1, "page": tree[0]["start_index"]}
    flat = client.get_outline(v3["doc_id"], format="json", flat=True)
    assert all(set(h) == {"title", "page"} for h in flat) and len(flat) == len(as_json)
    flat_text = client.get_outline(v3["doc_id"], flat=True)
    assert all(line.startswith("p.") for line in flat_text.splitlines())
    with pytest.raises(InvalidInputError):
        client.get_outline(v3["doc_id"], format="xml")


def test_get_page_content(client: GlosaClient, v3: dict) -> None:
    doc_id = v3["doc_id"]
    assert [p["page"] for p in client.get_page_content(doc_id, "1-3,7")] == [1, 2, 3, 7]
    assert [p["page"] for p in client.get_page_content(doc_id, " 2 - 3 , 5")] == [2, 3, 5]
    assert [p["page"] for p in client.get_page_content(doc_id, 4)] == [4]
    assert [p["page"] for p in client.get_page_content(doc_id, (52, 60))] == [52, 53]
    assert [p["page"] for p in client.get_page_content(doc_id, [9, 8, 8])] == [8, 9]
    assert client.get_page_content(doc_id, "100-200") == []
    for bad in ("", "a", "3-1", "0", "1-1000000000", -1):
        with pytest.raises(InvalidInputError):
            client.get_page_content(doc_id, bad)
    with pytest.raises(NotFoundError):
        client.get_page_content("gl-" + "2" * 32, "1")


def test_delete_document(server: MockLLM, tmp_path: Path) -> None:
    path = _corpus("bitcoin.pdf")
    server.default = plausible_reply
    c = GlosaClient(
        index={"model": "m", "backend": server.backend(), "storage_path": str(tmp_path), "optimize": "merge"}
    )
    doc_id = c.submit_document(path)["doc_id"]
    assert c.delete_document(doc_id) is True
    with pytest.raises(NotFoundError):
        c.get_document(doc_id)
    with pytest.raises(NotFoundError):
        c.delete_document(doc_id)
    assert c.delete_document(doc_id, missing_ok=True) is False
    assert c.list_documents()["total"] == 0


# --------------------------------------------------------------------------- chat


def _tool_turn(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    return chat_response("", tool_calls=[{"id": call_id, "name": name, "arguments": arguments}])


def test_chat_answer_with_tools(client: GlosaClient, srv: MockLLM, v3: dict) -> None:
    srv.enqueue(
        _tool_turn("get_page_content", {"doc_name": "deepseek-v3.pdf", "pages": "1"}),
        chat_response("DeepSeek-V3 is a MoE model."),
    )
    answer = client.chat("What is DeepSeek-V3?", doc_id=v3["doc_id"], instructions="Be brief.")
    assert answer == "DeepSeek-V3 is a MoE model."
    first, second = srv.requests
    system = _system(first)
    assert system.startswith("You are glosa, a document-focused assistant.")
    assert system.index("DOCUMENT DISCOVERY") < system.index("Always answer in English.")
    assert system.index("Always answer in English.") < system.index("Be brief.")
    assert "PageIndex" not in system
    # Targeting first, then the question; read tools only.
    messages = first["json"]["messages"]
    assert messages[1]["role"] == "user" and "deepseek-v3.pdf" in messages[1]["content"]
    assert messages[2] == {"role": "user", "content": "What is DeepSeek-V3?"}
    assert _tool_names(first) == READ_TOOLS
    assert first["json"]["model"] == "chat-model"
    assert first["headers"]["x-purpose"] == "query"  # the chat backend's own headers
    assert first["headers"]["authorization"] == "Bearer sk-test-SECRET"  # inherited key
    tool_message = second["json"]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "call_1"
    envelope = json.loads(tool_message["content"])
    assert envelope["success"] is True and envelope["content"][0]["page"] == 1


def test_chat_scope_hides_other_documents(client: GlosaClient, srv: MockLLM, v3: dict, btc: dict) -> None:
    srv.enqueue(
        _tool_turn("get_document", {"doc_name": "bitcoin.pdf"}),
        chat_response("Not available."),
    )
    client.chat("Tell me about bitcoin.pdf", doc_id=[v3["doc_id"]])
    envelope = json.loads(srv.requests[1]["json"]["messages"][-1]["content"])
    assert envelope["errorCode"] == "NOT_FOUND"
    srv.reset()
    srv.enqueue(chat_response("Library answer."))
    assert client.chat("Hi") == "Library answer."
    assert srv.requests[0]["json"]["messages"][1] == {"role": "user", "content": "Hi"}


def test_chat_doc_id_errors_before_any_call(client: GlosaClient, srv: MockLLM) -> None:
    with pytest.raises(NotFoundError):
        client.chat("x", doc_id="gl-" + "3" * 32)
    with pytest.raises(InvalidInputError):
        client.chat("x", doc_id=[])
    with pytest.raises(InvalidInputError):
        client.chat("x", doc_id="../../etc/passwd")
    assert srv.requests == []


def test_chat_stream_text_and_events(client: GlosaClient, srv: MockLLM, v3: dict) -> None:
    def script() -> None:
        srv.enqueue(
            {"sse": sse_chunks(tool_calls=[{"id": "c1", "name": "get_document", "arguments": {"doc_name": "deepseek-v3.pdf"}}])},
            {"sse": sse_chunks("Trained on ", "H800 GPUs.", reasoning=["thinking..."])},
        )

    script()
    stream = client.chat("Hardware?", doc_id=v3["doc_id"], stream=True)
    assert isinstance(stream, glosa.ChatStream)
    text = "".join(stream)
    assert "[tool_call] get_document" in text and "[tool_result] get_document" in text
    assert text.endswith("Trained on H800 GPUs.") and "[thinking] thinking..." in text
    srv.reset()
    script()
    events = list(client.chat("Hardware?", doc_id=v3["doc_id"], stream=True).events)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "tool_call" and kinds[1] == "tool_result" and kinds[-1] == "done"
    assert events[0]["arguments"] == {"doc_name": "deepseek-v3.pdf"}
    assert "".join(e["delta"] for e in events if e["type"] == "answer") == "Trained on H800 GPUs."
    assert events[-1]["usage"]["total_tokens"] == 30
    srv.reset()
    srv.enqueue({"sse": sse_chunks("only ", "answer")})
    quiet = client.chat("x", stream=True, show_process=False)
    assert "".join(quiet) == "only answer"


def test_chat_completions_protocol_and_follow_up(client: GlosaClient, srv: MockLLM, v3: dict) -> None:
    srv.enqueue(
        _tool_turn("get_document_structure", {"doc_name": "deepseek-v3.pdf"}, "c9"),
        chat_response("GRPO is a policy optimization method."),
    )
    history: list[dict] = [{"role": "user", "content": "What is GRPO?"}]
    response = client.chat(history, doc_id=v3["doc_id"], protocol="chat_completions")
    assert response["object"] == "chat.completion"
    assert response.choices[0].message.content == "GRPO is a policy optimization method."
    assert response["usage"]["total_tokens"] == 30
    roles = [m["role"] for m in response["messages"]]
    assert roles == ["assistant", "tool", "assistant"]
    history += response["messages"]
    history.append({"role": "user", "content": "And PPO?"})
    srv.reset()
    srv.enqueue({"sse": sse_chunks("PPO ", "differs.")})
    chunks = list(client.chat(history, doc_id=v3["doc_id"], protocol="chat_completions", stream=True))
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "PPO differs."
    assert chunks[-1]["choices"] == [] and chunks[-1]["messages"][-1]["content"] == "PPO differs."
    sent = srv.requests[0]["json"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "user", "assistant", "tool", "assistant", "user"]
    assert sent[3]["tool_calls"][0]["id"] == "c9" and "model" not in sent[3]


def test_chat_cut_short_raises_with_partial_answer(client: GlosaClient, srv: MockLLM) -> None:
    srv.enqueue(chat_response("Half an ans", finish_reason="length"))
    with pytest.raises(GlosaError) as info:
        client.chat("x")
    assert info.value.partial_answer == "Half an ans"
    assert info.value.usage["total_tokens"] == 15


def test_citations(client: GlosaClient, srv: MockLLM, v3: dict) -> None:
    cited = 'MoE <cite doc="deepseek-v3.pdf" page="2"/> and MLA <cite doc="deepseek-v3.pdf" page="3"/>.'
    srv.enqueue(chat_response(cited))
    answer = client.chat("Architecture?", doc_id=v3["doc_id"], citations=True)
    assert answer == cited
    assert '<cite doc="{docName}" page="{pageNumber}"/>' in _system(srv.requests[0])
    found = client.get_citations(answer, doc_id=v3["doc_id"])
    assert found == [
        {"doc": "deepseek-v3.pdf", "page": 2, "doc_id": v3["doc_id"]},
        {"doc": "deepseek-v3.pdf", "page": 3, "doc_id": v3["doc_id"]},
    ]
    resolved = client.resolve_citations(answer)
    assert resolved["answer"] == "MoE [[1]](#glosa-citation-01) and MLA [[2]](#glosa-citation-02)."
    assert [c["anchor"] for c in resolved["citations"]] == ["glosa-citation-01", "glosa-citation-02"]
    assert client.get_citations('<cite doc="other.pdf" page="1"/>') == [
        {"doc": "other.pdf", "page": 1, "doc_id": None}
    ]
    srv.reset()
    srv.enqueue(chat_response("MoE [deepseek-v3.pdf, p. 2]."))
    client.chat("Architecture?", doc_id=v3["doc_id"], citations="markdown")
    system = _system(srv.requests[0])
    assert "[{docName}, p. {pageNumber}]" in system and "<cite" not in system
    with pytest.raises(InvalidInputError):
        client.chat("x", citations="box")


def test_per_call_backend_and_overrides(client: GlosaClient, srv: MockLLM) -> None:
    srv.enqueue(chat_response("ok"))
    client.chat(
        "x",
        backend={"headers": {"x-purpose": "special"}},
        model="other-model",
        temperature=0.5,
        max_tokens=50,
        extra_body={"top_k": 3},
    )
    req = srv.requests[0]
    assert req["headers"]["x-purpose"] == "special"
    assert req["json"]["model"] == "other-model"
    assert req["json"]["temperature"] == 0.5 and req["json"]["max_tokens"] == 50
    assert req["json"]["top_k"] == 3


# --------------------------------------------------------------------------- BYO-agent helpers


def test_agent_helpers(client: GlosaClient, v3: dict, btc: dict) -> None:
    instructions = client.agent_instructions()
    assert "DOCUMENT DISCOVERY" in instructions and instructions.endswith("Always answer in English.")
    assert "<cite" in client.agent_instructions(citations=True)
    assert "<cite" in client.citation_prompt() and "[{docName}" in client.citation_prompt("markdown")
    context = client.document_context(v3["doc_id"])
    assert '"deepseek-v3.pdf"' in context and "DeepSeek-V3" in context
    both = client.document_context([v3["doc_id"], btc["doc_id"]])
    assert "bitcoin.pdf" in both and "deepseek-v3.pdf" in both
    with pytest.raises(NotFoundError):
        client.document_context("gl-" + "4" * 32)
    with pytest.raises(InvalidInputError):
        client.document_context(None)  # type: ignore[arg-type]


def test_agent_tools_and_openai_tools(client: GlosaClient, v3: dict, btc: dict) -> None:
    import inspect
    import typing

    tools = client.agent_tools()
    assert [f.__name__ for f in tools] == READ_TOOLS
    page_tool = tools[3]
    assert list(inspect.signature(page_tool).parameters) == ["doc_name", "pages"]
    assert typing.get_type_hints(page_tool)["return"] is str
    assert page_tool.__doc__
    out = json.loads(page_tool(doc_name="deepseek-v3.pdf", pages="2"))
    assert out["success"] and out["content"][0]["page"] == 2
    scoped = {f.__name__: f for f in client.agent_tools(doc_id=btc["doc_id"])}
    assert json.loads(scoped["get_document"](doc_name="deepseek-v3.pdf"))["errorCode"] == "NOT_FOUND"
    assert [f.__name__ for f in client.agent_tools(include_management=True)] == [*READ_TOOLS, "remove_document"]

    specs = client.as_openai_tools()
    assert [s["function"]["name"] for s in specs] == READ_TOOLS
    assert all(s["type"] == "function" and s["function"]["parameters"]["type"] == "object" for s in specs)
    json.dumps(specs)  # plain JSON
    assert specs[-1]["function"]["name"] == "get_page_content"
    assert client.as_openai_tools(include_management=True)[-1]["function"]["name"] == "remove_document"

    listing = json.loads(client.call_tool("browse_documents", "{}"))
    assert {d["name"] for d in listing["documents"]} >= {"deepseek-v3.pdf", "bitcoin.pdf"}
    doc = json.loads(client.call_tool("get_document", {"doc_name": "bitcoin.pdf"}))
    assert doc["success"] and doc["page_count"] == 9
    hidden = json.loads(client.call_tool("get_document", {"doc_name": "bitcoin.pdf"}, doc_id=v3["doc_id"]))
    assert hidden["errorCode"] == "NOT_FOUND"
    refused = json.loads(client.call_tool("remove_document", {"doc_names": ["bitcoin.pdf"]}))
    assert refused["errorCode"] == "INVALID_INPUT"
    assert client.get_document(btc["doc_id"])["name"] == "bitcoin.pdf"


def test_plain_openai_tool_loop(client: GlosaClient, srv: MockLLM, v3: dict) -> None:
    """The README's bring-your-own-loop pattern, over raw HTTP."""
    import httpx

    srv.enqueue(
        _tool_turn("get_page_content", {"doc_name": "deepseek-v3.pdf", "pages": "1"}),
        chat_response("Done."),
    )
    functions = {f.__name__: f for f in client.agent_tools()}
    messages: list[dict] = [
        {"role": "system", "content": client.agent_instructions()},
        {"role": "user", "content": client.document_context(v3["doc_id"])},
        {"role": "user", "content": "What is on page 1?"},
    ]
    with httpx.Client(base_url=srv.base_url) as http:
        for _ in range(5):
            reply = http.post(
                "/chat/completions",
                json={"model": "m", "messages": messages, "tools": client.as_openai_tools()},
            ).json()["choices"][0]["message"]
            if not reply.get("tool_calls"):
                break
            messages.append(reply)
            for call in reply["tool_calls"]:
                output = functions[call["function"]["name"]](**json.loads(call["function"]["arguments"]))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
    assert reply["content"] == "Done."
    assert json.loads(messages[-1]["content"])["content"][0]["page"] == 1


# --------------------------------------------------------------------------- misc


def test_client_basics(tmp_path: Path) -> None:
    c = GlosaClient(
        index={"model": "m", "backend": {"base_url": "http://localhost:1/v1?key=supersecretvalue", "api_key": "sk-hidden-123"}, "storage_path": str(tmp_path)},
    )
    text = repr(c)
    assert "sk-hidden-123" not in text and "supersecretvalue" not in text
    assert c.index_model == "m" and c.chat_model == "m" and c.summary_model == "m"
    assert Path(c.storage_path) == Path(os.path.abspath(tmp_path))
    assert c.list_documents() == {"documents": [], "total": 0, "limit": 50, "offset": 0}
    assert not (tmp_path / "glosa.db").exists()  # reads never create the store
    with c:
        pass
    c.close()
    c.close()
    assert c.list_documents()["total"] == 0  # usable after close
    with pytest.raises(ConfigError):
        GlosaClient(index={"unknown": 1})
    with pytest.raises(ConfigError):
        GlosaClient(chat={"backend": {"base_url": "ftp://x"}})
    with pytest.raises(InvalidInputError):
        GlosaClient(instructions=5)  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        GlosaClient(index={"storage_path": str(tmp_path)}).chat("x")  # no model anywhere


def test_md_to_tree_export(tmp_path: Path) -> None:
    md = tmp_path / "notes.md"
    md.write_text("# Title\nintro\n## Part A\ntext a\n## Part B\ntext b\n", encoding="utf-8")
    result = glosa.md_to_tree(md, if_add_node_text="yes")
    assert result["doc_name"] == "notes"
    top = result["structure"][0]
    assert top["title"] == "Title" and [n["title"] for n in top["nodes"]] == ["Part A", "Part B"]


def test_utils_reexports() -> None:
    import io

    from glosa import utils

    tree = [{"title": "A", "node_id": "0000", "start_index": 1, "end_index": 2, "summary": "s" * 70,
             "nodes": [{"title": "B", "node_id": "0001", "start_index": 2, "end_index": 2}]}]
    out = io.StringIO()
    utils.print_tree(tree, file=out)
    assert out.getvalue().splitlines()[1] == "  [0001] B"
    assert utils.get_node(tree, "0001")["title"] == "B"
    assert utils.node_count(tree) == 2 and utils.max_depth(tree) == 2
    buf = io.StringIO()
    utils.print_wrapped("word " * 40, width=20, file=buf)
    assert all(len(line) <= 20 for line in buf.getvalue().splitlines())
