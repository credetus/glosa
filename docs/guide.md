# Usage guide

How to index documents, ask questions, stream answers, cite pages and plug
glosa into your own agent. Every option is in [Configuration](configuration.md)
and every method in the [API reference](api.md).

## Index a PDF and look at the result

```python
from glosa import GlosaClient

client = GlosaClient(
    index={
        "model": "gpt-4.1-mini",                 # builds and summarizes trees
        "backend": {"base_url": "https://api.openai.com/v1", "api_key": "sk-..."},
        "storage_path": "./.glosa",              # the library (created on first write)
    },
    chat={"model": "gpt-4.1"},                   # answers questions (backend inherited)
)

# 1. Index a PDF (synchronous). Flash mode is the default.
doc = client.submit_document("reports/annual-2024.pdf", metadata={"year": 2024})
doc_id = doc["doc_id"]          # "gl-..."; doc["usage"] holds the token counts

# 2. Look at what was built.
from glosa import utils

utils.print_tree(client.get_document_structure(doc_id))
print(client.get_outline(doc_id))                     # "Title p.N" lines
pages = client.get_page_content(doc_id, "1-2")        # [{"page": 1, "text": ...}, ...]

# 3. Ask questions.
answer = client.chat("What drove revenue growth?", doc_id=doc_id)
utils.print_wrapped(answer)
```

`base_url`, `api_key` and the models can also come from environment
variables; see [Configuration](configuration.md#environment-variables).

## Indexing modes

| Mode | How the outline is built | Model calls |
|---|---|---|
| `"flash"` (default) | From the PDF's text layout and bookmarks. The model then refines the tree (merges trivial levels, expands long sections) and writes a summary per node. | about one per node |
| `"standard"` | The model reads the pages, finds or builds the table of contents and checks every section start. | many more |

Flash mode refuses a PDF whose outline is nothing but a flat list of more than
10 pages, and suggests `mode="standard"`. Both modes refuse a PDF without a
text layer (scanned images: run OCR first) before any model call.

## Streaming

```python
stream = client.chat("Summarize section 3", doc_id=doc_id, stream=True)
for piece in stream:                 # the answer, with [tool_call] / [tool_result] lines
    print(piece, end="", flush=True)

# Or typed events:
for event in client.chat("Summarize section 3", doc_id=doc_id, stream=True).events:
    if event["type"] == "tool_call":
        print("->", event["name"], event["arguments"])
    elif event["type"] == "answer":
        print(event["delta"], end="")
    elif event["type"] == "done":
        print("\ntokens:", event["usage"]["total_tokens"])
```

Event types are `thinking`, `answer` (`delta`), `tool_call` (`call_id`,
`name`, `arguments`), `tool_result` (`call_id`, `name`, `output`) and `done`
(`usage`, `finish_reason`, `messages`). `show_process=False` streams only the
answer text, and a dict such as `{"thinking": False, "max_chars": 120}` tunes the
text view. A stream is consumed through one view only, so to get the other view,
call `chat()` again.

## Chat Completions envelopes and follow-up turns

```python
history = [{"role": "user", "content": "What is GRPO?"}]
response = client.chat(history, doc_id=doc_id, protocol="chat_completions")
print(response.choices[0].message.content, response["usage"])

history += response["messages"]          # the assistant and tool turns of this run
history.append({"role": "user", "content": "How does it differ from PPO?"})
for chunk in client.chat(history, doc_id=doc_id, protocol="chat_completions", stream=True):
    if chunk["choices"]:
        print(chunk["choices"][0]["delta"].get("content") or "", end="")
```

## Citations

```python
answer = client.chat("Which GPUs were used?", doc_id=doc_id, citations=True)
# '... H800 GPUs <cite doc="deepseek-v3.pdf" page="5"/>.'

client.get_citations(answer)
# [{"doc": "deepseek-v3.pdf", "page": 5, "doc_id": "gl-..."}]

shown = client.resolve_citations(answer)
shown["answer"]      # '... H800 GPUs [[1]](#glosa-citation-01).'
shown["citations"]   # [{"anchor": "glosa-citation-01", "index": 1, "doc": ..., "page": 5, "doc_id": ...}]
```

`citations=True` (or `"xml"`) asks for `<cite doc="..." page="N"/>` tags,
which `get_citations` and `resolve_citations` turn into document ids and
numbered links. `citations="markdown"` asks the model for readable
`[name, p. N]` references instead.

## Bring your own agent

The same tools the built-in chat uses are available to any agent:
`browse_documents`, `get_document`, `get_document_structure` and
`get_page_content`. Each returns a JSON string and never raises. With
`doc_id=` they see only those documents. The destructive `remove_document`
tool is added only with `include_management=True`.

A plain tool loop with the `openai` package (any OpenAI-compatible client
works the same way):

```python
import json
from openai import OpenAI

llm = OpenAI()
tools = client.as_openai_tools()                  # Chat Completions tool definitions
messages = [
    {"role": "system", "content": client.agent_instructions() + "\n\n" + client.citation_prompt()},
    {"role": "user", "content": client.document_context(doc_id)},   # optional targeting
    {"role": "user", "content": "What are the main results?"},
]
for _ in range(10):
    reply = llm.chat.completions.create(model="gpt-4.1", messages=messages, tools=tools)
    message = reply.choices[0].message
    if not message.tool_calls:
        break
    messages.append(message.model_dump(exclude_none=True))
    for call in message.tool_calls:
        output = client.call_tool(call.function.name, call.function.arguments, doc_id=doc_id)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
print(client.resolve_citations(message.content, doc_id=doc_id)["answer"])
```

Frameworks that wrap typed Python functions, such as
[Strands Agents](https://strandsagents.com), take `agent_tools()` directly:

```python
from strands import Agent, tool

agent = Agent(
    model=my_model,
    tools=[tool(f) for f in client.agent_tools(doc_id=doc_id)],
    system_prompt=client.agent_instructions() + "\n\n" + client.citation_prompt(),
)
cited = agent("What are the main results?")
print(client.resolve_citations(str(cited), doc_id=doc_id)["answer"])
```

## Markdown

```python
from glosa import md_to_tree

tree = md_to_tree("notes.md", if_add_node_summary="yes", if_add_node_text="yes")
utils.print_tree(tree["structure"])
```

`md_to_tree` builds the heading tree of a Markdown file. With summaries or a
document description, it uses
`OPENAI_INDEX_MODEL` and the `OPENAI_*` backend unless you pass `model=`,
`backend=`, or `llm=`. Markdown trees are returned, not stored.
