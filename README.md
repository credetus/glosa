# glosa

**Vectorless, reasoning-based document indexing and chat for OpenAI-compatible LLM servers.**
Small, local and memory-lean.

glosa turns each PDF into a *tree*: a table of contents with page ranges and a
short summary per section. A model then answers questions by *navigating* that
tree with a few document tools (browse the library, read the outline, read
pages), the way a person uses a book's contents page. There are no embeddings,
no vector database and no chunking.

- **Any OpenAI-compatible server**: OpenAI, Azure OpenAI, OpenRouter, vLLM,
  llama.cpp, Ollama, LM Studio and so on. Plain Chat Completions plus tool
  calls, over HTTP.
- **Local**: one SQLite file holds the library. No telemetry, no cloud service, and
  the environment and `.env` files are never loaded for you.
- **Small**: two runtime dependencies (`httpx`, `pypdfium2`). `import glosa`
  loads neither, and a client that only reads the library never loads either of them.
- **Memory-lean**: indexing an 86-page paper peaks at about 68 MB (see
  [Memory](#memory)).
- **Fast flash mode**: the outline comes from the PDF's own layout and
  bookmarks, without the model. The model only refines it and writes the
  summaries.
- **Bring your own agent**: the document tools as plain Python functions or as
  Chat Completions tool definitions, plus the system prompt and citation rules.

Python 3.10+. Synchronous API, safe to share between threads.

## Install

```bash
pip install glosa
# or
uv add glosa
```

## Quick start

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

`base_url` and `api_key` can also come from `OPENAI_BASE_URL` and
`OPENAI_API_KEY`, and the models from `OPENAI_INDEX_MODEL` and
`OPENAI_CHAT_MODEL`. glosa reads only these four variables, and it never loads a `.env`
file. (The HTTP client, httpx, also honours the standard proxy and CA
variables: `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`,
`SSL_CERT_FILE` and `SSL_CERT_DIR`.) To use a `.env` file, pass it explicitly
to the process:

```bash
uv run --env-file .env python my_script.py
```

### Indexing modes

| Mode | How the outline is built | Model calls |
|---|---|---|
| `"flash"` (default) | From the PDF's text layout and bookmarks. The model then refines the tree (merges trivial levels, expands long sections) and writes a summary per node. | about one per node |
| `"standard"` | The model reads the pages, finds or builds the table of contents and checks every section start. | many more |

Flash mode refuses a PDF whose outline is nothing but a flat list of more than
10 pages, and suggests `mode="standard"`. Both modes refuse a PDF without a
text layer (scanned images: run OCR first) before any model call.

### Streaming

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

### Chat Completions envelopes and follow-up turns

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

### Citations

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

### Bring your own agent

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

### Markdown

```python
from glosa import md_to_tree

tree = md_to_tree("notes.md", if_add_node_summary="yes", if_add_node_text="yes")
utils.print_tree(tree["structure"])
```

`md_to_tree` builds the heading tree of a Markdown file. With summaries or a
document description, it uses
`OPENAI_INDEX_MODEL` and the `OPENAI_*` backend unless you pass `model=`,
`backend=`, or `llm=`. Markdown trees are returned, not stored.

## Configuration

`GlosaClient(index=None, chat=None, *, instructions=None, limits=None)`. Every
argument is optional, and unknown keys raise `ConfigError`.

**`index`**

| Key | Default | Meaning |
|---|---|---|
| `model` | `OPENAI_INDEX_MODEL` | Model that builds the outline in standard mode |
| `summary_model` | `model` | Model that refines flash trees and writes node summaries and the description |
| `backend` | from `OPENAI_*` | Server settings (below) |
| `storage_path` | `./.glosa` | Library directory |
| `summary_concurrency` | `8` | Parallel model calls while indexing (1..64) |
| `summary_max_words` | `150` | Length of node summaries |
| `summary_reasoning_effort` | `None` | `reasoning_effort` sent with summary calls |
| `use_embedded_toc` | `True` | Use the PDF's bookmarks when they look reliable |
| `optimize` | `"full"` | Flash tree refinement: `"full"` (merge and expand), `"merge"` (no model calls), `"off"` |
| `toc_check_page_num`, `max_page_num_each_node`, `max_token_num_each_node` | `20`, `10`, `20000` | Standard-mode knobs |

**`chat`**

| Key | Default | Meaning |
|---|---|---|
| `model` | `OPENAI_CHAT_MODEL`, else the index model | Model that answers |
| `backend` | the index backend | Server settings. Missing keys are inherited from the index backend, except `api_key` and `headers` when `base_url` points to another server (scheme, host or port) |
| `max_turns` | `10` | Model requests per answer (tool rounds included) |
| `reasoning_effort`, `temperature` | `None` | Sent when set |
| `tool_char_budget` | `95000` | Characters of document content per tool result |
| `max_context_chars` | `None` | Older tool results are elided when the conversation grows past this (at least 10,000) |
| `prompt_cache_key` | `None` | Sent as `prompt_cache_key` |

**`backend`**: `base_url` (or `api_base`, http(s) only, default
`https://api.openai.com/v1`), `api_key`, `headers`, `timeout` (300 s, per
read, never more than `total_timeout`), `connect_timeout` (10 s),
`total_timeout` (1800 s, the wall-clock limit for one request attempt, response
body or stream included; while you hold a stream, the time between your reads
does not count; an attempt past it is retried like a timeout), `extra_body` (extra request fields; the fields glosa
owns, such as `model`, `messages` and `tools`, are refused) and `reasoning_effort`.
Model names are sent exactly as given. Each `chat()` call also accepts `model`,
`backend` (merged over the chat backend), `max_turns`, `temperature`, `top_p`,
`max_tokens`, `reasoning_effort`, `max_context_chars`, `prompt_cache_key`,
`extra_headers` and `extra_body`.

Azure OpenAI and other servers that authenticate with a header and a query
parameter work through `headers` and `base_url`:

```python
backend = {
    "base_url": "https://my-resource.openai.azure.com/openai/deployments/my-deployment?api-version=2024-10-21",
    "headers": {"api-key": "..."},
    "api_key": None,  # explicit None: don't fall back to OPENAI_API_KEY as a Bearer token
}
client = GlosaClient(index={"model": "my-deployment", "backend": backend})
```

**`instructions`**: text added to every chat system prompt and to
`agent_instructions()`. `chat(..., instructions=...)` adds more for one call.

**`limits`**: caps on untrusted input. The defaults are:

| Limit | Default |
|---|---|
| `max_file_bytes` | 256 MiB |
| `max_pages` | 5000 |
| `max_page_chars` | 100,000 (longer pages are truncated) |
| `max_total_chars` | 25,000,000 characters of text per PDF (larger documents are refused) |
| `max_parse_seconds` | 900 seconds to extract and lay out a PDF (slower documents are refused) |
| `max_metadata_bytes`, `max_metadata_depth` | 64 KiB, 16 |
| `max_markdown_bytes` | 64 MiB |
| `max_response_bytes`, `max_sse_line_bytes` | 16 MiB, 4 MiB |
| `max_tool_args_bytes` | 64 KiB |
| `max_bookmarks`, `max_title_chars` | 20,000, 300 |
| `max_description_input_chars` | 60,000 |

## API reference

| Method | Returns |
|---|---|
| `submit_document(file_path, mode="flash", metadata=None)` | `{"doc_id", "name", "usage"}`. Warns (`UserWarning`) when the stored name differs from the file name (sanitized, or `_1`.. `_99` added) |
| `list_documents(limit=50, offset=0, name=None)` | `{"documents", "total", "limit", "offset"}`, newest first |
| `get_document(doc_id)` | `{"id", "name", "description", "created_at", "page_count", "mode", "toc_source", "metadata"}` |
| `get_document_id(name)` | the id of the document with that name (a path matches by file name) |
| `delete_document(doc_id, *, missing_ok=False)` | `True`. An unknown id raises `NotFoundError`, or returns `False` with `missing_ok=True` |
| `get_tree(doc_id, node_summary=False, include_text=False)` | list of nodes `{"title", "node_id", "start_index", "end_index", "key_items"?, "summary"?, "text"?, "nodes"?}`. With `include_text`, only the pages that are needed are read |
| `get_document_structure(doc_id)` | `get_tree(doc_id, node_summary=True)` |
| `get_outline(doc_id, format="text", flat=False)` | text lines `"Title p.N"` indented by level (flat: one `"p.N A\|B"` line per page), or with `format="json"` a list `[{"title", "level", "page"}]` (`[{"title", "page"}]` when flat) |
| `get_page_content(doc_id, pages)` | `[{"page", "text"}]`. `pages` is `"1-3,7"`, `5`, `(5, 7)` or `[5, 9]` |
| `chat(messages, *, doc_id=None, stream=False, citations=False, instructions=None, protocol=None, ...)` | the answer `str`, a `ChatStream`, or with `protocol="chat_completions"` an `AttrDict` envelope (a `ChunkStream` when streaming) |
| `get_citations(answer, doc_id=None)` | `[{"doc", "page", "doc_id"}]` |
| `resolve_citations(answer, doc_id=None, *, style="markdown")` | `{"answer", "citations"}`. Tags become `[[1]](#glosa-citation-01)` links (`"markdown"`), `[1]` (`"plain"`) or are removed (`"strip"`) |
| `citation_prompt(format="xml")` | citation rules for a system prompt (`"xml"`, alias `"page"`, or `"markdown"`) |
| `agent_instructions(*, citations=False, include_management=False)` | the document-agent system prompt |
| `document_context(doc_id)` | a targeting message naming the document(s) and their metadata |
| `agent_tools(include_management=False, doc_id=None)` | the tools as typed Python functions |
| `as_openai_tools(include_management=False, doc_id=None)` | the tools as Chat Completions tool dicts |
| `call_tool(name, arguments, doc_id=None, *, include_management=False)` | run one tool call, returning its JSON string |
| `close()` / `with GlosaClient(...) as client:` | release connections. The client stays usable after `close()` |

Read-only client properties: `index_model`, `summary_model`, `chat_model`,
`storage_path`, `limits`, `index_config`, `chat_config` and `instructions`.

`ChatStream` iterates the text; `.events` iterates typed events instead (one
view per stream). After the run, `.usage`, `.finish_reason` and `.messages`
are set. `.close()` (or `with`) stops the run and its HTTP stream.

`md_to_tree(path, ...)` returns `{"doc_name", "doc_description"?,
"line_count", "structure"}`, and each node is `{"title", "node_id"?,
"line_num", "summary"?, "text"?, "nodes"?}`.

Module-level names: `md_to_tree`, `ChatStream`, `ChunkStream`, `AttrDict`,
`utils` (`print_tree`, `print_wrapped`, `get_node`, `get_node_path`,
`iter_nodes`, `node_count`, and others) and the errors.

**Errors** all derive from `glosa.GlosaError` (with `status_code`, `code`,
`usage` and, for chat, `partial_answer`):

| Error | Meaning |
|---|---|
| `ConfigError` (also `ValueError`) | bad configuration, or a model is missing |
| `InvalidInputError` (400) | bad argument: id, page spec, metadata, path |
| `NotFoundError` (404, also `LookupError`) | unknown document or file |
| `DocumentRejected` (422) | the PDF cannot be indexed: not a PDF, encrypted, too large, no text, no usable outline |
| `LLMError` | the model server failed: `retryable`, `exhausted`, and `fatal` for 401/403/404/407 or retries exhausted |

A chat answer that was cut short (`finish_reason` of `length`,
`content_filter` and similar) raises `GlosaError` with `partial_answer`. With
`protocol="chat_completions"` the envelope is returned instead, and its
`finish_reason` says so. Calls are retried with backoff on 408/409/429/5xx and
connection errors. An error object inside a 200 response is classified by its
code; one without a recognisable code is retried at most twice. Indexing
retries up to 9 times and chat up to 3, so one indexing call can take up to
10 × `total_timeout` in the worst case.

## Storage

```
<storage_path>/
  glosa.db          SQLite (WAL): documents, pages, trees
```

- `documents` has one row per document: unique name, description, creation
  time, page count, mode, TOC source and metadata (JSON).
- `pages` holds the text of every page, keyed by `(doc_id, page)`, so a page
  read touches only that page.
- `trees` holds each document's tree as compact JSON.

Reads never create anything. The first write creates the directory and the
database (owner-only permissions on POSIX). Several threads and processes can
share a library. Each document is written in one transaction, so a failed or
interrupted submit leaves nothing behind, and concurrent submits of the same
file get distinct names. Back up the library by copying the directory while
no process is writing.

## Security model

glosa treats PDFs, their text, titles and metadata, model output and tool
arguments as **untrusted**:

- **Secrets**: the API key, header values and URL query values never appear in
  `repr()`, exception messages or glosa's logs. Request bodies and document
  text are never logged. Note that httpx's own INFO log line shows the
  request URL, so put credentials in `api_key` or `headers`, not in the URL.
- **Transport**: http(s) base URLs only, credentials embedded in the URL are refused,
  redirects are never followed, and each request attempt has a wall-clock limit
  (`total_timeout`). Response sizes are capped after decompression: glosa asks
  for uncompressed replies and accepts at most one gzip or deflate layer (any
  other `Content-Encoding` is refused), so a compressed reply cannot expand past
  the cap. Unknown fields in a streamed reply count against the same cap, and
  at most 32 of them (nested at most 4 levels deep) are kept to send back. A
  chat backend on another server never inherits the index backend's `api_key`
  or `headers`.
- **Input bounds**: files, pages, page text, metadata (size, depth, finite
  numbers, string keys), bookmarks, titles, tool arguments and SSE lines all
  have limits (see `limits`). PDFs that need a password are refused. A bad
  input fails before any model call. A PDF is also refused, before any model
  call, when its text passes `max_total_chars` ("the PDF is too large or
  complex to parse: more than N characters") or parsing passes
  `max_parse_seconds` ("parsing the PDF took longer than max_parse_seconds"),
  so a small file whose pages all repeat one huge content stream cannot run
  for hours.
- **Untrusted PDFs**: PDFium builds a page's whole text layer before glosa can
  measure it (roughly 170 bytes per glyph), so one crafted page can still take
  gigabytes. Flash memory also grows with the document, about 0.25 MB per page.
  If you index PDFs from untrusted sources, run indexing in a worker process
  with an OS memory limit (a container limit, a job object, or `ulimit -v`).
- **Ids and SQL**: document ids are checked against a strict pattern before
  use, and all SQL is parametrized.
- **Prompt injection**: titles are cleaned of control and bidi characters,
  document content reaches the model only as tool output, and the system prompt
  tells it to treat that content as data. The tools enforce the `doc_id` scope
  themselves, so documents outside the scope look missing. `remove_document`
  is off unless you opt in, and the built-in chat never offers it. One answer
  runs at most 32 tool calls per model turn and adds at most 2,000,000
  characters of tool output, so a misbehaving model cannot grow the
  conversation without bound.
- **No ambient configuration**: glosa reads only the four `OPENAI_*`
  variables, never writes the environment and never opens `.env` files. httpx
  honours the standard proxy and CA variables (`HTTPS_PROXY`, `NO_PROXY`,
  `SSL_CERT_FILE` and so on).

## Memory

Peak working set of fresh processes, measured with `scripts/bench_memory.py`
against a local mock model server (Windows 11, Python 3.13, glosa 0.2.0, PDF:
deepseek-r1.pdf, 86 pages; median of 3 runs):

| Scenario | Peak | Over bare Python |
|---|---|---|
| Bare Python | 14.7 MB | |
| `import glosa` | 15.2 MB | +0.5 MB |
| Client + list / get / structure / outline / pages / tree with text | 21.8 MB | +7.0 MB |
| Chat with two tool calls, then a streamed chat | 33.7 MB | +18.9 MB |
| Flash parse of the PDF, no model | 64.6 MB | +49.9 MB |
| Full flash `submit_document` (parse, refine, summarize, store) | 67.8 MB | +53.1 MB |

How glosa stays small:

- Every heavy import is lazy. httpx loads on the first model call, PDFium and the
  flash engine on the first submit, and SQLite on the first library call.
- PDFs are opened by path, not read into memory. The PDF engine releases the
  document as soon as its pages are read, and the parse graph is dropped before
  the first model call.
- Pages are stored and read one by one. `get_tree(include_text=True)` and the
  tools read only the pages they need.
- Concurrency uses bounded thread pools, with no asyncio and no background threads.

## Migrating from pageindex

glosa is a slim, local-only rewrite of pageindex 0.8.13's local mode. Method
names and arguments are kept, and the return values are plain and snake_case:

| pageindex | glosa |
|---|---|
| `from pageindex import PageIndexClient` | `from glosa import GlosaClient` |
| `import pageindex.utils as utils` | `from glosa import utils` |
| `PageIndexClient(index={"backend": {"api_base": ...}})` | the same (`api_base` and `base_url` are both accepted) |
| flat keywords `PageIndexClient(model=, index_model=, chat_model=, storage_path=, index_backend=, chat_backend=)`, `index="model-name"` | dicts only: `GlosaClient(index={"model", "storage_path", "backend"}, chat={"model", "backend"})` |
| backend keys `extra_headers`, `api_version` (LiteLLM) | `headers`; put `api-version` in the `base_url` query (see the Azure example) |
| model names with a LiteLLM provider prefix (`"openai/gpt-4.1"`) | drop the prefix: names are sent verbatim to your OpenAI-compatible server |
| `submit_document(...)["doc_id"]`, ids `pi-...` | the same, ids `gl-...` |
| `get_document(id)["pageNum"]`, `["createdAt"]`, `["status"]` | `["page_count"]`, `["created_at"]` (always complete) plus `mode` and `toc_source` |
| `list_documents(limit=...)["documents"]` | the same, with `get_document`'s fields (no `pageNum`, `createdAt`, `status`, `folderId`, `path`) |
| `submit_document(..., wait=True)`, `wait_document(id)` | not needed: `submit_document` returns when the document is indexed |
| `client.chat_completions(..., enable_citations=True)` | `client.chat(..., protocol="chat_completions", citations=True)` |
| `get_tree(id, ...)["result"]` (text included by default) | `get_tree(id, ...)` returns the list, text only with `include_text=True` |
| `get_outline(id)["result"]["outline"]`, `outline_structure="flat"` | `get_outline(id)`, `flat=True` |
| `delete_document(id)` returns `{"message": ...}` | returns `True` |
| `get_citations(...)`: `c["document"]` | `c["doc"]` |
| `resolve_citations(...)` anchors `pageindex-citation-NN` | `glosa-citation-NN` |
| `as_openai_tools()` returns OpenAI Agents SDK `FunctionTool`s | plain Chat Completions tool dicts, run with `call_tool(name, args)` |
| `openai_agent_config`, `as_anthropic_tools`, `anthropic_runner_config`, `as_claude_mcp`, `claude_agent_config`, `as_openai_tools(hosted=)` | not available: use `agent_tools()` (typed functions for any framework) or `as_openai_tools()` + `call_tool()` |
| `page_index`, `page_index_main`, `page_index_flash`, `optimize_tree` | `submit_document(path, mode=...)`, then `get_tree(doc_id)` |
| `md_to_tree(...)` (async) | synchronous |
| `md_to_tree`: parent nodes get `prefix_summary`, leaves `summary` | every node gets `summary` |
| `md_to_tree(if_add_node_id="no")` still returned ids `"0001"`, ... | no `node_id` keys; `"yes"` gives the same preorder ids `"0000"`, ... |
| `md_to_tree(if_add_doc_description="yes")` was ignored without summaries | always writes `doc_description` (one model call) |
| `PageIndexAPIError` | `GlosaError` and its subclasses |
| folders, collections, cloud APIs, `protocol="responses"`/`"messages"`, box citations | not available |

The flash engine is a port of pageindex's layout engine. On the test corpus
its outlines and page texts match pageindex's flash mode run with PDFium only
byte for byte. glosa does not use PyPDF2, so pageindex's PyPDF2 text-repair layer is gone. Against
stock pageindex on 11 test PDFs (22 trees, with and without embedded TOCs),
18 trees are identical. Of the other 4, two keep the top of A4 pages that
stock pageindex clips, and two (deepseek-r1) differ because of math glyphs
that PDFium alone drops. Page text is identical on 525 of 626 pages; most of
the remaining differences are math symbols.

Memory on the same machine (Windows 11, Python 3.13): a pageindex client
idled at about 256 MB, and its flash parse of deepseek-r1.pdf peaked at 128 MB
with one worker, or about 1.35 GB across its default 16 worker processes.
glosa's client with library reads peaks at 21.8 MB, its flash parse at 64.6 MB
(always in-process), and a full submit, model calls included, at 67.8 MB.

## Development

```bash
uv sync
uv run pytest -q                    # offline; the corpus PDFs are optional
uv run ruff check src tests scripts
uv run python scripts/bench_memory.py
```

## License

MIT. See [LICENSE](https://github.com/credetus/glosa/blob/main/LICENSE).

glosa is derived from [PageIndex](https://github.com/VectifyAI/PageIndex)
(MIT, © 2025 Vectify AI): the flash layout engine, the tree optimizer, the
summary and standard-mode pipelines and their prompts. The full upstream notice
is in the LICENSE file.
