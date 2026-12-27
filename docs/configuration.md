# Configuration

`GlosaClient(index=None, chat=None, *, instructions=None, limits=None)`. Every
argument is optional, and unknown keys raise `ConfigError`.

## Environment variables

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

## `index`

| Key | Default | Meaning |
|---|---|---|
| `model` | `OPENAI_INDEX_MODEL` | Model that builds the outline in standard mode |
| `summary_model` | `model` | Model that refines flash trees and writes node summaries and the description |
| `backend` | from `OPENAI_*` | Server settings (below) |
| `storage_path` | `./.glosa` | Library directory |
| `summary_concurrency` | `16` | Model calls at once while indexing (1..64). Lower it if your server limits the rate. When a request times out and no other reply came quickly meanwhile, glosa halves the number for the rest of that document; set it to `1` for a local server that answers one request at a time |
| `summary_max_words` | `150` | Length of node summaries |
| `summary_reasoning_effort` | `None` | `reasoning_effort` sent with summary calls. `None`: glosa asks for the least the server accepts ([below](#fields-glosa-adds-itself)) |
| `use_embedded_toc` | `True` | Use the PDF's bookmarks when they look reliable |
| `optimize` | `"full"` | Flash tree refinement: `"full"` (merge and expand), `"merge"` (no model calls), `"off"` |
| `toc_check_page_num`, `max_page_num_each_node`, `max_token_num_each_node` | `20`, `10`, `20000` | Standard-mode knobs |

## `chat`

| Key | Default | Meaning |
|---|---|---|
| `model` | `OPENAI_CHAT_MODEL`, else the index model | Model that answers |
| `backend` | the index backend | Server settings. Missing keys are inherited from the index backend, except `api_key` and `headers` when `base_url` points to another server (scheme, host or port) |
| `max_turns` | `10` | Model requests per answer (tool rounds included) |
| `reasoning_effort`, `temperature` | `None` | Sent when set |
| `tool_char_budget` | `95000` | Characters of document content per tool result |
| `max_context_chars` | `None` | Older tool results are elided when the conversation grows past this (at least 10,000) |
| `prompt_cache_key` | `None` | Sent as `prompt_cache_key`. `None`: glosa sends a key of its own ([below](#fields-glosa-adds-itself)) |

## `backend`

`base_url` (or `api_base`, http(s) only, default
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

### Fields glosa adds itself

glosa sends two optional fields that save time and tokens:

- `reasoning_effort="none"` with summaries, which need no thinking. If the server
  names the efforts it accepts, glosa takes the lowest of `minimal` and `low`.
- `prompt_cache_key` with chats, a hash of the start of the conversation, which helps
  the server to reuse its work.

A server that refuses one of them is asked again without it, and glosa remembers that
for the life of the process. Your own settings always win: any setting about thinking in
`backend` or `extra_body` (such as `reasoning`, `thinking` or `chat_template_kwargs`)
keeps glosa from adding an effort. To send neither field:

```python
backend = {"extra_body": {"reasoning_effort": None, "prompt_cache_key": None}}
```

### Azure OpenAI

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

## `instructions`

Text added to every chat system prompt and to
`agent_instructions()`. `chat(..., instructions=...)` adds more for one call.

## `limits`

Caps on untrusted input. The defaults are:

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

## Storage

```
<storage_path>/
  glosa.db          SQLite (WAL): documents, pages, trees
```

- `documents` has one row per document: unique name, description, creation
  time, page count, mode, TOC source, metadata (JSON) and what indexing found out
  about its pages (`info`, JSON).
- `pages` holds the text of every page, keyed by `(doc_id, page)`, so a page
  read touches only that page.
- `trees` holds each document's tree as compact JSON.

Reads never create anything. The first write creates the directory and the
database (owner-only permissions on POSIX). Several threads and processes can
share a library. Each document is written in one transaction, so a failed or
interrupted submit leaves nothing behind, and concurrent submits of the same
file get distinct names. glosa 0.2.0 and 0.3.0 can use the same library at the same
time. Back up the library by copying the directory while no process is writing.

You may fork a process while other threads use the library: the fork waits, for at most
30 seconds, until their database calls are done. Things to avoid:

- A fork while another thread calls a method of glosa for the first time. Python loads
  modules during that call, and the child can wait forever for one that was being loaded.
  Fork before you start such threads, or after their first calls have returned.
- Two threads that fork at the same time, on Python versions that warn about forking a
  process with several threads. A child that prints such a warning itself can hang in
  Python's `warnings` module, with or without glosa. Fork from one thread only, or turn
  that `DeprecationWarning` off.
- A fork during a write that takes longer than those 30 seconds, as on a very slow disk.
- A fork from a signal handler, which may have interrupted a database call of its own
  thread. Set a flag in the handler and fork later.
- A time limit or Ctrl-C that can strike during a fork. Python drops the exception, and it
  can leave a lock of another module locked, such as that of `logging`.

Do not delete or replace a library while a process uses it.
