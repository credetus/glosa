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
| `summary_concurrency` | `8` | Parallel model calls while indexing (1..64) |
| `summary_max_words` | `150` | Length of node summaries |
| `summary_reasoning_effort` | `None` | `reasoning_effort` sent with summary calls |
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
| `prompt_cache_key` | `None` | Sent as `prompt_cache_key` |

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
