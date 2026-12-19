# API reference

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

## Errors

All errors derive from `glosa.GlosaError` (with `status_code`, `code`,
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
