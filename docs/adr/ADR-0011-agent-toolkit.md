# ADR-0011: Agent toolkit, the engine as LLM tools with budgets and usage tracking

- Status: accepted (2026-12-07). Implemented in 0.3.0.
- Date: 2026-12-07
- Related issues: #139, #152

## Context

ragsearch was built around `answer()`: retrieve, then have its own LLM write the answer. An agent is already an LLM in a tool loop. What it needs is retrieval it can call, and before this change that took glue code in every application:

- there were no tool definitions to hand to a model;
- `search()` returns pandas rows holding NumPy scalars, `NaN` and `Timestamp` values, which `json.dumps` rejects or writes as invalid JSON;
- nothing limited how much text one call put into the agent's context, and that text is paid for again on every later turn;
- failures were Python exceptions, which stop a tool loop unless the application translates them;
- there was no record of what an agent's calls consumed.

## Decision

1. **A toolkit object over one engine.** `ragsearch.tools.RagSearchToolkit`, also `engine.as_tools(**options)`. It holds the tool definitions, a dispatcher, the budgets and the usage counters. It adds no dependencies.
2. **Three tools by default, one opt-in.** `search(query, top_k)`, `get_record(record_id, field, offset)` and `describe_index()`. `answer(query, top_k)` is offered only with `include_answer=True`, because an agent that reads the sources itself does not need a second model to summarise them, and that call costs an LLM request.
3. **Definitions in the two common formats, plus a neutral one.** `anthropic_tools()` gives `{name, description, input_schema}`; `openai_tools()` gives the Chat Completions `{"type": "function", "function": {...}}` form; `specs` gives `ToolSpec` objects for anything else. `anthropic_tool_results()` and `openai_tool_messages()` run a response's tool calls and build the reply messages. They read SDK objects by attribute or dicts by key, so neither SDK is imported.
4. **Results are plain JSON, shaped for a model.** A table row is `{record_id, score, fields}`; a document passage is `{record_id, score, text, source, chunk_index}`, and `get_record` adds `prev_record_id` and `next_record_id`. Missing values become `null`. `source` is the file name unless `full_source_paths=True`, so local directory names are not sent to a model provider by default.
5. **Expected failures are returned, not raised.** `call()` returns `{"error": {"type", "message", "hint"}}` with type `invalid_arguments`, `unknown_tool`, `not_found`, `budget_exhausted` or `tool_failed`. The hint says what to do next. Misconfiguring the toolkit itself still raises `ValueError`.
6. **Every result is capped.** `max_result_tokens` (default 2000, minimum 200) bounds one call, using the estimate from ADR-0010 (3.5 characters per token, which over-counts). Search returns results in score order until the next would not fit and reports the rest as `omitted`. If the best result alone is too long, its long strings are cut and listed under `truncated`, and `get_record(record_id, field, offset)` pages through the rest. `max_calls` and `max_total_result_tokens` bound a session; when one is used up the error tells the model to answer with what it has.
7. **Usage is recorded.** `usage` (totals, per tool, budget remaining), `call_log` (one record per call) and `estimated_cost()` (token estimates times prices the caller supplies). Each call also emits a `tool_call_completed` observability event, stage `tool`, extending ADR-0008. The event omits the arguments; `call_log` keeps them.

## Addendum: the `grep` tool (#152)

Semantic search is unreliable for exact strings such as identifiers, codes and names, so the toolkit gained a fourth default tool.

- **`grep(pattern, field, ignore_case, regex, max_matches)`** scans `engine.index_data` for the pattern and returns matches in record order as `{record_id, field, snippet}`, with `total_matches`, `records_matched` and `omitted`. A match is one field of one record; the snippet shows the first occurrence with about 60 characters on each side. It makes no embedding or LLM request, so it is on by default; `include_grep=False` removes it. It obeys the per-call cap, the session budgets, usage tracking and the error format of decisions 5 to 7.
- **A linear scan, not a keyword index.** An index would add state to build, cache and invalidate, for data sizes at which a scan takes milliseconds. This can be revisited with the SQL path of ADR-0009.
- **Untrusted patterns.** The pattern comes from a model, `re` has no timeout, and a running match cannot be interrupted from another thread (the MCP server runs tools in a worker thread, so a signal-based timeout is not available either). The defence is layered: literal matching by default; a 200-character limit; in regex mode a check of the parsed pattern that rejects backreferences, quantifiers or alternations inside a repeated group, and patterns whose quantifiers allow too many ways to match (two open-ended quantifiers are the limit); scanning in overlapping 400-character windows so that one `re` call has bounded work; and a 2-second deadline checked between windows. A refused pattern is an `invalid_arguments` error with a hint. The cost: some harmless patterns are refused, and a regex match longer than 200 characters can be missed. The check reads the standard library's private pattern parser (`re._parser`, `sre_parse` on Python 3.10); if that fails, the pattern is refused.
- **Rejected: a third-party regex engine with linear-time matching** (`google-re2`) or with timeouts (`regex`). Either would be a new dependency for one tool.

## Alternatives considered

- **Only an MCP server.** MCP suits desktop clients and coding agents, but it needs a dependency and a process, and an application that calls a model API directly gains nothing from it. An MCP server can be a thin layer over this toolkit, so it comes second.
- **Adapters for agent frameworks (LangChain, LlamaIndex and others).** Each one is a dependency that changes often. `specs` plus `call()` is enough for a user to write such an adapter in a few lines.
- **Raising exceptions from `call()`.** Simpler for Python callers, but every tool loop would then wrap the call and invent its own error text for the model.
- **No per-call cap, leaving truncation to the caller.** A single 80-page-PDF passage set or a wide table row can cost thousands of tokens on every later turn. The library knows the record structure, so it can cut and page in a way the caller cannot.
- **Shipping a price table for `estimated_cost()`.** Prices change and would go stale between releases, so the caller passes them.

## Consequences

- An application gets an agent loop over its data in a few lines, for the Anthropic API, the OpenAI API and OpenAI-compatible servers.
- Token figures are estimates, not provider counts. Budgets are conservative because the estimate over-counts.
- The toolkit reads three private engine helpers (`_result_text`, `_normalize_optional_text`, `_build_answer_prompt`) and `_emit_observability_event`. They stay in the same package and are covered by the toolkit's tests.
- One toolkit instance is one session and is not safe to share between threads. Use one per conversation.
- Known gaps, tracked separately: retrieval-only `setup()` with no LLM key (#79), filtered lookups and aggregates (ADR-0009; exact-match lookups are covered by `grep`, #152), junk at the end of a document's last passage (#119), ChromaDB mode (#76).
