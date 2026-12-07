# Using ragsearch as an agent tool

An agent (Claude, GPT or a local model running in a tool loop) is already an LLM. It does not need ragsearch to write the answer. It needs retrieval it can call, results small enough for its context, and errors it can read. `engine.as_tools()` gives it that.

The examples below continue from the [Quickstart](./quickstart.md): `rag_engine` is the engine that `setup()` returned for `insurance_claims.csv`.

## The toolkit

```python
toolkit = rag_engine.as_tools()

print([tool["name"] for tool in toolkit.anthropic_tools()])
# ['search', 'get_record', 'describe_index']

result = toolkit.call("search", {"query": "water damage from a burst pipe", "top_k": 2})
for row in result["results"]:
    print(row["record_id"], row["score"], row["fields"]["claim_id"])

print(toolkit.call("get_record", {"record_id": 99}))
# {'error': {'type': 'not_found', 'message': 'There is no record 99.', 'hint': '...'}}
```

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search` | `query`, `top_k` (default 5) | The most relevant records, best first, each with `record_id` and `score` |
| `get_record` | `record_id`, optional `field` and `offset` | One full record, or one slice of a long value |
| `describe_index` | none | The source, the record count and, for tables, the columns and their types |
| `answer` | `query`, `top_k` | An answer written by the engine's own LLM, with citations. Only with `as_tools(include_answer=True)` |

A record from a table (CSV, JSON, Parquet) has `fields`, the row's columns. A record from a document (PDF, DOCX, HTML, Markdown, text) is a passage: it has `text`, `source` (the file name) and `chunk_index`, and `get_record` adds `prev_record_id` and `next_record_id` so the model can read on either side of a hit.

Every value is plain JSON. Missing values (`NaN`, `NaT`, `None`) become `null`, and dates become ISO strings.

## With the Anthropic API

`anthropic_tool_results()` runs the `tool_use` blocks of a response and returns the `tool_result` blocks to send back. Requires `pip install anthropic` and `ANTHROPIC_API_KEY`.

```python
import anthropic

client = anthropic.Anthropic()
toolkit = rag_engine.as_tools(max_calls=8)
messages = [{"role": "user", "content": "Which claims were denied, and why?"}]

while True:
    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1024,
        tools=toolkit.anthropic_tools(),
        messages=messages,
    )
    if response.stop_reason != "tool_use":
        break
    messages.append({"role": "assistant", "content": response.content})
    messages.append({"role": "user", "content": toolkit.anthropic_tool_results(response.content)})

print("".join(block.text for block in response.content if block.type == "text"))
```

## With the OpenAI API and compatible servers

`openai_tool_messages()` does the same for Chat Completions tool calls. It also works with servers that speak the OpenAI API (LM Studio, vLLM, Ollama's `/v1` endpoint) when the model supports tool calling. Requires `pip install openai` and `OPENAI_API_KEY`.

```python
from openai import OpenAI

client = OpenAI()
toolkit = rag_engine.as_tools(max_calls=8)
messages = [{"role": "user", "content": "Which claims were denied, and why?"}]

while True:
    message = client.chat.completions.create(
        model="gpt-4o-mini",
        tools=toolkit.openai_tools(),
        messages=messages,
    ).choices[0].message
    if not message.tool_calls:
        break
    messages.append(message)
    messages.extend(toolkit.openai_tool_messages(message.tool_calls))

print(message.content)
```

For any other framework, `toolkit.specs` holds each tool's `name`, `description` and `input_schema` (JSON Schema), and `toolkit.call(name, arguments)` runs one. `arguments` may be a dict or a JSON string.

## Budgets

A tool result is input the agent pays for on every later turn, so the toolkit caps it.

| Option | Default | Effect |
| --- | --- | --- |
| `max_result_tokens` | 2000 | No single call returns more than this many estimated tokens |
| `max_top_k` | 20 | A larger `top_k` is reduced to this |
| `max_calls` | no cap | Calls allowed per session |
| `max_total_result_tokens` | no cap | Estimated tokens of results allowed per session |

When search results do not all fit `max_result_tokens`, the best ones are returned and the rest are counted in `omitted`. When even the best one is too long, its long values are cut and listed under `truncated`; the model reads the rest with `get_record(record_id, field=..., offset=...)`.

When a session budget is used up, the call returns a `budget_exhausted` error whose hint tells the model to stop calling tools and answer with what it has. A session runs from `as_tools()` until `toolkit.reset_usage()`. Use one toolkit per conversation, or reset it between conversations. Error messages are short and are not capped.

Token counts are estimates: about 3.5 characters per token, which errs on the high side (see [ADR-0010](./adr/ADR-0010-default-chunking-and-context-budget.md)).

## Usage, cost and observability

```python
toolkit = rag_engine.as_tools(max_calls=20, max_total_result_tokens=8000)
toolkit.call("search", {"query": "windshield"})

usage = toolkit.usage
print(usage["calls"], usage["errors"], usage["result_tokens"], usage["latency_ms"])
print(usage["budget"]["calls_remaining"], usage["budget"]["result_tokens_remaining"])
print(usage["by_tool"]["search"])

for entry in toolkit.call_log:
    print(entry["tool"], entry["arguments"], entry["ok"], entry["result_tokens"], entry["latency_ms"])

cost = toolkit.estimated_cost(embedding_per_million=0.12, agent_input_per_million=3.00)
print(round(cost["total"], 6))
```

- `usage` holds the session totals: `calls`, `errors`, `rejected_calls` (refused by a budget), `result_tokens` (what the results cost the agent's context), the embedding and LLM requests and token estimates the tools sent to ragsearch's own providers, and `latency_ms`. Indexing at `setup()` is not included.
- `call_log` keeps one record per call (the last 1000 by default).
- `estimated_cost()` multiplies those token estimates by prices you pass, per million tokens. ragsearch ships no price list, because prices change. The prices above are placeholders. `agent_input_per_million` prices each result once; an agent that resends its history every turn pays for a result again on later turns unless the provider caches it.
- Each call also adds a `tool_call_completed` event (stage `tool`) to `rag_engine.observability_events`, without the arguments.

## Errors

`call()` does not raise for failures the model can act on. It returns `{"error": {"type", "message", "hint"}}`:

| `type` | When |
| --- | --- |
| `invalid_arguments` | A missing, unknown or wrongly typed argument |
| `unknown_tool` | No tool with that name; the hint lists the tools |
| `not_found` | No record with that id; the hint gives the valid range |
| `budget_exhausted` | A session budget is used up |
| `tool_failed` | The embedding provider, the LLM or the index raised an error |

Bad options to `as_tools()` itself raise `ValueError`.

## Several engines in one agent

Give each toolkit a prefix and a one-line description of its data, then pass all the definitions to the model. The helpers skip tools that are not theirs, so their results can be concatenated.

```python
claims = rag_engine.as_tools(name_prefix="claims_", corpus_description="insurance claims filed this year")
print([tool["name"] for tool in claims.anthropic_tools()])
# ['claims_search', 'claims_get_record', 'claims_describe_index']
```

## Without an LLM

An agent that reads the search results itself does not need ragsearch's own LLM. Build the engine with `setup(data_path, llm_provider=None, embedding_api_key=...)`: no LLM client is created and no LLM key is needed. `as_tools()` works as usual; `include_answer=True` is refused for such an engine.

To give the same tools to an agent you do not write yourself, see [Serving an index over MCP](./mcp-server.md).

## Limits

- Search is semantic only. Exact-match lookups ("claim CLM-1003"), filters and aggregates over table columns are not reliable; see [ADR-0009](./adr/ADR-0009-structured-aggregation-readonly-sql.md).
- One engine covers one file.
- ChromaDB mode is not supported ([#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)); `as_tools()` raises `ValueError` for such an engine.
- The last passage of a document can end with the file path and parser name, because of [#119](https://github.com/mrutunjay-kinagi/ragsearch/issues/119).
