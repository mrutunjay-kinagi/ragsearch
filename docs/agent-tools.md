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
| `query_table` | `sql` | The rows of one read-only SQL query over the table. Only with `as_tools(include_sql=True)`; see "Filters, counts and aggregates with SQL" below |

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
| `invalid_arguments` | A missing, unknown or wrongly typed argument; for `query_table`, SQL that is refused, fails or times out |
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

## Filters, counts and aggregates with SQL

Semantic search finds rows by meaning. It cannot count them, filter on a column exactly, sort or aggregate. For a table (CSV, JSON, Parquet), `include_sql=True` adds a `query_table` tool that runs one read-only SQL query. It needs the optional `sql` extra, which installs [DuckDB](https://duckdb.org):

```bash
pip install 'ragsearch[sql]'
```

```py
toolkit = rag_engine.as_tools(include_sql=True)

print([tool["name"] for tool in toolkit.anthropic_tools()])
# ['search', 'get_record', 'describe_index', 'query_table']

result = toolkit.call("query_table", {"sql": "SELECT status, count(*) AS claims FROM data GROUP BY status ORDER BY status"})
print(result["columns"], result["rows"])
# ['status', 'claims'] [['approved', 4], ['denied', 2], ['under review', 2]]

print(toolkit.call("query_table", {"sql": "DELETE FROM data"})["error"]["message"])
# DELETE statements are not allowed. Only one read-only SELECT statement over the table 'data' is allowed (...)
```

The table is always named `data`. The tool's description gives the model that name and every column with its DuckDB type (`claim_id VARCHAR, amount BIGINT, ...`), so it can write the query without a first call to look them up. `DESCRIBE data` and `SUMMARIZE data` (per-column minimum, maximum, distinct count and nulls) are also accepted.

A result looks like this:

| Key | Meaning |
| --- | --- |
| `columns` | The result's column names |
| `rows` | One list of values per row, in the order of `columns`, as plain JSON |
| `rows_returned` | How many rows are in `rows` |
| `rows_total` | How many rows the query produced, or `null` when it was stopped at the row limit |
| `truncated` | `true` when rows were left out or a long value was cut; `hint` then says what to change |

Rows are returned while they fit `max_result_tokens`, so the model should aggregate or use `LIMIT` rather than read many rows. `query_table` counts against `max_calls` and `max_total_result_tokens`, and appears in `usage`, `call_log` and the observability events like the other tools. It makes no embedding or LLM request.

| Option | Default | Effect |
| --- | --- | --- |
| `include_sql` | `False` | Offer `query_table`. Raises `ValueError` for a document engine, or when the extra is not installed |
| `sql_max_rows` | 1000 | A query that produces more rows is stopped there |
| `sql_timeout_seconds` | 10 | A query that runs longer is interrupted |

A query that is refused, fails, or runs out of time comes back as an `invalid_arguments` error with DuckDB's message and a hint, so the model can correct it and try again.

### What a query can and cannot do

The SQL comes from a model, so ragsearch treats it as untrusted: it can be wrong, and text in your data can try to steer it. Each query runs in its own in-memory DuckDB database, which is discarded afterwards, and is held by several independent checks:

1. **One `SELECT`.** Exactly one statement, and it must read: `SELECT`, `WITH ... SELECT`, `DESCRIBE data` or `SUMMARIZE data`. `INSERT`, `UPDATE`, `DELETE`, `CREATE`, `DROP`, `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`, `SET`, `EXPORT` and several statements in one call are refused, also when hidden behind comments.
2. **Only `data`.** The query's syntax tree may refer to the table `data` and its own CTEs, and to five table functions (`range`, `generate_series`, `unnest`, `json_each`, `json_tree`). `read_csv`, `read_parquet`, file names used as tables, DuckDB's system tables and settings are refused.
3. **A sandbox underneath.** DuckDB's external access and its local file system are switched off, extensions cannot be installed or loaded, there is no temporary directory, and the configuration is locked. Reading or writing a file or the network fails even for a query that got past the first two checks.
4. **Bounds.** The row limit, the timeout, and a 1 GB memory limit.

Your DataFrame is never changed: DuckDB scans it and has no way to write to it.

What the tool does not do: it does not restrict which columns or rows of the table the model can read. If the table holds data the agent's user must not see, do not offer the tool. A query can also use CPU for up to the timeout. See [ADR-0009](./adr/ADR-0009-structured-aggregation-readonly-sql.md) for the design.

To run a query from your own code with the same protections, use `ragsearch.sql.run_readonly_query(rag_engine.data, "SELECT ...")`.

## Limits

- Search is semantic only. For exact-match lookups ("claim CLM-1003"), filters, counts and aggregates over table columns, add the SQL tool described above (`include_sql=True`, tables only); without it they are not reliable.
- One engine covers one file.
- ChromaDB mode is not supported ([#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)); `as_tools()` raises `ValueError` for such an engine.
