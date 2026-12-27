# Using ragsearch as an agent tool

An agent (Claude, GPT or a local model running in a tool loop) is already an LLM. It does not need ragsearch to write the answer. It needs retrieval it can call, results small enough for its context, and errors it can read. `engine.as_tools()` gives it that.

The examples below continue from the [Quickstart](./quickstart.md): `rag_engine` is the engine that `setup()` returned for `insurance_claims.csv`.

## The toolkit

```python
toolkit = rag_engine.as_tools()

print([tool["name"] for tool in toolkit.anthropic_tools()])
# ['search', 'get_record', 'describe_index', 'grep']

result = toolkit.call("search", {"query": "water damage from a burst pipe", "top_k": 2})
for row in result["results"]:
    print(row["record_id"], row["score"], row["fields"]["claim_id"])

print(toolkit.call("get_record", {"record_id": 99}))
# {'error': {'type': 'not_found', 'message': 'There is no record 99.', 'hint': '...'}}
```

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search` | `query`, `top_k` (default 5), `mode` (default `hybrid`) | The most relevant records, best first, each with `record_id`, `score` and `matched_by` |
| `get_record` | `record_id`, optional `field` and `offset` | One full record, or one slice of a long value |
| `describe_index` | none | The source, the record count and, for tables, the columns and their types |
| `grep` | `pattern`, optional `field`, `ignore_case`, `regex`, `max_matches` | The records that contain an exact string, in record order, each with `record_id`, `field` and a snippet. See [Exact-match lookups](#exact-match-lookups-with-grep) |
| `answer` | `query`, `top_k` | An answer written by the engine's own LLM, with citations. Only with `as_tools(include_answer=True)` |
| `query_table` | `sql` | The rows of one read-only SQL query over the table or tables. Only with `as_tools(include_sql=True)`; see "Filters, counts and aggregates with SQL" below |

A record from a table (CSV, JSON, Parquet) has `fields`, the row's columns. A record from a document (PDF, DOCX, HTML, Markdown, text) is a passage: it has `text`, `source` (the file name) and `chunk_index`, and `get_record` adds `prev_record_id` and `next_record_id` so the model can read on either side of a hit.

Every value is plain JSON. Missing values (`NaN`, `NaT`, `None`) become `null`, and dates become ISO strings.

## Search modes

The `search` tool takes an optional `mode`. The model chooses it per call; the tool description tells it when to use each.

| `mode` | How it matches | Use it for | Embedding request |
| --- | --- | --- | --- |
| `hybrid` (default) | Meaning and exact words, combined in one score | Most queries | 1 |
| `keyword` | Exact words only (BM25) | An identifier, code, number or name, such as `CLM-1003` | none |
| `semantic` | Meaning only (embeddings) | A question or description whose wording may differ from the data | 1 |

A search result looks like this:

```json
{
  "mode": "hybrid",
  "results": [
    {"record_id": 2, "score": 1.0, "matched_by": ["semantic", "keyword"], "fields": {"claim_id": "CLM-1003", "...": "..."}},
    {"record_id": 5, "score": 0.4919, "matched_by": ["semantic"], "fields": {"claim_id": "CLM-1006", "...": "..."}}
  ]
}
```

- `matched_by` says how each hit was found: `semantic` (close in meaning), `keyword` (it contains query words), or both.
- `score` is the value that ordered the results, and it depends on the mode: the cosine similarity in `semantic` mode, the BM25 score in `keyword` mode, and in `hybrid` mode the fused score: half is the similarity, rescaled so that the closest candidate has 1, and half is the share of the query's words that the record contains. 1.0 means "the closest record, and it holds the whole query"; 0.5 means one of the two. Compare scores only within one result list.
- In `hybrid` mode a record that holds an identifier from the query comes first, whatever its similarity. An identifier is a query word with a digit in it that is found in at most three records (or 0.1% of them, if that is more): `CLM-1003`, `4.2.1`, an order number. So "What is the status of CLM-1003?" returns that claim first.
- Keyword mode returns only records that contain a query word, so it can return fewer than `top_k` results, or none.

Keyword matching works on whole words, lower-cased. English function words in the query (`the`, `in`, `of`, `was`, ...) are ignored unless the query holds nothing else. `CLM-1003`, `v0.2.0` and `a_b` are each one word and are also found by their parts, so `1003` finds `CLM-1003` (and `INV-1003`). There is no stemming and no prefix matching: `claim` does not find `claims`, and `CLM-10` does not find `CLM-1003`. A word found in more than half of the records is ignored, because it cannot tell records apart.

Set the tool's default with `as_tools(search_mode="semantic")`. It is separate from the engine's own `search_mode`, which `engine.search()` and the `answer` tool use and which defaults to `semantic` (see the [API cheat sheet](./reference-api-cheat-sheet.md)).

On an embedding-free engine (`setup(..., embedding_provider=None)`, keyword and grep only) the tool defaults to `keyword`, its description says the index is keyword-only, and a `semantic` or `hybrid` call returns an `embeddings_not_configured` error object explaining how to enable embeddings. `describe_index` reports `"embedding_free": true` and `"search_modes": ["keyword"]`.

## Weak results

Embedding search always returns `top_k` results, even when nothing in the data fits. When the results look weak, the search result says so, and the model can change course instead of answering from irrelevant records:

```json
{
  "mode": "hybrid",
  "results": ["..."],
  "weak_results": true,
  "weak_reason": "no_keyword_overlap_low_similarity",
  "hint": "These results may be irrelevant: none contains a query word and the similarity is low. Rephrase, use mode='keyword' for an exact name or id, or conclude that the data does not contain this."
}
```

| `weak_reason` | When |
| --- | --- |
| `no_keyword_match` | `keyword` mode found no record containing a query word |
| `only_common_words` | `keyword` mode returned nothing because every query word that is in the data is in more than half of the records, which keyword ranking ignores. The hint says the words are present and suggests a more specific word, `hybrid` mode or `grep` |
| `no_keyword_overlap_low_similarity` | No returned record contains a query word (a word found in more than half of the records counts only when every query word is in the data), and the best cosine similarity is below `weak_similarity_threshold` (default 0.3) |
| `no_keyword_overlap_flat_similarity` | No returned record contains a query word, at least three were returned, and their similarities differ by less than `weak_similarity_spread` (default 0.02): none stands out |
| `no_results` | Nothing was returned in `semantic` or `hybrid` mode |

The check makes no LLM or embedding request. The results are still returned; the flag is advice. Tune it with `as_tools(weak_similarity_threshold=..., weak_similarity_spread=...)`; pass `None` to switch a rule off.

Know its limits before you rely on it:

- **Similarities are lower for Cohere after 0.3.0.** Queries are now embedded as `search_query` instead of `search_document`. On the cookbook's support tickets with `embed-v4.0`, the right ticket's similarity fell from 0.45 to 0.39 on average. The default threshold of 0.3 still separated the two kinds there: the ten on-topic questions scored 0.31 or more and two off-topic ones 0.08 and 0.26. That is twelve questions on one table, and 0.31 is close to the threshold; look at your own scores.
- **The thresholds depend on the embedding model.** Cosine similarity ranges differ between models. The default of 0.3 is a starting point, not a measured value. Some models rarely score below 0.7; for them the threshold rule never fires and only the spread rule can. Look at the `score` values your model gives for good and bad queries (use `mode="semantic"`), then set the threshold between them.
- **It can flag good results.** A correct record found by paraphrase alone, with no word in common with the query and a low similarity, is flagged. So are several equally relevant records that share no word with the query (they look "flat").
- **It can miss bad results.** A wrong record that shares one uncommon word with the query is not flagged.
- A result in `keyword` mode always contains a query word, so only an empty keyword result is flagged.

## Exact-match lookups with grep

`search` in `keyword` or `hybrid` mode matches whole words and ranks the results. `grep` is for what that misses: any exact substring or pattern, such as part of an identifier (`CLM-10`), a quoted phrase, or a value in one named column. It returns every record that contains the string, in record order. It scans the indexed records and makes no embedding or LLM request, so it costs nothing but the tokens of its result. Its description tells the model to use it when it knows the characters to look for, and `search` for topics and questions.

```python
toolkit = rag_engine.as_tools()

found = toolkit.call("grep", {"pattern": "clm-1003"})
for match in found["matches"]:
    print(match["record_id"], match["field"], match["snippet"])
# 2 claim_id CLM-1003
print(found["total_matches"], found["records_matched"])
# 1 1

codes = toolkit.call("grep", {"pattern": r"CLM-100[12]\b", "regex": True, "field": "claim_id"})
print([match["snippet"] for match in codes["matches"]])
# ['CLM-1001', 'CLM-1002']
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `pattern` | required | The text to find, at most 200 characters. Leading and trailing spaces are ignored |
| `field` | all | For a table, search only this column. For a document the only field is `text`, the passage text |
| `ignore_case` | `true` | Match upper and lower case alike |
| `regex` | `false` | `false`: `pattern` is a literal substring. `true`: a Python regular expression, with the limits below |
| `max_matches` | 20 | How many matches to return, at most 100 |

A match is one field of one record that contains the pattern. Each has `record_id`, `field`, and a `snippet`: the first occurrence with about 60 characters on each side, on one line, with `...` where text was left out. `offset` is the position of that occurrence in a text value, which `get_record(record_id, field=..., offset=...)` can read from, and `occurrences` is given when the value contains the pattern more than once. `total_matches` and `records_matched` count everything found; matches beyond `max_matches`, or beyond the per-call token cap, are counted in `omitted`. When nothing matches, `matches` is empty and a `hint` suggests `search`.

For a table, every column is searched. Numbers, booleans and dates match as the text `get_record` shows (`4500`, `true`, `2026-02-10T00:00:00`); missing values never match. A table row that was split into chunks is reported once, at its first chunk. For a document, each passage's text is searched; file names and metadata are not.

The scan reads every record, so its time grows with the size of the data. There is no keyword index.

### Regular expressions

The pattern is written by a model, and Python's `re` module has no timeout: a backtracking pattern such as `(a+)+$` can run for hours. So `grep` is literal unless `regex` is true, and in regex mode:

- Backreferences, and a quantifier or alternation inside a repeated group (`(a+)+`, `(a|ab)*`), are rejected.
- A pattern's estimated work is limited: one open-ended quantifier (`*`, `+`, `{n,}`) with a long pattern, or two with a short one. `\w+@\w+\.com` and `\w+\s{1,3}\w+` are accepted; `\w+\s+\w+\s+\w+` is rejected. The error's hint says how to rewrite the pattern.
- A repeat of something that can match nothing (`(?:){9}`), and a lookahead longer than 50 characters (`(?=.*x)`), are rejected.
- A pattern that matches the empty string, or only a position (`\b`), is rejected.
- Text is scanned in overlapping windows of 400 characters. A match up to 200 characters long is always found; a longer one can be missed or cut short. `$` matches only at the real end of the text.
- The scan stops after 2 seconds with an error that tells the model to simplify the pattern or name a `field`. The deadline is checked between windows; the slowest accepted patterns measured take about 0.3 seconds on one window.

A refused pattern returns `invalid_arguments` with a hint; it does not raise. These limits bound the time a pattern can take; they do not prove it linear. To leave the tool out, use `as_tools(include_grep=False)`.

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

### LangChain and the OpenAI Agents SDK

Two runnable examples wrap the toolkit for agent frameworks, offline by default and with the live agent (the part that needs a provider key) behind an explicit `--live` flag. Neither framework is a ragsearch dependency; each wrapper is a few lines over `toolkit.specs`, so budgets, usage tracking and structured errors carry over unchanged.

- [`examples/langchain_tools.py`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/examples/langchain_tools.py) builds a LangChain `StructuredTool` per spec, passing the JSON Schema through as `args_schema` and routing calls to `toolkit.call`. Without `langchain-core` installed it prints the definitions and dispatches the same search through the toolkit.
- [`examples/openai_agents_tools.py`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/examples/openai_agents_tools.py) builds an Agents SDK `FunctionTool` per spec, with the schema as `params_json_schema` and `strict_json_schema=False` (ragsearch schemas have optional arguments, which strict mode forbids), routing the model's JSON argument string to `toolkit.call_json`. Without `openai-agents` installed it dispatches a scripted call through `openai_tool_messages()` instead.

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
| `invalid_arguments` | A missing, unknown or wrongly typed argument; a `grep` pattern that is refused; for `query_table`, SQL that is refused, fails or times out |
| `unknown_tool` | No tool with that name; the hint lists the tools |
| `not_found` | No record with that id; the hint gives the valid range |
| `budget_exhausted` | A session budget is used up |
| `embeddings_not_configured` | `semantic` or `hybrid` search on an embedding-free index; the hint says to retry with `mode="keyword"` or rebuild with an embedding provider |
| `tool_failed` | The embedding provider, the LLM or the index raised an error |

Bad options to `as_tools()` itself raise `ValueError`.

## Several engines in one agent

Give each toolkit a prefix and a one-line description of its data, then pass all the definitions to the model. The helpers skip tools that are not theirs, so their results can be concatenated.

```python
claims = rag_engine.as_tools(name_prefix="claims_", corpus_description="insurance claims filed this year")
print([tool["name"] for tool in claims.anthropic_tools()])
# ['claims_search', 'claims_get_record', 'claims_describe_index', 'claims_grep']
```

## Without an LLM

An agent that reads the search results itself does not need ragsearch's own LLM. Build the engine with `setup(data_path, llm_provider=None, embedding_api_key=...)`: no LLM client is created and no LLM key is needed. `as_tools()` works as usual; `include_answer=True` is refused for such an engine.

To give the same tools to an agent you do not write yourself, see [Serving an index over MCP](./mcp-server.md).

## Filters, counts and aggregates with SQL

Semantic search finds rows by meaning. It cannot count them, filter on a column exactly, sort or aggregate. When the index holds a table (CSV, JSON, Parquet), alone or beside documents in a multi-source index, `include_sql=True` adds a `query_table` tool that runs one read-only SQL query over the table or tables, joins included. A single table is named `data`; in a multi-source index each table is named from its file (`claims.csv` becomes `claims`, collisions numbered in list order), one table beside documents also answers to `data`, and several tables have no `data` alias. `describe_index` lists every source with its kind, record count, SQL table name and columns. It needs the optional `sql` extra, which installs [DuckDB](https://duckdb.org):

```bash
pip install 'ragsearch[sql]'
```

```py
toolkit = rag_engine.as_tools(include_sql=True)

print([tool["name"] for tool in toolkit.anthropic_tools()])
# ['search', 'get_record', 'describe_index', 'grep', 'query_table']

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
| `include_sql` | `False` | Offer `query_table`. Raises `ValueError` for an engine with no table, or when the extra is not installed |
| `sql_max_rows` | 1000 | A query that produces more rows is stopped there |
| `sql_timeout_seconds` | 10 | A query that runs longer is interrupted |

A query that is refused, fails, or runs out of time comes back as an `invalid_arguments` error with DuckDB's message and a hint, so the model can correct it and try again.

### What a query can and cannot do

The SQL comes from a model, so ragsearch treats it as untrusted: it can be wrong, and text in your data can try to steer it. Each query runs in its own in-memory DuckDB database, which is discarded afterwards, and is held by several independent checks:

1. **One `SELECT`.** Exactly one statement, and it must read: `SELECT`, `WITH ... SELECT`, `DESCRIBE <table>` or `SUMMARIZE <table>`. `INSERT`, `UPDATE`, `DELETE`, `CREATE`, `DROP`, `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`, `SET`, `EXPORT` and several statements in one call are refused, also when hidden behind comments.
2. **Only the registered tables.** The query's syntax tree may refer to the index's tables (`data` for a single table, the named tables of a multi-source index) and its own CTEs, and to five table functions (`range`, `generate_series`, `unnest`, `json_each`, `json_tree`). `read_csv`, `read_parquet`, file names used as tables, DuckDB's system tables and settings are refused.
3. **A sandbox underneath.** DuckDB's external access and its local file system are switched off, extensions cannot be installed or loaded, there is no temporary directory, and the configuration is locked. Reading or writing a file or the network fails even for a query that got past the first two checks.
4. **Bounds.** The row limit, the timeout, and a 1 GB memory limit. Because DuckDB cannot be interrupted while it plans a query or inside one function call, the query text is limited to 10,000 characters, subqueries in expressions and lambdas may nest 8 levels deep, and functions whose cost in one call is unbounded are refused (`repeat`, `rpad`, `lpad`, `levenshtein` and the other edit-distance functions).

Your DataFrame is never changed: DuckDB scans it and has no way to write to it.

What the tool does not do: it does not restrict which columns or rows of the table the model can read. If the table holds data the agent's user must not see, do not offer the tool. A query can also use CPU for up to the timeout, and the timeout is not a hard bound: the limits in point 4 keep the phases that cannot be interrupted short, but one function call on a very large generated value (sorting a list of a hundred million numbers) can still run several seconds past it. The memory limit covers DuckDB; turning a very large value into JSON can use about as much again. If you need hard bounds, run the toolkit in a process you can kill. See [ADR-0009](./adr/ADR-0009-structured-aggregation-readonly-sql.md) for the design.

To run a query from your own code with the same protections, use `ragsearch.sql.run_readonly_query(rag_engine.data, "SELECT ...")` for one table as `data`, or `run_readonly_query(rag_engine.tables, "SELECT ...")` for a multi-source engine's named tables.

## Limits

- Exact identifiers and names are found in `keyword` and `hybrid` mode ([ADR-0013](./adr/ADR-0013-hybrid-search.md)), by whole words only: no stemming, prefix or fuzzy matching.
- `grep` finds any exact substring or pattern, including part of an identifier or a quoted phrase, but it scans every record and does not rank by relevance. In a document it searches each passage on its own, so a phrase that runs from one passage into the next is not found.
- Filters, counts and aggregates over table columns ("how many claims were denied") need the SQL tool described above (`include_sql=True`, and at least one table in the index). Without it they are not reliable.
- One engine covers one file, one folder of documents, or a list mixing documents, a folder and tables. `describe_index` lists the sources with their kinds and record counts, and `search` and `grep` take an optional `source` (a file path as reported in results, or a glob such as `*.pdf`) to narrow to part of the index; an unknown `source` is a structured error listing the files. A table inside a folder joins only when named in the list.
- The toolkit works the same on a ChromaDB-backed engine (`setup(..., use_chromadb=True)`) as on the default FAISS backend.
