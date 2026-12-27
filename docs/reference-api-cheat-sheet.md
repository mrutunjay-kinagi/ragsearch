# API Reference & Cheat Sheet

Complete contract and usage reference for ragsearch core APIs.

## Setup and Initialization

### `setup()`

Factory function to initialize a RAG engine with data and providers.

```python
from ragsearch import setup

setup(
  data_path: Path | str | list[Path | str],
  llm_api_key: str = None,
  use_chromadb: bool = False,
  chromadb_sqlite_path: str = None,
  chromadb_collection_name: str = None,
  embeddings_dir: str = None,
  cache_dir: str = None,
  chunking_strategy: ChunkingStrategy = None,
  reranker: Reranker = None,
  candidate_k: int = None,
  observability_max_events: int = 1000,
  embedding_provider: str | None = "cohere",
  embedding_model_name: str = None,
  embedding_api_key: str = None,
  embedding_base_url: str = None,
  llm_provider: str | None = "cohere",
  llm_model_name: str = None,
  llm_base_url: str = None,
  embedding_cache_id: str = None,
) -> RagSearchEngine
```

**Parameters:**

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `data_path` | Path, str or list | required | One structured (CSV/JSON/Parquet) or unstructured file, a folder of documents, a list of document paths (ADR-0016), or a list mixing documents, folders and tables (ADR-0019) |
| `include` / `exclude` | str or list[str] | None | Folder entries only: glob patterns a file must match, or must not match, against its path relative to the folder |
| `on_error` | str | "skip" | Folder or list: "skip" indexes the rest when a file fails and reports it in `ingestion_diagnostics["files"]`; "raise" stops at the first bad file |
| `max_embedding_tokens` | int | None | Refuse to index, before any embedding request, when the estimated tokens to embed exceed this |
| `llm_api_key` | str | None | LLM provider API key. Required for `cohere` and `openai`; not needed for `ollama` or when `llm_provider` is `None` |
| `embedding_provider` | str or None | "cohere" | Options: "cohere" (needs `pip install 'ragsearch[cohere]'`), "sentence_transformers", "openai", "ollama". `None` (or "none") builds an embedding-free engine: keyword and grep only, no key, no model download, no vector index or cache; `search()` defaults to keyword and semantic or hybrid raises `EmbeddingsNotConfiguredError` |
| `llm_provider` | str or None | "cohere" | Options: "cohere" (needs `pip install 'ragsearch[cohere]'`), "openai", "ollama". `None` builds a retrieval-only engine: `search()` works, `answer()` raises `LLMNotConfiguredError`, and no LLM key is needed |
| `use_chromadb` | bool | False | Use ChromaDB instead of FAISS; needs `pip install 'ragsearch[chromadb]'`. The file is indexed into the named collection and `search()`/`answer()` work as with FAISS |
| `chromadb_sqlite_path` | str | None | ChromaDB persistence directory (required when `use_chromadb=True`) |
| `chromadb_collection_name` | str | None | ChromaDB collection name (required when `use_chromadb=True`). The collection is replaced with a fresh index of `data_path` on every `setup()` call |
| `embeddings_dir` | str | None | Directory for embedding manifests and cache files |
| `cache_dir` | str or Path | None | Opt-in persistent index cache directory (ADR-0017): save the built index and reload it over unchanged sources, skipping parsing and embedding. Source or indexing-configuration changes rebuild, with the reason in `ingestion_diagnostics["index_cache"]`. Cannot be combined with `use_chromadb` |
| `chunking_strategy` | ChunkingStrategy | None | Chunking strategy. Default: 150-word windows with 30-word overlap for unstructured files, one chunk per row for structured files |
| `max_context_tokens` | int or None | 3000 | Cap on the estimated tokens of the sources `answer()` sends to the LLM; `None` disables it |
| `reranker` | Reranker | None | Optional result reranker. It receives `candidate_k` results and the first `top_k` of its answer are returned |
| `candidate_k` | int | None | How many results the reranker is given per search. Default: `top_k` without a reranker, `max(4 * top_k, 20)` with one. Never fewer than `top_k` |
| `search_mode` | str or None | None | Default mode of `search()` and `answer()`: "semantic", "keyword" or "hybrid". `None` means "semantic", or "keyword" for an embedding-free engine. See `engine.search` |
| `whole_document_context` | bool | True | `answer()` sends the whole source document for a chunked result when it fits the remaining context budget, instead of the matched chunk only; a document that does not fit falls back to its chunk. Pass False for chunk-only context |
| `observability_max_events` | int | 1000 | Max retained in-memory observability events |
| `embedding_model_name` | str | None | Provider-specific embedding model name (Cohere default: `embed-v4.0`) |
| `embedding_api_key` | str | None | Embedding-provider API key. Defaults to `llm_api_key` only when the providers match; required when they differ (except keyless `ollama` / `sentence_transformers`) |
| `embedding_base_url` | str | None | Optional embedding-provider base URL |
| `embedding_cache_id` | str | None | Explicit embedding cache identity, overriding the derived one (adapter class plus model name). For a custom model with no `model_name`/`model` attribute, or one model name behind two endpoints: cached embeddings and a `cache_dir` index are reused only while it is unchanged, and changing it re-embeds once. Keep it stable for one vector space; cannot be combined with `embedding_provider=None` |
| `llm_model_name` | str | None | Provider-specific chat model name (Cohere default: `command-a-03-2025`) |
| `llm_base_url` | str | None | Optional LLM base URL |

**Returns:** Initialized `RagSearchEngine` ready for queries.

**Notes:**
- `data_path` may be a `Path`, a string path, a folder of documents, a list of document paths, or a list mixing documents, folders and tables. A folder is read recursively; every result's citation names its file (relative to the folder, or to the entries' common parent for a multi-source list), and skipped files are reported in `engine.ingestion_diagnostics["files"]`. A multi-source engine also has `engine.sources` (every source with kind and record count) and `engine.tables` (each table's frame by SQL name; `{"data": frame}` for a single table).
- The parameter names above match the live public contract (`embedding_model_name`, `llm_model_name`, `embeddings_dir`).

**Example – Cohere (default):**

```python
from pathlib import Path

engine = setup(Path("data.csv"), llm_api_key="your-api-key")
```

**Example – Local embeddings:**
```python
from pathlib import Path

engine = setup(
  Path("data.csv"),
  llm_api_key="your-api-key",
  embedding_provider="sentence_transformers",
)
```

**Example – OpenAI provider:**
```python
from pathlib import Path

engine = setup(
  Path("data.csv"),
    llm_api_key="sk-...",
    embedding_provider="openai",
    llm_provider="openai",
  embedding_model_name="text-embedding-3-small",
  llm_model_name="gpt-4o-mini"
)
```

---

## Core Methods

### `engine.search(query, top_k=5, mode=None, source=None)`

Retrieve the top-k most relevant records for a query.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of results to return [default: 5]
- `mode` (str): `"semantic"`, `"keyword"` or `"hybrid"` [default: the engine's `search_mode`, which is `"semantic"` unless set in `setup()`, and `"keyword"` on an embedding-free engine, where `"semantic"` and `"hybrid"` raise `EmbeddingsNotConfiguredError`]
- `source` (str): only search this file, a source path as reported in citations or a glob such as `"*.pdf"` [default: every file]. An unknown source raises `ValueError` listing the files. `engine.source_paths()` lists the files in the index

| `mode` | Ranking | Embedding request | Score fields of a result |
|--------|---------|-------------------|--------------------------|
| `"semantic"` | Nearest embeddings | 1 | `similarity` |
| `"keyword"` | BM25 over the indexed text; only records containing a query word, so possibly fewer than `top_k` | none | `keyword_score`, `matched_by` (`["keyword"]`) |
| `"hybrid"` | Half similarity (rescaled over the candidates), half the share of the query the record contains; a record holding an identifier from the query comes first | 1 | `fusion_score`, `matched_by`, plus `similarity` and/or `keyword_score` for the rankings the record appeared in |

`similarity` is always the cosine similarity; a keyword-only hit has none. `keyword_score` is a BM25 score, unbounded and comparable only within one query. `fusion_score` runs from 0 to 1, and is above 1 only for a record that holds an identifier from the query. `matched_by` lists `"semantic"`, `"keyword"` or both. A reranker runs on the fused results. Use keyword or hybrid mode for exact identifiers and names (`"CLM-1003"`); the tokenizer and its limits are described in `ragsearch.lexical` and [ADR-0013](./adr/ADR-0013-hybrid-search.md).

```python
engine.search("CLM-1003", top_k=3, mode="hybrid")
```

**Returns:** `List[Dict]` with structure:

```python
[
  {
    "metadata": {
      "...original DataFrame columns except 'embedding'..."
    },
    "citation": {
      "record_id": 0,                    # Retrieved row/index identifier
      "source_path": "...",             # Optional source identifier
      "parser_name": "...",             # Optional parser identifier
      "excerpt": "Name: Smith | Age: 25 | ..."  # First 200 chars of the matched chunk (display only)
    },
    "similarity": 0.95                 # Cosine similarity; higher means more similar (semantic mode)
  },
  # ... more results
]
```

**Example:**
```python
results = engine.search("female passengers first class", top_k=5)
for result in results:
    print(f"Similarity: {result['similarity']:.2f}")
    print(f"Source: {result['citation']['source_path']}")
```

---

### `engine.answer(query, top_k=5)`

Generate a grounded answer to a question using retrieved sources.

**Parameters:**
- `query` (str): Question or prompt
- `top_k` (int): Number of sources to retrieve [default: 5]

**Returns:** `Dict[str, Any]` with structure:

```python
{
  "question": "female passengers first class?",
  "answer": "Based on the retrieved sources, female passengers in first...",
  "results": [
    # ... full search results (see above)
  ],
  "citations": [
    # ... citation objects only (see citation structure above)
  ],
  "context": "[1] source_path: public:titanic.csv...\\n\\n[2]...",  # Numbered sources sent to the LLM
  "context_sources": 5,          # How many source blocks were sent to the LLM
  "context_whole_documents": 0,  # How many blocks are a whole document, not a chunk
  "whole_document_context": True,
  "context_truncated": False,    # True when sources were dropped or cut to fit max_context_tokens
  "context_tokens_estimate": 1840
}
```

`context` contains the **full text** of each retrieved chunk, not the 200-char `excerpt`. For unstructured files (chunked by default), a result whose whole source document fits the remaining budget is sent as that document, once per document, marked `scope: full document`; a document that does not fit falls back to the matched chunk. Pass `whole_document_context=False` to `setup()` or to `answer()` for chunk-only context. Sources are added in score order up to `max_context_tokens` (default 3000; override per call with `answer(query, max_context_tokens=...)`), and `citations` lists only the sources that were sent.

**Example:**
```python
result = engine.answer("What happened to women on the Titanic?")
print(result["answer"])
for cit in result["citations"]:
    print(f"[{cit['record_id']}] {cit['excerpt'][:50]}...")
```

### `engine.as_tools(**options)`

Returns a `ragsearch.tools.RagSearchToolkit`: the engine as tools for an LLM agent. Full guide: [Using ragsearch as an agent tool](./agent-tools.md).

| Option | Default | Meaning |
| --- | --- | --- |
| `name_prefix` | `""` | Prepended to every tool name |
| `corpus_description` | file name, size, columns | What the data is, shown to the model |
| `include_answer` | `False` | Also offer an `answer` tool that uses the engine's LLM |
| `include_grep` | `True` | Offer the `grep` tool: exact-match lookups, with no embedding or LLM request |
| `full_source_paths` | `False` | Report full source paths instead of file names |
| `max_result_tokens` | `2000` | Cap on estimated tokens returned by one call (minimum 200) |
| `max_top_k` | `20` | Largest `top_k` a search may use |
| `max_calls` | `None` | Cap on calls per session |
| `max_total_result_tokens` | `None` | Cap on estimated result tokens per session |
| `max_call_log` | `1000` | Per-call records kept in `call_log` |
| `include_sql` | `False` | Tables only: also offer `query_table`, one read-only SQL `SELECT` over the table `data`. Needs `pip install 'ragsearch[sql]'` |
| `sql_max_rows` | `1000` | Row limit of one SQL query |
| `sql_timeout_seconds` | `10` | Time limit of one SQL query |

Tools: `search(query, top_k)`, `get_record(record_id, field, offset)`, `describe_index()`, `grep(pattern, field, ignore_case, regex, max_matches)` and, with `include_answer=True`, `answer(query, top_k)`.

| Member | Purpose |
| --- | --- |
| `anthropic_tools()`, `openai_tools()`, `specs` | Tool definitions |
| `call(name, arguments)`, `call_json(name, arguments)` | Run one tool; errors are returned as `{"error": {...}}` |
| `anthropic_tool_results(content)`, `openai_tool_messages(tool_calls)` | Run a model's tool calls and build the reply messages |
| `usage`, `call_log`, `estimated_cost(...)`, `reset_usage()` | Session totals, per-call records, cost estimate, new session |

### `ragsearch.sql.run_readonly_query(data, sql, *, max_rows=1000, timeout_seconds=10.0, memory_limit="1GB", threads=2)`

Runs one read-only `SELECT` over a DataFrame, visible to the query as the table `data`, in a locked-down in-memory DuckDB database (optional extra: `pip install 'ragsearch[sql]'`). This is what the toolkit's `query_table` tool calls.

```python
from ragsearch.sql import run_readonly_query

result = run_readonly_query(engine.data, "SELECT status, count(*) FROM data GROUP BY status")
result.columns       # ['status', 'count_star()']
result.rows          # [('approved', 4), ...]
result.truncated     # True when max_rows cut the result
```

Raises `ragsearch.sql.SqlQueryError` (`.kind` is `rejected`, `failed`, `timeout` or `resources`) and, without the extra, `MissingOptionalDependencyError`. `describe_table(data)` returns the `(column, DuckDB type)` pairs; `validate_query(data, sql)` checks a query without running it. Security model: [agent tools guide](./agent-tools.md).

---

## Evaluation and Benchmarking

### `run_regression_gates(engine, cases, thresholds)`

Run deterministic evaluation gates against test cases.

```python
from ragsearch.evaluation import run_regression_gates, EvaluationThresholds

summary = run_regression_gates(
    engine=engine,
    cases=[
        {
            "query": "female passengers",
            "top_k": 5,
            "min_results": 1,
            "min_citations": 1
        },
        # ... more cases
    ],
    thresholds=EvaluationThresholds(min_results=1, min_citations=1)
)
```

**Returns:**
```python
{
    "total_cases": 3,
    "passed_cases": 3,
    "failed_cases": 0,
    "pass": True,
    "results": [
        {
            "query": "...",
            "top_k": 5,
            "observed_results": 5,
            "observed_citations": 5,
            "expected_min_results": 1,
            "expected_min_citations": 1,
          "passed": True
        },
        # ... one per case
    ]
}
```

### `run_retrieval_eval(engine, cases, thresholds=None, k_values=(1, 3, 5), mode=None)`

Measure whether `search()` returns the right records. It makes no LLM calls: one embedding request per case (none in keyword mode). `mode` is passed to `search()`; run the same cases with `mode="semantic"` and `mode="hybrid"` to compare them. The summary reports the `mode` used.

```python
from ragsearch.evaluation import RetrievalThresholds, run_retrieval_eval

summary = run_retrieval_eval(
    engine,
    cases=[
        {"query": "Why was the windshield claim denied?", "expected_text": "policy has no glass coverage"},
        {"query": "lost luggage", "expected_record_ids": [6]},
    ],
    thresholds=RetrievalThresholds(min_hit_rate=0.9, min_mrr=0.5),
    k_values=(1, 3, 5),
)
```

A result is correct when it contains any `expected_text` phrase (a string or a list of alternatives, compared ignoring case and whitespace) or its record id is in `expected_record_ids`. For a chunked document only the chunk's own text is compared. Prefer `expected_text`: record ids change when chunking changes.

**Returns:**
```python
{
    "total_cases": 2,
    "k_values": [1, 3, 5],
    "hit_rate": {"1": 0.5, "3": 1.0, "5": 1.0},   # share of cases with a correct result in the top k
    "mrr": 0.75,                                  # mean of 1/rank of the first correct result
    "mean_result_tokens": 118.5,                  # estimated tokens of the results per query
    "mean_latency_ms": 212.4,
    "embedding_requests": 2,
    "llm_requests": 0,
    "missed_queries": [],
    "thresholds": {"min_hit_rate": 0.9, "min_mrr": 0.5},
    "pass": True,                                 # hit_rate at the largest k and mrr meet the thresholds
    "results": [
        {
            "query": "...",
            "first_hit_rank": 2,                  # None when no correct result was retrieved
            "reciprocal_rank": 0.5,
            "retrieved_record_ids": [4, 2, 7, 0, 1],
            "result_tokens": 121,
            "latency_ms": 198.2
        },
        # ... one per case
    ]
}
```

CLI: `python -m ragsearch.evaluation --engine-factory module.factory --cases cases.json --retrieval [--k 1,3,5] [--min-hit-rate 0.9] [--min-mrr 0.5] [--mode semantic|keyword|hybrid] [--summary-only]`.

### `run_agent_eval(target, tasks, model, ...)`

Run each task through a model in a tool loop over the agent toolkit. Full guide: [Evaluating an agent that uses ragsearch](./agent-evaluation.md).

```python
from ragsearch.agent_eval import AgentEvalThresholds, AnthropicMessagesModel, run_agent_eval

report = run_agent_eval(
    engine,                                   # or a RagSearchToolkit, or a callable returning one
    tasks=[{"question": "Why was the windshield claim denied?", "expected_text": "no glass coverage"}],
    model=AnthropicMessagesModel(model="<model id>"),   # reads ANTHROPIC_API_KEY; no default model
    max_cost_usd=0.50, input_per_million=..., output_per_million=...,   # your model's current prices
    thresholds=AgentEvalThresholds(min_success_rate=0.8, max_tool_error_rate=0.2),
)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `target` | required | An engine, a `RagSearchToolkit`, or a callable returning a toolkit. Each task gets fresh usage |
| `tasks` | required | Dicts with `question` (or `query`) and any of `expected_text`, `expected_record_ids`, `expected_tools`, `forbidden_tools`, `max_tool_calls` |
| `model` | required | `AnthropicMessagesModel(model, client=None, api_key_env="ANTHROPIC_API_KEY", max_tokens=4096, request_options=None)`, `OpenAIChatCompletionsModel(model, client=None, api_key_env="OPENAI_API_KEY", base_url=None, max_completion_tokens=None, system_role="system", request_options=None)`, `ScriptedModel(script, scripts=None, tokens_per_request=None)`, or an `AgentModel` subclass |
| `thresholds` | `AgentEvalThresholds(0.0, 1.0)` | `min_success_rate`, `max_tool_error_rate` |
| `system_prompt` | `DEFAULT_SYSTEM_PROMPT` | Instructions for the agent under test |
| `max_turns` | `8` | Model requests per task |
| `max_cost_usd`, `max_total_tokens` | `None` | Run-wide spending limit, checked before each model request. A provider run needs one |
| `allow_unguarded` | `False` | Run a provider model with no limit |
| `input_per_million`, `output_per_million` | `None` | USD per million tokens, for `estimated_cost` and `max_cost_usd` |
| `toolkit_options` | `None` | Options for `engine.as_tools()` when `target` is an engine |
| `max_consecutive_errors` | `3` | Stop the run after this many tasks in a row end with a provider error |

**Returns** `model`, `system_prompt`, `total_tasks`, `tasks_run`, `tasks_not_run`, `passed_tasks`, `failed_tasks`, `task_success_rate`, `mean_turns`, `mean_tool_calls`, `tool_calls`, `tool_errors`, `tool_error_rate`, `tool_result_tokens`, `model_requests`, `input_tokens`, `output_tokens`, `total_tokens`, `tokens_estimated`, `embedding_requests`, `toolkit_llm_requests`, `estimated_cost` (`{input, output, total}` or `None`), `prices_per_million`, `stop_reasons`, `guards`, `stopped`, `stopped_reason`, `failed_questions`, `thresholds`, `pass`, and `results`: one record per task with `question`, `passed`, `stop_reason` (`answered`, `max_turns`, `budget_exhausted`, `cost_guard`, `error`), `expectations`, `answer`, `turns`, `tool_calls` (`turn`, `name`, `arguments`, `error_type`, `result_tokens`), `tool_call_count`, `tool_errors`, `tool_result_tokens`, `retrieved_record_ids`, `input_tokens`, `output_tokens`, `tokens_estimated`, `estimated_cost`, `provider_stop_reason`, `latency_ms`, and `error` when a request raised.

CLI: `python -m ragsearch.agent_eval --engine-factory module.factory --cases tasks.json --provider anthropic|openai|scripted [--model ID] [--script script.json] [--max-cost-usd 0.5 --input-price P --output-price P | --max-total-tokens N | --no-spending-guard] [--max-turns 8] [--min-success-rate 0.8] [--max-tool-error-rate 0.2] [--output report.json] [--summary-only]`. Exit codes: 0 pass, 1 thresholds not met, 3 run stopped by a guard. `python -m ragsearch.evaluation agent ...` is the same command.

### `generate_eval_cases(engine, llm_client=None, n=20, seed=0, ...)`

Ask an LLM to write a question and a short answer for sampled records. One LLM request per attempted record, at most `max_llm_requests` (default `2 * n`). Synthetic questions are easier than real ones: review them.

```python
from ragsearch.eval_generation import generate_eval_cases

generated = generate_eval_cases(engine, n=20, seed=0)   # llm_client=... for a retrieval-only engine
generated["cases"]   # [{"query": ..., "expected_text": ..., "expected_record_ids": [...]}, ...]
```

Other options: `max_llm_requests`, `min_passage_chars=80`, `max_passage_chars=4000`, `max_answer_chars=200`, `drop_leaky=True`, `prompt_template`. **Returns** `cases`, `requested`, `generated`, `eligible_records`, `llm_requests`, `estimated_input_tokens`, `estimated_output_tokens`, `skipped` (`llm_error`, `parse_failed`, `answer_not_in_passage`, `answer_too_long`, `leaks_answer`, `duplicate`) and `seed`.

CLI: `python -m ragsearch.eval_generation --engine-factory module.factory --output cases.json [--n 20] [--seed 0] [--max-llm-requests N] [--llm-factory module.function] [--keep-leaky] [--force]`. `python -m ragsearch.evaluation generate ...` is the same command.

---

## Engine Attributes

### Get Indexing Diagnostics

```python
diag = engine.indexing_diagnostics
print(f"Total records: {diag['total_records']}")
print(f"Embedded: {diag['embedded_records']}")
print(f"Reused (cached): {diag['reused_records']}")
print(f"New: {diag['new_records']}")
print(f"Changed: {diag['changed_records']}")
```

### Access Observability Events

```python
for event in engine.observability_events[-5:]:  # Last 5
    print(f"{event['stage']}: {event['event']}")
    print(f"Payload: {event['payload']}")
```

**Event stages:** `indexing`, `retrieval`, `generation`

---

## Common Patterns

### Batch Evaluation

```python
test_queries = [
    "female passengers",
    "first class",
    "survival outcomes"
]
for query in test_queries:
    result = engine.answer(query, top_k=3)
    print(f"{query}: {len(result['citations'])} sources")
```

### Save and Load Results

```python
import json
result = engine.answer("...")
json.dump(result, open("answer.json", "w"))
```

### Benchmark Tracking

The evaluation CLI prints a JSON summary to stdout. Dedicated benchmark runner scripts in this repository may persist summaries and history under `.benchmarks/`.

See [Benchmark Interpretation](./benchmark-interpretation.md) for details.

---

**See also:** [Quickstart Guide](./quickstart.md) | [Cookbook](./cookbook-dataset-analytics.md) | [Troubleshooting](./troubleshooting.md) | [Benchmark Guide](./benchmark-interpretation.md)
