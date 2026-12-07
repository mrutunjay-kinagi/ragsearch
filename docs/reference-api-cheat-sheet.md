# API Reference & Cheat Sheet

Complete contract and usage reference for ragsearch core APIs.

## Setup and Initialization

### `setup()`

Factory function to initialize a RAG engine with data and providers.

```python
from ragsearch import setup

setup(
  data_path: Path,
  llm_api_key: str = None,
  use_chromadb: bool = False,
  chromadb_sqlite_path: str = None,
  chromadb_collection_name: str = None,
  embeddings_dir: str = None,
  chunking_strategy: ChunkingStrategy = None,
  reranker: Reranker = None,
  observability_max_events: int = 1000,
  embedding_provider: str = "cohere",
  embedding_model_name: str = None,
  embedding_api_key: str = None,
  embedding_base_url: str = None,
  llm_provider: str | None = "cohere",
  llm_model_name: str = None,
  llm_base_url: str = None,
) -> RagSearchEngine
```

**Parameters:**

| Parameter | Type | Default | Notes |
|-----------|------|---------|-------|
| `data_path` | Path | required | Structured (CSV/JSON/Parquet) or supported unstructured file path |
| `llm_api_key` | str | None | LLM provider API key. Required for `cohere` and `openai`; not needed for `ollama` or when `llm_provider` is `None` |
| `embedding_provider` | str | "cohere" | Options: "cohere", "sentence_transformers", "openai", "ollama" |
| `llm_provider` | str or None | "cohere" | Options: "cohere", "openai", "ollama". `None` builds a retrieval-only engine: `search()` works, `answer()` raises `LLMNotConfiguredError`, and no LLM key is needed |
| `use_chromadb` | bool | False | Use ChromaDB instead of FAISS; needs `pip install 'ragsearch[chromadb]'` (`search()`/`answer()` currently fail in this mode, [#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)) |
| `embeddings_dir` | str | None | Directory for embedding manifests and cache files |
| `chunking_strategy` | ChunkingStrategy | None | Chunking strategy. Default: 150-word windows with 30-word overlap for unstructured files, one chunk per row for structured files |
| `max_context_tokens` | int or None | 3000 | Cap on the estimated tokens of the sources `answer()` sends to the LLM; `None` disables it |
| `reranker` | Reranker | None | Optional result reranker |
| `search_mode` | str | "semantic" | Default mode of `search()` and `answer()`: "semantic", "keyword" or "hybrid". See `engine.search` |
| `observability_max_events` | int | 1000 | Max retained in-memory observability events |
| `embedding_model_name` | str | None | Provider-specific embedding model name (Cohere default: `embed-v4.0`) |
| `embedding_api_key` | str | None | Embedding-provider API key. Defaults to `llm_api_key` only when the providers match; required when they differ (except keyless `ollama` / `sentence_transformers`) |
| `embedding_base_url` | str | None | Optional embedding-provider base URL |
| `llm_model_name` | str | None | Provider-specific chat model name (Cohere default: `command-a-03-2025`) |
| `llm_base_url` | str | None | Optional LLM base URL |

**Returns:** Initialized `RagSearchEngine` ready for queries.

**Notes:**
- `setup()` currently enforces `data_path` as a `Path` object.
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

### `engine.search(query, top_k=5, mode=None)`

Retrieve the top-k most relevant records for a query.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of results to return [default: 5]
- `mode` (str): `"semantic"`, `"keyword"` or `"hybrid"` [default: the engine's `search_mode`, which is `"semantic"` unless set in `setup()`]

| `mode` | Ranking | Embedding request | Score fields of a result |
|--------|---------|-------------------|--------------------------|
| `"semantic"` | Nearest embeddings | 1 | `similarity` |
| `"keyword"` | BM25 over the indexed text; only records containing a query word, so possibly fewer than `top_k` | none | `keyword_score`, `matched_by` (`["keyword"]`) |
| `"hybrid"` | Reciprocal rank fusion (k=60) of both rankings | 1 | `fusion_score`, `matched_by`, plus `similarity` and/or `keyword_score` for the rankings the record appeared in |

`similarity` is always the cosine similarity; a keyword-only hit has none. `keyword_score` is a BM25 score, unbounded and comparable only within one query. `fusion_score` is the RRF score (at most 2/61). `matched_by` lists `"semantic"`, `"keyword"` or both. A reranker runs on the fused results. Use keyword or hybrid mode for exact identifiers and names (`"CLM-1003"`); the tokenizer and its limits are described in `ragsearch.lexical` and [ADR-0013](./adr/ADR-0013-hybrid-search.md).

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
  "context_sources": 5,          # How many results were sent to the LLM
  "context_truncated": False,    # True when sources were dropped or cut to fit max_context_tokens
  "context_tokens_estimate": 1840
}
```

`context` contains the **full text** of each retrieved chunk, not the 200-char `excerpt`. For unstructured files (chunked by default) that is the matched chunk rather than the whole source document. Sources are added in score order up to `max_context_tokens` (default 3000; override per call with `answer(query, max_context_tokens=...)`), and `citations` lists only the sources that were sent.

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
| `full_source_paths` | `False` | Report full source paths instead of file names |
| `max_result_tokens` | `2000` | Cap on estimated tokens returned by one call (minimum 200) |
| `max_top_k` | `20` | Largest `top_k` a search may use |
| `max_calls` | `None` | Cap on calls per session |
| `max_total_result_tokens` | `None` | Cap on estimated result tokens per session |
| `max_call_log` | `1000` | Per-call records kept in `call_log` |

| Member | Purpose |
| --- | --- |
| `anthropic_tools()`, `openai_tools()`, `specs` | Tool definitions |
| `call(name, arguments)`, `call_json(name, arguments)` | Run one tool; errors are returned as `{"error": {...}}` |
| `anthropic_tool_results(content)`, `openai_tool_messages(tool_calls)` | Run a model's tool calls and build the reply messages |
| `usage`, `call_log`, `estimated_cost(...)`, `reset_usage()` | Session totals, per-call records, cost estimate, new session |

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
