# ragsearch

[![CI](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml)

`ragsearch` gives LLM agents search tools over your own files. Point it at a CSV, JSON or Parquet table, or a PDF, DOCX, HTML, Markdown or text document; it embeds and indexes the content, and an agent can then search it, read records in full and cite what it found. It also works as a classic Retrieval-Augmented Generation (RAG) library: `answer()` retrieves the relevant sources and has an LLM write a grounded, cited answer.

> **Known issues:** a few features are still being fixed. See [Known limitations](./docs/troubleshooting.md#known-limitations) before you start.

## Three ways to use it

| You have | Use | Where |
|---|---|---|
| An agent you write yourself (Anthropic, OpenAI or a local model) | `engine.as_tools()`: tool definitions, a dispatcher, token budgets and usage tracking | [Use it as an agent tool](#use-it-as-an-agent-tool) |
| An agent you don't write (Claude Code, Claude Desktop, other MCP clients) | `ragsearch-mcp ./file.csv`: the same tools over the Model Context Protocol | [Serving an index over MCP](./docs/mcp-server.md) |
| An application that needs answers, not tools | `engine.search()` and `engine.answer()` | [Basic usage](#basic-usage) |

```python
import os
from pathlib import Path

from ragsearch import setup

# Search only: no LLM client is built and no LLM key is needed.
engine = setup(
    Path("samples/quickstart/insurance_claims.csv"),
    llm_provider=None,
    embedding_api_key=os.environ["COHERE_API_KEY"],
)
toolkit = engine.as_tools(max_result_tokens=2000)

tool_definitions = toolkit.anthropic_tools()  # or toolkit.openai_tools()
result = toolkit.call("search", {"query": "Which claims involve water damage?", "top_k": 3})
```

## What makes ragsearch different

- **Built for agents.** Tool results are plain JSON and capped in size, so one call cannot flood the agent's context. Failures come back as error objects with a hint, so the agent can recover. Every call is counted: tokens, requests and estimated cost.
- **One library for tables and documents.** Structured data and unstructured documents sit behind the same `setup()` call and the same tools.
- **Citations everywhere.** Every result and every answer points back to the source record, file and parser, so you can check what the model saw.
- **Measurable.** Retrieval can be scored (hit rate, MRR, tokens returned) without a single LLM call, and answers can be gated in CI. Diagnostics and observability events show what happened inside a run.
- **Small.** No server to run and no framework to adopt: an in-memory FAISS index, an embedding cache on disk, and your choice of provider.

## New in 0.3.0

- **Agent toolkit:** `engine.as_tools()` with `search`, `get_record`, `describe_index` and `grep`, in Anthropic and OpenAI formats, with per-call and per-session budgets.
- **Hybrid search:** semantic, keyword (BM25) and hybrid modes, so exact identifiers such as `CLM-1003` are found; weak results are flagged.
- **SQL tool for tables:** `pip install 'ragsearch[sql]'` and `as_tools(include_sql=True)` let an agent filter, count and aggregate with one read-only `SELECT`.
- **MCP server:** `pip install 'ragsearch[mcp]'` adds the `ragsearch-mcp` command.
- **Search-only engines:** `setup(..., llm_provider=None)` needs no LLM key, and `llm_api_key` is optional for local providers.
- **Evaluation:** retrieval metrics with no LLM calls, an agent evaluation harness with spending guards, and test cases generated from your own corpus.
- **Better indexing:** numeric table columns are searchable, and documents are indexed by their text only.
- **`llms.txt`:** a documentation index for coding agents.

See the [CHANGELOG](./CHANGELOG.md) for details.

---

## Start here

👉 **[Quickstart Guide](./docs/quickstart.md)**: build a working system over a small insurance-claims file in a few minutes. You need `pip install ragsearch` and a [Cohere API key](https://dashboard.cohere.com/api-keys).

Then explore:
- 🤖 [Using ragsearch as an agent tool](./docs/agent-tools.md): complete tool loops for the Anthropic and OpenAI APIs, budgets, usage tracking and errors.
- 🔌 [Serving an index over MCP](./docs/mcp-server.md): `ragsearch-mcp ./file.csv` gives Claude Code, Claude Desktop and other MCP clients the same tools.
- 🔍 [API Reference & Cheat Sheet](./docs/reference-api-cheat-sheet.md): full parameter reference and usage patterns.
- ❓ [Troubleshooting Guide](./docs/troubleshooting.md): common issues and how to solve them.
- 📊 [Benchmark Interpretation](./docs/benchmark-interpretation.md): understanding evaluation results and metrics.
- 📖 [Dataset Analytics Cookbook](./docs/cookbook-dataset-analytics.md): one table, three kinds of question (by meaning, by exact value, by counting), with a weak-result check and a measured comparison of the search modes. Runs without an API key; also a Jupyter notebook.

---

## Features
- Structured (CSV/JSON/Parquet) and unstructured (PDF/DOCX/HTML/Markdown/text) ingestion through one `setup()` call.
- An [agent toolkit](#use-it-as-an-agent-tool): `engine.as_tools()` exposes search to an LLM agent as tools, with token budgets, structured errors and usage tracking.
- An [MCP server](./docs/mcp-server.md) (optional extra) that serves the same tools over stdio.
- [Search-only engines](#retrieval-only-no-llm) that need no LLM, or `answer()` for grounded, cited answers.
- Semantic, keyword (BM25) and hybrid search; for agents, also a `grep` tool and an opt-in read-only SQL tool over tables.
- Citations on every search result and answer.
- Pluggable providers: Cohere (default), OpenAI and [OpenAI-compatible servers](#openai-compatible-endpoints), Ollama, and local sentence-transformers embeddings.
- FAISS for fast in-memory vector search. ChromaDB mode is deprecated and will be removed in 0.4.0 (see [#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)).
- Built-in PDF, DOCX and HTML parsing (pypdf, python-docx, beautifulsoup4), included in the default install.
- Incremental indexing: unchanged records reuse cached embeddings across runs.
- [Evaluation](#evaluation) for retrieval and answers, diagnostics and observability events built in.
- A simple web interface and HTTP API.

## Installation

Requires Python 3.10 or newer.

```bash
pip install ragsearch
```

All dependencies are installed automatically, including the document parsers for PDF (pypdf), DOCX (python-docx) and HTML (beautifulsoup4). Node.js is not needed.

> **LiteParse is not supported yet.** LlamaIndex's LiteParse (npm `@llamaindex/liteparse`) has a different command-line interface from the one ragsearch was written for, so ragsearch does not use it automatically. Proper support (including OCR for scanned PDFs) is planned in [#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102).

## Basic usage

The examples below run from a clone of this repository, using the small sample files in [`samples/quickstart/`](./samples/quickstart/), and read your Cohere key from the `COHERE_API_KEY` environment variable. Run them in order, as one script or one notebook.

### Step 1: Prepare your data
Structured files (CSV/JSON/Parquet) are loaded with pandas. Unstructured files are parsed with the built-in parsers.

**Example data** ([`samples/quickstart/insurance_claims.csv`](./samples/quickstart/insurance_claims.csv), first rows):
```csv
claim_id,policy_type,status,description
CLM-1001,auto,approved,"Rear-end collision at a red light on Main Street; bumper and trunk damage, no injuries reported."
CLM-1002,home,under review,"Burst pipe in the upstairs bathroom flooded the kitchen ceiling; plumber invoice and photos attached."
CLM-1003,auto,denied,"Windshield cracked by road debris on the highway; policy has no glass coverage."
```

### Step 2: Initialize `ragsearch`

```python
import os
from pathlib import Path

from ragsearch import setup

data_path = Path("samples/quickstart/insurance_claims.csv")
llm_api_key = os.environ["COHERE_API_KEY"]

rag_engine = setup(data_path, llm_api_key)
```

### Step 3: Run a search query

```python
results = rag_engine.search("Which claims involve water damage?", top_k=3)

for result in results:
    print("Metadata:", result["metadata"])
    print("Citation:", result["citation"])
    print("Similarity:", result["similarity"])

# citation fields:
# - record_id: row/chunk index in the indexed dataset
# - source_path: source file path when available
# - parser_name: parser used during ingestion when available
# - excerpt: up to 200 chars of the matched chunk (for display; answer() sends the full chunk to the LLM)
```

**Search modes.** `search()` ranks by embedding similarity by default. For an exact identifier or name, pass `mode="keyword"` (BM25 over the indexed text, no embedding request) or `mode="hybrid"` (both, combined in one score):

```python
rag_engine.search("CLM-1003", top_k=3, mode="hybrid")
```

`setup(..., search_mode="hybrid")` makes a mode the default for `search()` and `answer()`. Keyword and hybrid results carry `matched_by` and their own score fields; see the [API cheat sheet](./docs/reference-api-cheat-sheet.md).

### Step 4: Generate a grounded answer

```python
response = rag_engine.answer("Why was the windshield claim denied?", top_k=3)

print(response["answer"])
for citation in response["citations"]:
    print(citation)
```

Answer response fields:
- `question`: original query string
- `answer`: generated response text
- `results`: full retrieval results, including `metadata`, `citation`, and `similarity`
- `citations`: citations of the sources the LLM actually received, in the same order as the `[n]` markers
- `context`: the numbered sources supplied to the LLM, each containing the full text of the retrieved chunk (not the 200-char `excerpt`)
- `context_sources`: how many of the retrieved `results` were sent to the LLM
- `context_truncated`: `True` when sources were left out, or cut, to stay within the context budget
- `context_tokens_estimate`: estimated tokens of `context` (about 3.5 characters per token, erring high)

**Context budget.** `answer()` adds sources in score order until the next one would exceed `max_context_tokens` estimated tokens (default 3000). If even the first source is too large, a truncated prefix of it is sent. Set it per engine with `setup(..., max_context_tokens=...)`, or per call with `answer(..., max_context_tokens=...)`. `None` on the engine disables the cap. The default suits Ollama's default 4096-token context window with room for the instructions and the answer. Raise it for large-context models such as Cohere's Command A (256K).

**Whole-document questions.** Unstructured files are split into chunks (150 words, 30 overlap), and `answer()` sends only the top `top_k` chunks. A question that needs facts from across a whole document, such as "Who are the parties in this case?", may need a higher `top_k`, e.g. `answer(question, top_k=10)`. Sending whole documents that fit the budget is planned in [#120](https://github.com/mrutunjay-kinagi/ragsearch/issues/120).

### Unstructured files (PDF/DOCX/HTML/Markdown/text)

Use the same `setup()` call:

```python
letter_engine = setup(Path("samples/quickstart/claim_letter.txt"), llm_api_key)

print(letter_engine.answer("What caused the water damage?", top_k=1)["answer"])
```

Parser behavior:
- The built-in parser handles `.txt`, `.md`, `.html`, `.htm`, `.pdf` and `.docx`. Other types raise `UnsupportedFileTypeError`.
- Advanced: setting the `RAGSEARCH_LITEPARSE_CLI` environment variable to a CLI that accepts `<cli> --json <file>` and prints `{"documents": [...]}` or `{"text": ...}` makes ragsearch try it first, and fall back to the built-in parser if it fails. The official LiteParse CLI does not use this interface yet ([#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102)).

## Use it as an agent tool

An agent is already an LLM, so it needs retrieval it can call rather than a second model writing the answer. `as_tools()` turns an engine into tools: `search`, `get_record` and `describe_index`, plus `grep` for exact substrings and patterns, such as part of an identifier or a quoted phrase.

```python
toolkit = rag_engine.as_tools(max_result_tokens=2000, max_calls=10)

tool_definitions = toolkit.anthropic_tools()  # or toolkit.openai_tools()

result = toolkit.call("search", {"query": "Which claims involve water damage?", "top_k": 3})
for row in result["results"]:
    print(row["record_id"], row["score"], row["fields"]["claim_id"])

print(toolkit.usage["calls"], toolkit.usage["result_tokens"])
```

- The `search` tool is hybrid by default (meaning plus exact words); the model can pass `mode="keyword"` for an identifier or `mode="semantic"`. Each hit says how it matched (`matched_by`), and a result that looks weak is flagged (`weak_results`) with a hint to rephrase, switch mode or stop.
- Results are plain JSON, and no call returns more than `max_result_tokens` estimated tokens. Longer values are cut, and the model can page through them with `get_record`.
- Failures the model can act on (bad arguments, an unknown record, a used-up budget, a provider error) come back as `{"error": {"type", "message", "hint"}}` instead of raising.
- `toolkit.usage`, `toolkit.call_log` and `toolkit.estimated_cost(...)` report what the agent's calls consumed.
- `toolkit.anthropic_tool_results(response.content)` and `toolkit.openai_tool_messages(message.tool_calls)` run a model's tool calls and build the messages to send back.

For a table, `as_tools(include_sql=True)` adds `query_table`: one read-only SQL `SELECT` over the table, so the agent can filter, count and aggregate exactly ("how many open home claims?"). It needs `pip install 'ragsearch[sql]'` (DuckDB) and runs each query in a sandbox with no file or network access, a row limit and a timeout; see [the guide](./docs/agent-tools.md#filters-counts-and-aggregates-with-sql).

The [agent tools guide](./docs/agent-tools.md) has complete tool loops for the Anthropic and OpenAI APIs, and the budget, usage and error reference.

For agents you do not write yourself, the same tools are available over the Model Context Protocol:

```bash
pip install 'ragsearch[mcp]'
COHERE_API_KEY=... ragsearch-mcp /data/claims.csv
```

See [Serving an index over MCP](./docs/mcp-server.md) for client configuration. `ragsearch-mcp /data/claims.csv --sql` also serves the SQL tool (`pip install 'ragsearch[mcp,sql]'`).

## Diagnostics and incremental indexing

Ingestion diagnostics: after `setup()`, `rag_engine.ingestion_diagnostics` reports per-file fields:
- `source_path`: input file path used for setup.
- `selected_parser`: `structured/pandas`, `liteparse`, or `fallback`.
- `status`: `success` or `recovered_with_fallback`.
- `failure_reason`: empty string on success; the primary parser's error message when fallback recovery was used.
- `observability`: setup metrics (`stage`, `event`, and `metrics.setup_latency_ms`, `metrics.loaded_records`, `metrics.selected_parser`, `metrics.fallback_recovered`).

Incremental indexing (FAISS backend):
- `setup()` persists an embedding manifest in the embeddings directory (`embeddings_dir`, default `embeddings/`) and reuses cached embeddings for unchanged records.
- New or changed records are re-embedded, while unchanged records are skipped for embedding generation.
- The manifest records which embedding model and vector dimension produced the cache. If either changes, or the cache was written by ragsearch 0.1.5 or earlier (which stored neither), `setup()` logs a warning and re-embeds every record once instead of reusing incompatible vectors.
- `rag_engine.ingestion_diagnostics["indexing"]` reports:
    - `manifest_version`: manifest schema version.
    - `manifest_path`: on-disk manifest file path.
    - `total_records`: total records considered for indexing.
    - `embedded_records`: records embedded in the current run.
    - `reused_records`: records reused from manifest cache.
    - `new_records`: records seen for the first time.
    - `changed_records`: previously-seen records with changed content hash.
    - `cache_invalidated_reason`: why the cache was discarded and everything re-embedded (empty when the cache was reusable).

Logging: ragsearch does not configure logging. To see its progress messages, configure logging in your application, for example `logging.basicConfig(level=logging.INFO)`.

Observability events:
- `rag_engine.observability_events` stores structured events emitted during indexing, retrieval and generation.
- Retrieval events include `query`, `top_k`, `results_count`, `latency_ms`.
- Generation events include `query`, `top_k`, `results_count`, `citations_count`, `latency_ms`.
- Tool events (from `as_tools()`) include `tool`, `ok`, `error_type`, `result_tokens`, `latency_ms`.
- Configure `observability_max_events` in `setup(...)` to cap retained in-memory events for long-lived processes.

## Retrieval quality hooks

- `chunking_strategy`: controls how each record is split before embedding and indexing.
- `reranker`: post-processes retrieval results before they are returned. It is given a wider pool than you asked for, `max(4 * top_k, 20)` results by default, and the first `top_k` of what it returns are returned to you, so it can bring in a result the first ranking placed lower. Set the pool with `candidate_k`. A result found by keyword only has no `similarity` field; read it with `result.get("similarity")`.
- Defaults: unstructured files (PDF, DOCX, HTML, Markdown, text) are split into overlapping windows of 150 words with 30 words of overlap (`FixedWordChunkingStrategy(words_per_chunk=150, overlap_words=30)`); structured files (CSV, JSON, Parquet) keep one chunk per row (`RowChunkingStrategy`); no reranking (`NoOpReranker`).
- Changing the chunking strategy or its settings invalidates the embedding cache: the next `setup()` logs a warning and re-embeds every record once.

```python
from ragsearch.chunking import FixedWordChunkingStrategy


class ReverseReranker:
    def rerank(self, query: str, results: list[dict]) -> list[dict]:
        return list(reversed(results))


tuned_engine = setup(
    data_path,
    llm_api_key,
    chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=120, overlap_words=20),
    reranker=ReverseReranker(),
)
```

Keep hooks at their defaults unless you are tuning retrieval quality: chunking changes alter indexed record boundaries and retrieval behavior.

## Evaluation

Use `ragsearch.evaluation.run_regression_gates(...)` to run pass/fail gates over a fixed set of questions. Thresholds are configurable with `EvaluationThresholds(min_results=..., min_citations=...)`.

```python
from ragsearch.evaluation import EvaluationThresholds, load_cases, run_regression_gates

cases = load_cases(Path("samples/quickstart/eval_cases.json"))
summary = run_regression_gates(
    rag_engine,
    cases,
    EvaluationThresholds(min_results=1, min_citations=1),
)

print(summary["pass"], summary["passed_cases"], summary["failed_cases"])
```

Those gates only check that results and citations came back. To measure whether the **right** records come back, use `run_retrieval_eval(...)`. Each case says what a correct result contains (`expected_text`, matched ignoring case and whitespace) or which record it is (`expected_record_ids`). It calls `search()` only, so a run makes no LLM requests.

```python
from ragsearch.evaluation import RetrievalThresholds, run_retrieval_eval

retrieval = run_retrieval_eval(
    rag_engine,
    cases,
    RetrievalThresholds(min_hit_rate=1.0),
    k_values=(1, 3),
)

print(retrieval["pass"], retrieval["hit_rate"], retrieval["mrr"], retrieval["mean_result_tokens"])
```

- `hit_rate`: for each k, the share of cases with a correct result in the top k.
- `mrr`: the mean of 1/rank of the first correct result (0 when there is none).
- `mean_result_tokens`: the estimated tokens of the results per query, which is what an agent reading them pays for.
- `missed_queries`, and per-case `first_hit_rank`, `retrieved_record_ids` and `latency_ms`, show where retrieval fails.

Use it to compare chunking settings, embedding models or rerankers on your own questions before changing a default.

Evaluation CLI, with the engine factory in [`samples/quickstart/build_engine.py`](./samples/quickstart/build_engine.py):

```bash
PYTHONPATH=samples/quickstart python -m ragsearch.evaluation \
    --engine-factory build_engine.build_engine \
    --cases samples/quickstart/eval_cases.json \
    --summary-only
```

Add `--retrieval` for the retrieval metrics, with optional `--k 1,3,5`, `--min-hit-rate`, `--min-mrr` and `--mode semantic|keyword|hybrid`:

```bash
PYTHONPATH=samples/quickstart python -m ragsearch.evaluation \
    --engine-factory build_engine.build_engine \
    --cases samples/quickstart/eval_cases.json \
    --retrieval --min-hit-rate 1.0 --summary-only
```

### A report in one command

`python -m ragsearch.evaluation report` indexes a file, runs your questions in every search mode and writes one HTML page you can open or send to someone:

```bash
export COHERE_API_KEY=...
python -m ragsearch.evaluation report samples/cookbook/support_tickets.csv \
    --cases samples/cookbook/eval_cases.json
# semantic: hit_rate@1=... mrr=... missed=... unflagged_misses=...
# report written to ragsearch-eval-report.html
```

![A retrieval evaluation report: headline numbers, a chart of how often the right record was found per search mode, and the questions that went wrong](https://raw.githubusercontent.com/mrutunjay-kinagi/ragsearch/master/docs/images/eval-report.png)

The page shows, per search mode, how often the right record came first and in the top k, the questions that went wrong with what came back instead, and the **unflagged misses**: questions with no right record in the results and no weak-result flag, which is where an agent is wrong without a sign of it.

- It calls `search()` only: no LLM request, and one embedding request per question for semantic and for hybrid mode.
- The cases are those of `run_retrieval_eval`: a `query` with `expected_text` or `expected_record_ids`. `python -m ragsearch.evaluation generate` can draft them with an LLM.
- Options: `--out`, `--json` (the numbers as JSON), `--modes semantic,hybrid`, `--k 1,3,5`, `--title`, `--embedding-provider` and `--embedding-model`, `--engine-factory module.function` instead of a file, and `--no-text` to leave the text of the results out of the page.
- The page is one file with no scripts and no network requests. It contains your questions and, unless you pass `--no-text`, the start of the top result for each, so treat it like the data.
- From Python: `ragsearch.eval_report.write_retrieval_report(engine, cases, "report.html")` returns the numbers as a dict.

### Evaluating an agent

`run_retrieval_eval` measures the search results. To measure an agent using the [tools](./docs/agent-tools.md), `ragsearch.agent_eval.run_agent_eval(engine, tasks, model, ...)` runs each task through a model in a tool loop and reports the task success rate, turns, tool calls, tool error rate, tokens and an estimated cost. A task is a `question` plus expectations: `expected_text` in the final answer, `expected_record_ids` returned by a tool call, `expected_tools`, `forbidden_tools`, `max_tool_calls`.

```python
from ragsearch.agent_eval import ScriptedModel, run_agent_eval

tasks = [{"question": "Why was the windshield claim denied?", "expected_text": "no glass coverage"}]
model = ScriptedModel([
    {"tool": "search", "arguments": {"query": "{question}"}},
    "CLM-1003 was denied: the policy has no glass coverage.",
])

report = run_agent_eval(rag_engine, tasks, model)
print(report["pass"], report["task_success_rate"], report["mean_turns"], report["tool_error_rate"])
```

`ScriptedModel` replays fixed tool calls, so this runs offline and costs nothing. `AnthropicMessagesModel(model=...)` and `OpenAIChatCompletionsModel(model=...)` run a real model: you name the model, the key is read from an environment variable, and the run does not start without a spending limit (`max_cost_usd` with your prices per million tokens, or `max_total_tokens`).

`ragsearch.eval_generation.generate_eval_cases(engine, n=20, seed=0)` writes cases for you: it samples records and asks an LLM for a question and a short answer for each. Synthetic questions are easier than real ones, so read them before relying on them. See [Evaluating an agent that uses ragsearch](./docs/agent-evaluation.md).

## Web interface and HTTP API

`run()` starts a Flask server on `127.0.0.1:8080` (this machine only) in a background thread and returns immediately. Pass `host` and `port` to change them, e.g. `rag_engine.run(port=9000)`. In a script, keep the main thread alive, or requests fail once the script ends:

```python
import threading

rag_engine.run()
threading.Event().wait()  # serve until you press Ctrl+C
```

Then open http://localhost:8080/, enter a query, and click **Submit**.

HTTP API:
- `POST /query` returns search results. It returns metadata only by default; set `include_details=true` in the request JSON to also get `citation` and `similarity`.
- `POST /answer` returns the same payload as `rag_engine.answer(...)`.

> **Security:** the server has **no authentication**. Binding it to another interface, e.g. `rag_engine.run(host="0.0.0.0")`, lets anyone who can reach the port call `/answer` (spending your LLM and embedding API credits) and read your indexed data through `/query`, `/answer` and `/data-info`. `run()` logs a warning when you do this. Keep the default `127.0.0.1` unless you need network access, and then put an authenticating reverse proxy in front. `run()` uses Flask's development server, which Flask says not to use in production ([Flask docs](https://flask.palletsprojects.com/en/stable/deploying/)); production serving is planned in [#98](https://github.com/mrutunjay-kinagi/ragsearch/issues/98).

## Advanced usage

### Retrieval only: no LLM

If you only need `search()`, for example because an agent or your own code writes the answer, pass `llm_provider=None`. No LLM client is created and no LLM key is needed. The embedding provider still needs its key, in `embedding_api_key`:

```python
search_engine = setup(data_path, llm_provider=None, embedding_api_key=os.environ["COHERE_API_KEY"])

print(search_engine.search("Which claims involve water damage?", top_k=1)[0]["citation"])
```

With a local embedding model, no key is needed at all: `setup(data_path, llm_provider=None, embedding_provider="sentence_transformers")` (requires `pip install sentence-transformers`).

On a retrieval-only engine, `answer()` raises `LLMNotConfiguredError`, and the HTTP `/answer` route returns status 501.

### Changing the embedding model

Embedding providers, selected with `setup()` parameters:
- `embedding_provider="cohere"` (default)
- `embedding_provider="sentence_transformers"` (local; `pip install sentence-transformers`)
- `embedding_provider="openai"` (`pip install openai`)
- `embedding_provider="ollama"` (`pip install ollama`)

Optional provider settings:
- `embedding_model_name`: provider-specific model id (Cohere default: `embed-v4.0`)
- `embedding_api_key`: embedding provider key. It defaults to `llm_api_key` only when the embedding and LLM providers are the same, and is required when they differ (except for the keyless `ollama` and `sentence_transformers`), so one provider's key is never sent to another.
- `embedding_base_url`: custom endpoint URL (OpenAI-compatible server or Ollama host)

Example (requires `pip install openai` and an OpenAI key in `OPENAI_API_KEY`):
```python
openai_embeddings_engine = setup(
    data_path,
    llm_api_key,
    embedding_provider="openai",
    embedding_model_name="text-embedding-3-small",
    embedding_api_key=os.environ["OPENAI_API_KEY"],
)
```

Custom embedding models must provide `embed(texts=[...])` and return an object with an `embeddings` attribute holding a non-empty sequence of numeric vectors. A model may also provide `embed_query(texts=[...])` with the same return value; search queries are then embedded with it and the indexed records with `embed`. The Cohere adapter does this (`input_type="search_query"` for queries, `"search_document"` for records), because Cohere's models are trained on the pair.

`setup()` probes the embedding model to find the vector dimension. If the probe fails (an invalid response shape, a provider or network error), `setup()` raises `EmbeddingProbeError` (a `RuntimeError`) explaining what failed, instead of guessing a dimension. An unknown or retired model name raises `ModelNotFoundError` naming the parameter to change.

### Changing the LLM provider

LLM providers:
- `llm_provider="cohere"` (default)
- `llm_provider="openai"` (`pip install openai`), also used for [OpenAI-compatible servers](#openai-compatible-endpoints)
- `llm_provider="ollama"` (`pip install ollama`)

Optional provider settings:
- `llm_model_name`: provider-specific chat model id (Cohere default: `command-a-03-2025`)
- `llm_base_url`: custom endpoint URL (OpenAI-compatible server or Ollama host)

Example with OpenAI for both chat and embeddings (requires `pip install openai` and an OpenAI key in `OPENAI_API_KEY`):
```python
openai_engine = setup(
    data_path,
    os.environ["OPENAI_API_KEY"],
    llm_provider="openai",
    llm_model_name="gpt-4o-mini",
    embedding_provider="openai",
)
```

**Mixing providers.** Give each provider its own key. For example, an OpenAI LLM with Cohere embeddings (the default embedding provider):
```python
mixed_engine = setup(
    data_path,
    os.environ["OPENAI_API_KEY"],
    llm_provider="openai",
    llm_model_name="gpt-4o-mini",
    embedding_api_key=os.environ["COHERE_API_KEY"],
)
```

When the providers differ and `embedding_api_key` is missing, `setup()` raises a `ValueError` instead of sending your OpenAI key to Cohere. The one exception is an LLM provider that needs no key (`ollama`): if you pass `llm_api_key` anyway, it is still used for the embedding provider, with a `DeprecationWarning`. Pass `embedding_api_key` instead, because this fallback will be removed.

`llm_api_key` is required for `cohere` and `openai`. Without it, `setup()` raises a `ValueError` before contacting any provider.

**Fully local with Ollama** (requires `pip install ollama` and a running [Ollama](https://ollama.com) server with the models pulled, e.g. `ollama pull llama3.1` and `ollama pull nomic-embed-text`). Ollama needs no API key, so `llm_api_key` is left out.
```python
ollama_engine = setup(
    data_path,
    llm_provider="ollama",
    llm_model_name="llama3.1",
    embedding_provider="ollama",
    embedding_model_name="nomic-embed-text",
)
```

Custom LLM clients must implement `generate(prompt, **kwargs)` and return a string.

### OpenAI-compatible endpoints

Any server that speaks the OpenAI API works through `llm_provider="openai"` plus `llm_base_url`, and, for embeddings, `embedding_provider="openai"` plus `embedding_base_url`. The OpenAI SDK sends requests to `<base_url>/chat/completions` and `<base_url>/embeddings`. Examples:
- [LM Studio](https://lmstudio.ai/docs/app/api/endpoints/openai): serves both endpoints at `http://localhost:1234/v1` by default.
- [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/): `vllm serve <model>` exposes `/v1/chat/completions` for chat models and `/v1/embeddings` for embedding models.
- Hosted gateways and proxies that expose the OpenAI API.

ragsearch requires a non-empty API key. Local servers usually ignore it, so pass any placeholder.

Example with LM Studio serving a chat model and an embedding model (requires `pip install openai`). Replace the two model identifiers with the ones your server lists under `GET /v1/models`:
```python
local_engine = setup(
    data_path,
    "lm-studio",  # placeholder key, as in LM Studio's own examples
    llm_provider="openai",
    llm_model_name="your-chat-model-identifier",
    llm_base_url="http://localhost:1234/v1",
    embedding_provider="openai",
    embedding_model_name="your-embedding-model-identifier",
    embedding_base_url="http://localhost:1234/v1",
)
```

### Using the ChromaDB backend

> **Deprecated, removed in 0.4.0 ([#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)).** ChromaDB mode never indexed your data: `search()` and `answer()` fail in it with `'NoneType' object has no attribute 'search'`. Using it now emits a `DeprecationWarning`. Use the default FAISS backend. The rest of this section describes the mode as it is until it is removed.

ChromaDB is an **optional extra**, not part of the base install:

```bash
pip install 'ragsearch[chromadb]'
```

`pip install 'ragsearch[chromadb]'` works on Python 3.10–3.14. For development, `poetry install --extras chromadb` needs Python 3.11+, because the lock file's `onnxruntime` has no 3.10 build.

Without it, `setup(..., use_chromadb=True)` raises `MissingOptionalDependencyError` with that command. The extra is kept out of the base install because the current chromadb releases (up to 1.5.9) have unpatched upstream advisories, including [GHSA-f4j7-r4q5-qw2c](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) (CVE-2026-45829, pre-authentication code injection), [GHSA-36p7-vc44-83pf](https://github.com/advisories/GHSA-36p7-vc44-83pf) and [GHSA-2wm9-hf6c-p5cr](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr). They affect **Chroma's server** (its FastAPI endpoints and multi-tenant auth), not the embedded `PersistentClient` that ragsearch uses. Security scanners still flag any environment that installs it.

`use_chromadb=True` takes a ChromaDB persistence directory (`chromadb_sqlite_path`, passed to `chromadb.PersistentClient(path=...)`) and a collection name:

```python
chroma_engine = setup(
    data_path,
    llm_api_key,
    use_chromadb=True,
    chromadb_sqlite_path="chroma_data",
    chromadb_collection_name="insurance_claims",
)
```

`chroma_engine.chromadb_search(query, top_k)` (deprecated with the mode) queries an existing collection directly. It uses the collection's own embedding function (Chroma's default is all-MiniLM-L6-v2, downloaded on first use) and returns Chroma's raw result dict, not ragsearch results with citations.

### Customizing the web interface
Edit `index.html` in `libs/ragsearch/templates` to adjust the UI layout.

## Troubleshooting
- **`ModelNotFoundError: Cohere embedding model '...' is not available`** (or `chat model`): the provider does not recognise the model name, or has retired it. Set `embedding_model_name` or `llm_model_name` (whichever the message names) to a current model from [Cohere's model list](https://docs.cohere.com/docs/models).
- **`AssertionError: d == self.d`**: vector dimensions are normally inferred automatically. If this appears with a custom provider, check that your embed response contains consistent numeric vectors in `response.embeddings`.
- **`ValueError: Embedding response must contain an 'embeddings' attribute`**: your custom embedding model does not follow the embedding contract; return an object with an `embeddings` sequence.
- **DOCX content missing / scanned PDF gives `NoDataFoundError`**: with the built-in parser, DOCX text boxes, headers and footers are not read (paragraphs and tables are), and PDFs without a text layer yield no text because there is no OCR ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)). For a scan, run OCR first, for example `ocrmypdf scan.pdf scan-ocr.pdf`, and index the result. The error says so, and a PDF in which only some pages are scans logs a warning that names those pages.

### Parser pipeline troubleshooting

| Error | Typical Cause | Resolution |
| --- | --- | --- |
| `ParserUnavailableError: Cannot parse PDF files: the 'pypdf' package is not installed` (or `python-docx`, `beautifulsoup4`) | Incomplete installation: these are ragsearch dependencies | Run the `pip install ...` command from the message, or reinstall ragsearch |
| `ParserUnavailableError: LiteParse CLI not found` | `RAGSEARCH_LITEPARSE_CLI` is not set, or points to a path that does not exist | Unset it to use the built-in parser, or fix the path (see [#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102)) |
| `ParseTimeoutError` | Large/complex document exceeded parse timeout | In the default `setup()` flow, a timeout may be recovered automatically by the fallback parser for supported types; otherwise retry with a smaller file and inspect parser logs |
| `ParseCorruptError` | Corrupt file or invalid parser output payload | In the default `setup()` flow, corruption may be recovered automatically by the fallback parser for supported types; if both parsers fail, the primary LiteParse error is raised |
| `UnsupportedFileTypeError` | Extension not supported by the active parser backend | Convert to a supported format: `.txt/.md/.html/.htm/.pdf/.docx` |
| `NoDataFoundError` | File parsed but content was empty/whitespace only | Verify the source file contains readable text |

More in the [Troubleshooting Guide](./docs/troubleshooting.md).

### Performance notes

- Structured files (CSV/JSON/Parquet) are typically fastest because they bypass parser dispatch.
- Unstructured parsing performance depends on document size and parser backend.
- Very large PDF/DOCX files can hit parser timeouts; split them where possible.
- Empty or whitespace-only parsed documents are dropped before indexing.

## Development

Requires Python 3.10 or newer. If Poetry picks an older interpreter ("Current Python version … is not allowed by the project"), point it at a supported one first, e.g. `poetry env use python3.11`.

```bash
poetry install
poetry run pytest
```

The ChromaDB tests are skipped unless the extra is installed: `poetry install --extras chromadb`. The same goes for the MCP server and SQL tool tests: `poetry install --extras "mcp sql"`. CI (`.github/workflows/ci.yml`) runs the suite on Python 3.10–3.14, once more with the chromadb extra, builds the docs, and installs the built wheel into a clean environment to run the quickstart offline on a CSV, a PDF and a DOCX. It never calls real provider APIs.

Changes are recorded in [CHANGELOG.md](./CHANGELOG.md).

## For coding agents

[llms.txt](./llms.txt) is a short index of this project's documentation for LLM agents, in the [llmstxt.org](https://llmstxt.org) format: a summary of the library, then links to the Markdown source of each guide with a one-line description. The docs build copies it to the root of the documentation site.

## Contributing
Contributions are welcome: open an issue, a feature request, or a pull request. The [roadmap](./ROADMAP.md) lists what is planned, in what order, and what is not planned.

## License
This project is licensed under the MIT License. See the LICENSE file for details.
