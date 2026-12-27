# Advanced usage

The detailed guide that used to live in the README: basic usage in full, the
agent toolkit, diagnostics, retrieval tuning, evaluation, the web interface,
provider configuration and the ChromaDB backend. For a first run, start with
the [quickstart](./quickstart.md) or the no-key example in the
[README](https://github.com/mrutunjay-kinagi/ragsearch#no-api-key-first-run). For the agent toolkit and MCP
server, the dedicated guides ([agent tools](./agent-tools.md),
[MCP server](./mcp-server.md)) are the complete reference.

The examples below run from a clone of this repository, using the small sample
files in `samples/quickstart/`, and read your Cohere key from the
`COHERE_API_KEY` environment variable. Run them in order, as one script or one
notebook; later examples reuse variables from earlier ones. Examples that need
another provider, a local server or an optional extra say so where they appear.

## Basic usage

The examples below run from a clone of this repository, using the small sample files in [`samples/quickstart/`](https://github.com/mrutunjay-kinagi/ragsearch/tree/master/samples/quickstart), and read your Cohere key from the `COHERE_API_KEY` environment variable. Run them in order, as one script or one notebook.

### Step 1: Prepare your data
Structured files (CSV/JSON/Parquet) are loaded with pandas. Unstructured files are parsed with the built-in parsers.

**Example data** ([`samples/quickstart/insurance_claims.csv`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/samples/quickstart/insurance_claims.csv), first rows):
```text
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

`setup(..., search_mode="hybrid")` makes a mode the default for `search()` and `answer()`. Keyword and hybrid results carry `matched_by` and their own score fields; see the [API cheat sheet](./reference-api-cheat-sheet.md).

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

**Whole-document questions.** Unstructured files are split into chunks (150 words, 30 overlap) for search. Since 0.4.0, when a whole source document fits the context budget, `answer()` sends it once, marked as the whole document, instead of only the matched chunks, so facts elsewhere in the document reach the model ([#120](https://github.com/mrutunjay-kinagi/ragsearch/issues/120)). Opt out with `whole_document_context=False`. For a document too large for the budget, a higher `top_k`, e.g. `answer(question, top_k=10)`, still widens what the model sees.

### Unstructured files (PDF/DOCX/HTML/Markdown/text)

Use the same `setup()` call:

```python
letter_engine = setup(Path("samples/quickstart/claim_letter.txt"), llm_api_key)

print(letter_engine.answer("What caused the water damage?", top_k=1)["answer"])
```

Parser behavior:
- The built-in parser handles `.txt`, `.md`, `.html`, `.htm`, `.pdf` and `.docx`, with no extra install. Other types raise `UnsupportedFileTypeError` unless LiteParse is available (below).
- DOCX files are read whole: per section, its headers, then its paragraphs and tables (text boxes follow the paragraph they are anchored in), then its footers, with footnotes and endnotes at the end. A header or footer that repeats across sections, linked or copied, is indexed once, and first-page and even-page variants count only when the document enables them. Comments and shape text stored without a text box body (for example SmartArt) are not read.
- **LiteParse, when installed, is preferred for PDF, Word and image files** ([#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102)). LiteParse is LlamaIndex's local document parser; its `lit` CLI runs OCR by default, so scanned PDFs and images (`.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.tiff`, `.webp`, `.svg`, plus `.doc`) become indexable ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)). Install it yourself, pinned to the version ragsearch is verified against:

  ```bash
  npm i -g @llamaindex/liteparse@2.15.0   # provides the `lit` command; needs Node.js 18+
  lit parse scan.pdf --format json        # check it works before indexing
  ```

  The same `lit` CLI also ships with `pip install liteparse` and the Rust build; any of them works, since ragsearch only needs a `lit` executable on `PATH`. ragsearch never downloads LiteParse for you: there is no `npx --yes` anywhere, and without `lit` nothing changes. Two quirks verified against the pinned release: `lit --version` prints `2.0.0` even for the 2.15.0 package, so check the installed package version rather than that string; and the first OCR run downloads about 15 MB of Tesseract English data from GitHub (LiteParse's own doing), so a first run needs network access or pre-populated data.
- How detection works: `RAGSEARCH_LITEPARSE_CLI` wins when set. Set it to a `lit` executable (a path, or a name on `PATH`, no extra arguments) to point at a specific install, or to `off` to disable LiteParse even when `lit` is on `PATH`. A value that does not resolve is an error naming the variable, not a silent fallback, because you asked for it explicitly. Unset, ragsearch looks for `lit` on `PATH`.
- What LiteParse changes: ragsearch runs `lit parse <file> --format json --quiet` and indexes one record per page, so search citations carry a `page` number (and the record metadata carries `page`, `page_count` and the page size). Blank pages are skipped. Text, Markdown and HTML files still use the built-in parser. Word documents (`.docx`, `.doc`) go through LibreOffice, which LiteParse shells out to: without LibreOffice installed, `lit` fails for them and `setup()` falls back to the built-in DOCX parser (a `.doc` has no fallback, so the LiteParse error is raised). The same fallback covers any LiteParse failure or timeout (300 seconds by default) for PDF and DOCX; for images and `.doc` the error is raised as is. Note the first OCR run may download Tesseract language data, which is LiteParse's own doing; pre-populate it (or set `TESSDATA_PREFIX`) for offline use.
- Installing or removing LiteParse changes how PDFs parse, so it also invalidates a persistent index cache (`cache_dir=...`): the resolved `lit` path is part of the cache fingerprint.

## A folder of documents

`setup()` takes a folder, or a list of paths, and builds one engine over all of them ([ADR-0016](./adr/ADR-0016-document-folders.md), [ADR-0019](./adr/ADR-0019-multi-source-index.md)). The list can mix documents, a folder and tables:

```python
engine = setup(Path("contracts/"), llm_api_key)
# or a list: engine = setup([Path("a.pdf"), Path("b.docx")], llm_api_key)
# or documents and tables: engine = setup(["contracts/", "claims.csv", "regions.csv"], llm_api_key)

for result in engine.search("termination clause", top_k=3):
    print(result["citation"]["source_path"], result["citation"]["excerpt"][:60])
```

How it behaves:

- **A folder alone holds documents only.** PDF, DOCX, HTML, Markdown and text, plus images and `.doc` when LiteParse is installed (without it they are skipped with that reason). A CSV, JSON or Parquet file in the folder is skipped and reported, and the report says how to include it: name it in a list with the folder, `setup(["contracts/", "contracts/claims.csv"])`. A list naming a folder or a table is a multi-source index: documents, folders and tables mix, and several tables sit behind one engine and tool set. A list of documents only, one folder and one file behave exactly as before.
- **Recursive, in path order.** Subfolders are read, hidden files and directories are skipped, symlinked directories are not followed, and files are ordered by their path relative to the folder, so the same folder gives the same record ids. Record ids are positions in the whole index and change when a file is added or removed.
- **Results name their file.** `citation["source_path"]` is relative to the folder, so two files with the same name in different subfolders can be told apart. For a list of document paths it is the path as given. For a multi-source list it is relative to the entries' common parent folder (`contracts/notes.txt` beside `claims.csv`, `a/claims.csv` beside `b/claims.csv`), and the citation also carries `source_kind` and, for a table row, `table_name`. `engine.source_paths()` lists the files in indexing order, and `engine.sources` lists every source with its kind and record count.
- **Tables keep their own columns.** `engine.tables` holds each table's frame by its SQL name: the file stem, lower-cased and sanitised (`2024-sales.csv` becomes `t_2024_sales`, `order.csv` becomes `order_table`), with collisions numbered in list order (`claims`, `claims_2`). One table beside documents also answers to `data`, the single-table name; several tables have no `data` alias. `as_tools(include_sql=True)` offers `query_table` over all of them, joins included, and `describe_index` lists the names and columns. A table row searches by its rendered text, built as a single-table index builds it, and `get_record` returns its `fields`.
- **Chunking follows the source.** By default documents get the overlapping windows and table rows stay whole, one record per row. A `chunking_strategy` you pass applies to every record.
- **One bad file does not stop the rest.** A file that fails to parse, is empty, is a scan with no text, is a table inside a folder or has an unsupported type is skipped. In a multi-source list a missing or unsupported explicit entry and a table that fails to load follow `on_error` too. `engine.ingestion_diagnostics["files"]` lists every file with its status, parser, record count and the reason when skipped. `setup()` raises only when nothing could be indexed (an empty folder says so), with `on_error="raise"`, or when a file is listed twice, including through its folder.
- **Filters.** `include` and `exclude` take glob patterns matched against the path relative to each folder entry: `include=["**/*.pdf"]` indexes the PDFs at any depth, `exclude=["drafts/*"]` drops a subfolder, and a pattern with no slash matches a file name at any depth.
- **A limit before spending.** `max_embedding_tokens` estimates the tokens to embed and raises before the first embedding request when the estimate exceeds it. The estimate counts the whole text, so a warm cache can make the real spend lower.
- **The cache is per folder.** The embedding manifest is named after the folder. Adding a file and calling `setup()` again embeds only that file; removing one drops its records from the index; an unchanged file costs nothing. Folder watch (below) automates calling `setup()` again when the folder changes.
- **Narrowing a search.** `engine.search(query, source="contracts/a.pdf")` searches one file; `source` also takes a glob such as `"*.pdf"`. An unknown source raises `ValueError` listing the files. The agent tools expose the same argument on `search` and `grep`, and `describe_index` lists the files with their passage counts.
- **Scale.** The index is in memory. A folder of a few thousand files and a few hundred thousand passages is the intended range; ranking is not spread across files, so a long document has more passages and more chances to match.

## Re-indexing a folder that changes

`setup(folder)` reuses cached embeddings, but it re-parses every file on every call. `ragsearch.folder_reindex` is the change-detection layer above it: fingerprint the folder into a JSON manifest, diff the next scan against it, and build the new engine from reused records plus freshly parsed added or changed files.

```python
from ragsearch.folder_reindex import reindex_folder

first = reindex_folder(
    "contracts/", manifest_path="contracts.manifest.json",
    llm_provider=None, embedding_provider=None,
)
# ... files are added, edited, renamed or removed ...
second = reindex_folder(
    "contracts/", manifest_path="contracts.manifest.json",
    previous_engine=first.engine,
    llm_provider=None, embedding_provider=None,
)
print(second.changes.changed, second.changes.renamed)
print(second.diagnostics["parsed_files"], second.diagnostics["reused_files"])
```

- **The manifest is fingerprints, not text.** One JSON entry per file: SHA-256, size, modification time, index status and record count. Candidate files are hashed on every scan; files already known to be skipped (hidden, filtered, tables, unsupported types) are recorded by size and time only, so a large unsupported file is never read. A modification-time change with identical content is `touched`, not `changed`, so copying or touching a folder re-parses nothing.
- **Renames and copies reuse records.** A removed path and an added path with identical content are reported as a rename and keep their parsed records under the new name; a copy of an indexed file does the same. Their embeddings are regenerated, because the embedding cache key includes the source path. A rename plus an edit is an addition and a removal.
- **Detection needs only the manifest; reuse needs a record store.** Pass `previous_engine` for the in-process store, or any object with `load_records(source_path, fingerprint)` (a plain callable works). Without a store the change set is still exact, but every candidate is parsed and the diagnostics say so (`mode="full"`, `reason="no_record_store"`) rather than claiming an incremental run. That store is the seam a persistent index plugs into: it will supply records by fingerprint from disk, and the scan, diff and diagnostics here stay as they are.
- **Diagnostics say exactly what happened.** `result.changes` lists added, changed, removed, renamed, unchanged, touched and skipped files; `result.diagnostics` (also `engine.ingestion_diagnostics["reindex"]`) lists the files actually parsed, reused and missed by the store, record counts, and scan, parse, build and total timings. Per-file entries in `ingestion_diagnostics["files"]` match `setup(folder)`.
- **Failures are carried, not retried forever.** A file that fails to parse is recorded in the manifest and skipped without re-parsing while its content is unchanged; editing it retries the parse. A corrupt or wrong-version manifest raises a clear error and is never overwritten; a failed re-index leaves the previous manifest file untouched. Deleting the manifest forces a full re-index, which is also how a parser change (for example enabling LiteParse) takes effect, because parser changes are not detected.
- **The win depends on parse cost.** Every candidate is hashed and the in-memory keyword index is rebuilt, so a folder of small text files gains little; PDFs, DOCX files and embedding providers are where skipping unchanged files pays. `benchmarks/folder_reindex_benchmark.py` measures a generated 200-document folder both ways. Record ids still change when files are added or removed.

`scan_folder(folder)` and `diff_folder_manifests(previous, current)` are the pure pieces underneath, for callers who only want the change set.

### Keeping a folder index in sync (prototype)

`ragsearch.watch.watch_folder` polls a folder and rebuilds its index when the contents change and settle, so a long-running process does not answer from a stale folder ([ADR-0018](./adr/ADR-0018-connectors-local-watch-first.md)). It is standard library only, needs no account and no network, and every `setup()` option passes through:

```python
from ragsearch.watch import watch_folder

watcher = watch_folder("contracts/", llm_provider=None, embedding_provider=None)
results = watcher.engine.search("termination clause", top_k=3)  # always the latest index
watcher.stop()
```

How it behaves:


- **Same files as the index.** The watcher snapshots exactly the candidate files `setup(folder)` would index, so hidden files, tables and unsupported types never trigger a rebuild. `include` and `exclude` filter both the snapshot and the index.
- **Debounced.** A change must stay quiet for `debounce` seconds (default 1.0) before rebuilding, so a burst of edits or a half-copied file rebuilds once; `max_wait` (default 30) caps how long continuous change can postpone a rebuild. Polling every `poll_interval` seconds (default 2.0) means staleness of up to `poll_interval + debounce` plus rebuild time.
- **Cheap rebuilds.** The whole index is rebuilt, but the embedding cache, and the persistent index cache when `cache_dir` is passed through, mean unchanged files are not embedded or parsed again. Record ids can move when files are added or removed, as with calling `setup()` again.
- **Failure keeps serving.** If a rebuild raises (for example every file was deleted), the previous engine keeps answering, `watcher.last_error` records the exception, `on_error` is called if given, and the retry waits for the next folder change. The initial build raises at startup, like `setup()`.
- **Callbacks.** `on_rebuild(engine, changed_paths)` fires after each successful swap; point an agent toolkit at the new engine with `toolkit.engine = engine`. There is no MCP `--watch` flag yet.
- **Signatures.** Change detection uses file size and modification time; pass `content_hash=True` to hash contents instead, catching same-size, same-mtime edits at the cost of reading every file on each poll. Keep `embeddings_dir` outside the watched folder.
- **Tables beside the folder.** Re-indexing and watching stay folder-of-documents tools. To keep a multi-source engine current, give `FolderWatcher` a rebuild callable that rebuilds the whole mix, `FolderWatcher("contracts/", rebuild=lambda: setup(["contracts/", "claims.csv"], ...))`: a folder change rebuilds and picks up the table's current contents, but a table change alone does not trigger a rebuild.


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

When the index holds a table, `as_tools(include_sql=True)` adds `query_table`: one read-only SQL `SELECT` over the table or tables, so the agent can filter, count, aggregate and join exactly ("how many open home claims per region?"). A single table is named `data`; in a multi-source index each table is named from its file (`claims`, `regions`), one table beside documents also answers to `data`, and `describe_index` lists the names. It needs `pip install 'ragsearch[sql]'` (DuckDB) and runs each query in a sandbox with no file or network access, a row limit and a timeout; see [the guide](./agent-tools.md#filters-counts-and-aggregates-with-sql).

The [agent tools guide](./agent-tools.md) has complete tool loops for the Anthropic and OpenAI APIs, and the budget, usage and error reference.

For agents you do not write yourself, the same tools are available over the Model Context Protocol:

```bash
pip install 'ragsearch[mcp,cohere]'
COHERE_API_KEY=... ragsearch-mcp /data/claims.csv
```

See [Serving an index over MCP](./mcp-server.md) for client configuration. `ragsearch-mcp /data/claims.csv --sql` also serves the SQL tool (`pip install 'ragsearch[mcp,sql,cohere]'` with the default Cohere embeddings), and several paths including a table, such as `ragsearch-mcp ./contracts/ ./claims.csv`, offer it automatically when the `sql` extra is installed.

## Diagnostics and incremental indexing

Ingestion diagnostics: after `setup()`, `rag_engine.ingestion_diagnostics` reports per-file fields:
- `source_path`: input file path used for setup.
- `selected_parser`: `structured/pandas`, `liteparse`, or `fallback`.
- `status`: `success` or `recovered_with_fallback`.
- `failure_reason`: empty string on success; the primary parser's error message when fallback recovery was used.
- `observability`: setup metrics (`stage`, `event`, and `metrics.setup_latency_ms`, `metrics.loaded_records`, `metrics.selected_parser`, `metrics.fallback_recovered`).
- For a folder or a list of paths, also `kind` (`folder`, `list` or `multi_source`) and `files`: one entry per file with `source_path` (relative to the folder), `status` (`success`, `recovered_with_fallback` or `skipped`), `selected_parser`, `records` and `failure_reason`. The top-level `status` is `success_with_skips` when any file was skipped. With `max_embedding_tokens` set, `estimated_embedding_tokens` reports the estimate that was checked.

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

Persistent index cache (opt-in, ADR-0017): `setup(path, cache_dir=".ragsearch-cache", ...)` saves the built index (parsed and chunked records, keyword postings and, for an embedded engine, the vectors) and reloads it on a later `setup()` over unchanged sources, skipping parsing, chunking, tokenizing, embedding and the dimension probe. It works for one file, a folder, a list of documents, a table and a multi-source list, embedding-free or embedded; a file added inside a listed folder or an edited table invalidates the entry, and the stored format is version 2, so an entry written before multi-source indexes is rebuilt once with the reason named; `ragsearch-mcp --cache-dir` is the same option for the server, so a client restart starts from the saved index.

- Invalidation is by fingerprint: each candidate file's path, size and modification time, plus the indexing configuration (chunking, embedding provider and model, `embedding_cache_id` when set, `include`/`exclude`, `on_error`). Any change rebuilds and overwrites the entry. Serving options such as `search_mode` do not invalidate. An edit that preserves both a file's size and its modification time is not detected; delete the entry to force a rebuild.
- `engine.ingestion_diagnostics["index_cache"]` reports `hit`, the miss `reason` when there is one, the entry `path`, `records`, and whether the entry was `saved`. A corrupt entry is rebuilt, never served and never an error.
- The cache holds a copy of the indexed text and vectors, so treat the directory like the data. With `cache_dir` and no `embeddings_dir`, the embedding manifest also lives there. `cache_dir` cannot be combined with `use_chromadb=True`: the ChromaDB collection is already persistent and `setup()` replaces it on every call.
- Measured on a generated 200-document folder (1,800 chunk records): embedding-free cold 0.79s, warm hit 0.18s; embedded restart with a warm embedding manifest 4.11s, warm hit 0.38s with a deterministic fake embedding model (provider latency excluded). Reproduce with `python benchmarks/index_cache_benchmark.py`.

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

Evaluation CLI, with the engine factory in [`samples/quickstart/build_engine.py`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/samples/quickstart/build_engine.py):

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

`python -m ragsearch.evaluation report` turns the same cases into one self-contained HTML page (no scripts, no network requests) that you can open or send to someone: headline hit rates and MRR, a chart and table per search mode, the questions that went wrong with what came back instead, and the unflagged misses, which are questions with no right record in the results and no weak-result flag.

```bash
# Keyword only, no key and no model download, on a folder or a CSV:
python -m ragsearch.evaluation report contracts/ --cases cases.json --embedding-provider none
python -m ragsearch.evaluation report claims.csv --cases cases.json --embedding-provider none

# Every mode the engine has (Cohere embeddings by default):
python -m ragsearch.evaluation report claims.csv --cases cases.json
```

The data path is one file or a folder of documents, as in `setup()`; `--include` and `--exclude` filter a folder. On a folder index the report names the source files and the file each top result came from. An embedding-free engine is measured in keyword mode only, and asking for `--modes semantic` or `--modes hybrid` on one is an error rather than a silent fallback. It calls `search()` only, so there is no LLM request; semantic and hybrid mode cost one embedding request per case each.

Options: `--out` (default `ragsearch-eval-report.html`), `--json` for the numbers as JSON, `--modes`, `--k`, `--title`, `--embedding-provider` and `--embedding-model`, `--engine-factory module.function` instead of a file or folder, and `--no-text` to leave the text and source file of the top results out. The page contains your questions and, unless you pass `--no-text`, the start of the top result for each, so treat it like the data. From Python, `ragsearch.eval_report.write_retrieval_report(engine, cases, "report.html")` writes the page and returns the numbers as a dict; `build_retrieval_report` and `render_retrieval_report` are the two halves.

### Evaluating an agent

`run_retrieval_eval` measures the search results. To measure an agent using the [tools](./agent-tools.md), `ragsearch.agent_eval.run_agent_eval(engine, tasks, model, ...)` runs each task through a model in a tool loop and reports the task success rate, turns, tool calls, tool error rate, tokens and an estimated cost. A task is a `question` plus expectations: `expected_text` in the final answer, `expected_record_ids` returned by a tool call, `expected_tools`, `forbidden_tools`, `max_tool_calls`.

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

`ragsearch.eval_generation.generate_eval_cases(engine, n=20, seed=0)` writes cases for you: it samples records and asks an LLM for a question and a short answer for each. Synthetic questions are easier than real ones, so read them before relying on them. See [Evaluating an agent that uses ragsearch](./agent-evaluation.md).

## Web interface and HTTP API

The web interface needs the optional `web` extra: `pip install 'ragsearch[web]'`. Without it, `run()`, `serve()` and `create_app()` raise `MissingOptionalDependencyError` naming that command, and nothing else in ragsearch needs Flask. There are three entry points, for three situations:

- **`rag_engine.serve()`** for scripts. It blocks until you press Ctrl+C, so it can be the last line of a script.
- **`rag_engine.run()`** for notebooks and interactive sessions. It starts the server in a background thread and returns immediately, so the cell finishes and the server keeps answering.
- **`rag_engine.create_app()`** for production. It returns the Flask app itself, without opening a socket, so a WSGI server can serve it (below).

All three serve the same routes. `serve()` and `run()` bind `127.0.0.1:8080` by default (this machine only) and take `host` and `port`, e.g. `rag_engine.serve(port=9000)`; `create_app()` binds nothing, so the WSGI server's bind address decides who can reach it.

In a script, use `serve()`:

```python
rag_engine.serve()  # blocks; press Ctrl+C to stop
```

Then open http://localhost:8080/, enter a query, and click **Submit**. Do not end a script with `run()` instead: `run()` returns immediately, the interpreter starts shutting down while the server thread still accepts connections, and `/query` and `/answer` then fail with HTTP 500 (`RuntimeError: cannot schedule new futures after shutdown`, from provider SDK thread pools). That is the bug `serve()` exists to fix; in a notebook, where the kernel stays alive, `run()` is the right call.

HTTP API:
- `POST /query` returns search results. It returns metadata only by default; set `include_details=true` in the request JSON to also get `citation` and `similarity`.
- `POST /answer` returns the same payload as `rag_engine.answer(...)`.
- `GET /data-info` returns the indexed file name, record count and columns.

### Production: serve `create_app()` with a WSGI server

`run()` and `serve()` use Flask's development server, which Flask says not to use in production ([Flask docs](https://flask.palletsprojects.com/en/stable/deploying/)): it is not designed to be particularly secure, stable, or efficient. For production, expose the app from a small module and let a WSGI server run it:

```python
# wsgi.py
import os
from pathlib import Path

from ragsearch import setup

app = setup(Path("data.csv"), os.environ["COHERE_API_KEY"]).create_app()
```

```bash
pip install 'ragsearch[web,cohere]' gunicorn
gunicorn wsgi:app  # Linux and macOS; add --bind 127.0.0.1:8080 to choose the address
```

On any platform, Waitress works instead: `pip install waitress`, then `waitress-serve wsgi:app`. Neither server is a ragsearch dependency; install the one you use.

Two things to know before deploying this way. First, each WSGI worker process imports `wsgi.py`, so each worker builds its own engine and index: keep the worker count small (the default of one is a sane start), and expect startup to take as long as `setup()` takes. Second, the security warning below applies unchanged: the app has no authentication, whichever server runs it.

> **Security:** the server has **no authentication**. Binding it to another interface, e.g. `rag_engine.serve(host="0.0.0.0")` or `gunicorn --bind 0.0.0.0:8080 wsgi:app`, lets anyone who can reach the port call `/answer` (spending your LLM and embedding API credits) and read your indexed data through `/query`, `/answer` and `/data-info`. `run()` and `serve()` log a warning when you do this; a WSGI server's bind address is yours to choose, so no warning is logged there. Keep the default `127.0.0.1` unless you need network access, and then put an authenticating reverse proxy in front.

## Providers, backends and retrieval-only engines

### Retrieval only: no LLM

If you only need `search()`, for example because an agent or your own code writes the answer, pass `llm_provider=None`. No LLM client is created and no LLM key is needed. The embedding provider still needs its key, in `embedding_api_key`:

```python
search_engine = setup(data_path, llm_provider=None, embedding_api_key=os.environ["COHERE_API_KEY"])

print(search_engine.search("Which claims involve water damage?", top_k=1)[0]["citation"])
```

With a local embedding model, no key is needed: `setup(data_path, llm_provider=None, embedding_provider="sentence_transformers")` (requires `pip install sentence-transformers`). With no embedding model at all, see below.

On a retrieval-only engine, `answer()` raises `LLMNotConfiguredError`, and the HTTP `/answer` route returns status 501.

### Embedding-free: keyword and grep only

`setup(data_path, llm_provider=None, embedding_provider=None)` builds an engine with no embedding model, no API key, no model download and no vector index. The file is indexed for keyword (BM25) search and grep only, so `search()` defaults to `mode="keyword"`, and `engine.as_tools()` and `ragsearch-mcp` work as usual. Nothing is cached and no embeddings directory is created. `mode="semantic"` and `mode="hybrid"` raise `EmbeddingsNotConfiguredError`, which says how to enable embeddings; they never fall back to keyword results silently. Options that need embeddings (`use_chromadb`, `embedding_model_name`, `embedding_api_key`, `embedding_base_url`, `embedding_cache_id`) are rejected with a `ValueError`. With an LLM provider configured, `answer()` answers from the keyword results.

To upgrade an embedding-free index to embeddings, call `setup()` again on the same file with an embedding provider. There is no stale index to clear, because nothing was written, and record ids are unchanged while the file and chunking are.

### Changing the embedding model

Embedding providers, selected with `setup()` parameters:
- `embedding_provider=None` (or `"none"`): embedding-free, keyword and grep only, as above
- `embedding_provider="cohere"` (default; needs `pip install 'ragsearch[cohere]'`)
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

Give a custom embedding model a string `model_name` (or `model`) attribute naming the model it calls, for example `model_name = "acme-embed-v1"`. The embedding cache records that name and uses it to detect a model change: without it, the model is identified by its class name alone, so switching the same class to a different model with the same vector dimension would silently reuse vectors from the old model. A dimension change is caught either way.

When the derived identity still cannot tell two vector spaces apart, pass an explicit one: `setup(..., embedding_cache_id="acme:embed-v1")` (the same keyword on `RagSearchEngine` when you build it directly). It replaces the derived identity entirely. Cases it exists for: a custom provider with no `model_name` to expose, one model name served by two endpoints with different weights (the endpoint is not part of the derived identity), or a model whose weights or text preprocessing changed behind an unchanged name.

#### The embedding identity is a cache compatibility contract

Cached embeddings, and a persistent index saved with `cache_dir`, are reused only while the identity recorded with them matches the current engine's. The derived identity is the adapter class name plus the model name (`CohereEmbeddingAdapter:embed-v4.0`, `OpenAIEmbeddingAdapter:text-embedding-3-small`, `OllamaEmbeddingAdapter:nomic-embed-text`, `SentenceTransformersEmbeddingAdapter:all-MiniLM-L6-v2`), or the class name alone for a custom model with no model attribute. An explicit `embedding_cache_id` is used verbatim instead. `engine.embedding_model_id` shows the identity in force.

What changes it: switching `embedding_provider` or `embedding_model_name`, renaming a custom model class, changing its `model_name`/`model` attribute, or passing a different `embedding_cache_id`. Any of those re-embeds every record once (with a warning naming the old and new identities) and rebuilds a persistent index, after which the rebuilt cache is reused. That one-time cost is deliberate: vectors from two models are not comparable, and mixing them would corrupt retrieval silently.

What must never change silently: the identity itself. Two engines with the same identity are asserting they produce vectors in the same space, so if you set `embedding_cache_id` yourself, keep it stable for one model and change it whenever the model, its weights or the text preprocessing change, even when the model name stays the same. The same rule binds ragsearch's own releases: renaming an adapter class, renaming its model attribute, changing the identity format or changing a provider's default model invalidates every user's cache, so such a change is announced in the changelog under "Changed" as a one-time re-embed, never shipped as a quiet refactor. The built-in identities are pinned by tests so an accidental rename fails CI.

Migrating: adopting `embedding_cache_id` where you had none changes the identity, so the first run re-embeds once and rebuilds any persistent index. To keep an existing cache whose vectors really are from the same model, set `embedding_cache_id` to the identity the cache already records (the `embedding_model` field of the manifest in your embeddings directory, or `engine.embedding_model_id` from a run without the option), then change it only when the model changes. Deleting the embeddings directory, or the `cache_dir` entry, always forces a clean rebuild. Without `embedding_cache_id`, nothing about the identity or the cache format changes: caches written by earlier versions keep matching.

`setup()` probes the embedding model to find the vector dimension. If the probe fails (an invalid response shape, a provider or network error), `setup()` raises `EmbeddingProbeError` (a `RuntimeError`) explaining what failed, instead of guessing a dimension. An unknown or retired model name raises `ModelNotFoundError` naming the parameter to change.

### Changing the LLM provider

LLM providers:
- `llm_provider="cohere"` (default; needs `pip install 'ragsearch[cohere]'`)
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

ChromaDB is an **optional extra**, not part of the base install:

```bash
pip install 'ragsearch[chromadb]'
```

`pip install 'ragsearch[chromadb]'` works on Python 3.10–3.14. For development, `poetry install --extras chromadb` needs Python 3.11+, because the lock file's `onnxruntime` has no 3.10 build.

Without it, `setup(..., use_chromadb=True)` raises `MissingOptionalDependencyError` with that command. The extra is kept out of the base install because the current chromadb releases (up to 1.5.9) have unpatched upstream advisories, including [GHSA-f4j7-r4q5-qw2c](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) (CVE-2026-45829, pre-authentication code injection), [GHSA-36p7-vc44-83pf](https://github.com/advisories/GHSA-36p7-vc44-83pf) and [GHSA-2wm9-hf6c-p5cr](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr). They affect **Chroma's server** (its FastAPI endpoints and multi-tenant auth), not the embedded `PersistentClient` that ragsearch uses. Security scanners still flag any environment that installs it.

`use_chromadb=True` takes a ChromaDB persistence directory (`chromadb_sqlite_path`, passed to `chromadb.PersistentClient(path=...)`) and a collection name. `setup()` indexes `data_path` into that collection with your configured embedding provider, and `search()`, `answer()`, keyword and hybrid modes and `engine.as_tools()` work as they do with FAISS. No ChromaDB embedding function is attached to the collection, so no model is downloaded and queries are embedded by the same provider as the documents:

```python
chroma_engine = setup(
    data_path,
    llm_api_key,
    use_chromadb=True,
    chromadb_sqlite_path="chroma_data",
    chromadb_collection_name="insurance_claims",
)
```

The named collection is **replaced with a fresh index of `data_path` on every `setup()` call**, mirroring the in-memory FAISS backend, which also starts empty. Do not point ragsearch at a collection whose existing contents you want to keep, and note that a `setup()` that fails while indexing leaves the new collection empty or partly indexed. The embedding cache still applies, so re-running `setup()` on an unchanged file does not re-embed unchanged records.

`chroma_engine.chromadb_search(query, top_k)` queries the collection directly and returns Chroma's raw result dict, not ragsearch results with citations. The query is embedded with the engine's configured embedding model. It only works for collections indexed by ragsearch; query a collection created outside ragsearch with chromadb itself.

ChromaDB's anonymized telemetry is on by default in the chromadb client; set the `ANONYMIZED_TELEMETRY=False` environment variable to turn it off.

### Customizing the web interface
Edit `index.html` in `libs/ragsearch/templates` to adjust the UI layout.

