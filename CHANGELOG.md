# Changelog

All notable changes to ragsearch are documented here. Each pull request adds its own entry under
**Unreleased**; the section is renamed to the version number when a release is cut.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **LangChain and OpenAI Agents SDK examples, plus a synthetic finance cookbook** (#9).
  `examples/langchain_tools.py` wraps `engine.as_tools()` as LangChain `StructuredTool` objects and
  `examples/openai_agents_tools.py` wraps `toolkit.openai_tools()` as Agents SDK `FunctionTool`
  objects; both run offline in embedding-free mode with no key (and say so plainly when the
  framework is not installed, dispatching through the toolkit instead), and the live agent in each
  is opt-in behind `--live`, clearly marked as the part that needs a provider key. Neither framework
  becomes a dependency. `examples/finance_cookbook.py` and `docs/cookbook-finance.md` convert #9 to
  synthetic, publishable data: three fictional annual reports and an invented prices table,
  generated in code, indexed together with multi-source `setup([folder, table])` for cited search
  plus `query_table` aggregation, with no real filing or market data.
- **An explicit embedding cache identity** (#96, #97).
  `setup(..., embedding_cache_id="acme:embed-v1")`, and the same keyword on
  `RagSearchEngine`, name the vector space the embedding cache is validated
  against, replacing the derived identity (adapter class name plus model
  name, for example `CohereEmbeddingAdapter:embed-v4.0`). It exists for a
  custom embedding provider with no string `model_name` or `model` attribute,
  which was identified by class name alone: switching it to another model
  with the same vector dimension silently reused stale vectors. It also
  tells apart one model name served by two endpoints with different weights.
  Cached embeddings, and a persistent index saved with `cache_dir`, are
  reused only while the identity is unchanged; changing it re-embeds once
  and rebuilds the index, with the warning naming both identities. Custom
  providers should still expose a `model_name` naming the model they call.
  The identity string is now documented as a cache compatibility contract
  (advanced usage, ADR-0006 amendment 2, CONTRIBUTING): renaming an adapter
  class or its model attribute, changing the identity format or changing a
  default model invalidates user caches and will be announced under
  "Changed" as a one-time re-embed, and the built-in identities are pinned
  by tests so an accidental rename fails CI. **No existing cache is
  invalidated by this change:** without `embedding_cache_id` the derived
  identity, the manifest format and the persistent index fingerprint are
  exactly as before. First adopting the option is an identity change and
  re-embeds once, unless it is set to the identity the cache already
  records, which keeps that cache.

- **A blocking web server for scripts, and a WSGI-ready Flask app** (#98).
  `engine.serve(host="127.0.0.1", port=8080)` serves the browser interface and
  HTTP API and blocks until Ctrl+C, so it can be the last line of a script.
  `engine.create_app()` returns the Flask app itself (routes `/`,
  `GET /data-info`, `POST /query`, `POST /answer`) without opening a socket or
  starting a thread, for production WSGI servers such as gunicorn or waitress;
  the advanced usage guide shows a `wsgi.py` example and the production and
  no-authentication warnings. `engine.run()` is unchanged (non-blocking, for
  notebooks) and now builds its app through `create_app()`, as does `serve()`.
  All three need the optional `ragsearch[web]` extra, keep the 127.0.0.1
  default where they bind, and keep the no-authentication warning when binding
  beyond localhost.


- **A multi-source index: documents and tables behind one engine** (ADR-0019).
  `setup(["contracts/", "claims.csv", "regions.csv"])` mixes document paths,
  folder(s) and tables (CSV, JSON, Parquet) in one explicit list, and several
  tables sit behind one engine and tool set. Every result names its source
  file by a path relative to the entries' common parent, citations carry
  `source_kind` and a table row's `table_name`, `engine.sources` lists every
  source with its kind and record count, and `describe_index` does the same
  with each table's SQL name and columns. SQL table names come from the file
  stem, sanitised, with collisions numbered in list order (`claims`,
  `claims_2`, `order_table`); one table beside documents also answers to
  `data`, several tables have no `data` alias, and `query_table` joins them
  under the same read-only sandbox. Documents chunk by default and table
  rows stay whole. A missing or unsupported explicit entry follows
  `on_error`; a duplicated file always raises. One file, a folder of
  documents (tables inside still skipped and reported, with the list form
  named as the fix) and a list of document paths behave exactly as before.
  `ragsearch-mcp ./contracts/ ./claims.csv` serves the mix and offers
  `query_table` automatically when the `sql` extra is installed (`--sql`
  makes it required); a single path is unchanged. Embedding-free mode works
  end to end. The persistent index cache covers the mix; its stored format
  is now version 2 (the source list and each named table's frame), so a
  version 1 entry is rebuilt once with the reason named. Folder re-index
  and watch stay folder-of-documents tools; the watcher's rebuild callable
  can rebuild the whole mix when the folder changes.
- **LiteParse support: scanned PDFs and images, with page-level citations**
  (#102, #83). When the official LiteParse `lit` CLI is installed
  (`npm i -g @llamaindex/liteparse@2.15.0`, the version verified against;
  the pip and cargo installs ship the same CLI), ragsearch uses it
  automatically for PDF, Word and image files: `lit parse <file> --format
  json`, OCR included, one indexed record per page, and search and agent
  tool citations carry the `page` number. Images (`.png`, `.jpg`, `.jpeg`,
  `.gif`, `.bmp`, `.tiff`, `.webp`, `.svg`) and `.doc` are indexable only
  this way; without `lit` their error names the install step, and PDF/DOCX
  keep using the built-in parser exactly as before. `RAGSEARCH_LITEPARSE_CLI`
  points at a specific `lit` executable (a broken value is an error, not a
  silent fallback) or is set to `off` to disable LiteParse. ragsearch never
  downloads LiteParse: no `npx --yes`. A LiteParse failure or timeout (300s,
  sized for OCR) falls back to the built-in parser for PDF/DOCX in
  `setup()`; DOCX through LiteParse needs LibreOffice, and without it that
  fallback is what runs. The old invented `<cli> --json <file>` contract is
  gone, and text/Markdown/HTML always use the built-in parser. Installing
  or removing LiteParse invalidates a persistent index cache.

- **A retrieval evaluation report in one command.** `python -m ragsearch.evaluation report data.csv --cases cases.json` indexes the file, runs the cases in every search mode the engine has and writes `ragsearch-eval-report.html`: hit rates and MRR per mode with a chart, the questions that went wrong with what came back instead, and the misses that came back without the weak-result flag. The page is one self-contained file with no scripts and no network requests. It makes no LLM request. The data path can be a folder of documents, and `--embedding-provider none` runs it keyword only with no key, on a folder or a CSV; `--include` and `--exclude` filter a folder as in `setup()`. On a folder index the report names the source files and the file each top result came from. `ragsearch.eval_report` has `build_retrieval_report`, `render_retrieval_report` and `write_retrieval_report` for use from Python. This revives the report first proposed in #177, adapted to embedding-free setup, the folder index and the hybrid fusion rewrite.
- **Copy-paste MCP client configurations.** The MCP guide now gives verified
  no-key and Cohere configurations for Claude Desktop, Claude Code, Cursor
  and VS Code, all starting the registry install command
  `uvx --from 'ragsearch[mcp]==0.4.0' ragsearch /absolute/path` (the Cohere
  variant adds the `cohere` extra and the key). Each client's file location
  and format follow its current official documentation, including VS Code's
  portable `mcpServers` format in `~/.copilot/mcp-config.json` or a
  workspace-root `.mcp.json`, with the deprecated `.vscode/mcp.json` `servers`
  format called out as not for new setups.
- **A benchmarks page with reproducible numbers.** `docs/benchmarks.md` compares the
  four search modes (hybrid, keyword, semantic with a local `all-MiniLM-L6-v2` model,
  and embedding-free keyword) on the cookbook tickets and the BEIR SciFact and
  NFCorpus test sets plus a synthetic identifier set, with hit@1, hit@3, MRR@10,
  nDCG@10 and the raw counts behind the rates, and records the measured install
  size and package count, time to first cited result with no key, and MCP cold and
  warm start for 0.4.0. `benchmarks/retrieval_benchmark.py` gains the
  `embedding-free` method, `mrr@10` and raw hit counts, and the new
  `benchmarks/first_run_benchmark.py` measures the install footprint, the
  embedding-free first cited result and the MCP start in whatever environment it
  runs in. The page compares ragsearch modes with each other only; it makes no
  claim about other libraries, and it states its limits (one small local embedding
  model, long-document public sets, a hand-written 10-case cookbook set).

- **Persistent index cache, opt-in** (ADR-0017). `setup(..., cache_dir=...)`
  saves the built index (parsed and chunked records, BM25 postings and, for an
  embedded engine, the vectors as a float32 NumPy file) and reloads it on a
  later `setup()` over unchanged sources, skipping parsing, chunking,
  tokenizing, embedding and the dimension probe. `ragsearch-mcp --cache-dir`
  is the same option for the server, so an MCP client restart starts from the
  saved index. Invalidation is by fingerprint (each candidate file's path,
  size and modification time, plus the indexing configuration): a changed,
  added, removed or touched source, or a chunking, embedding model,
  include/exclude or on_error change, rebuilds with the reason in
  `engine.ingestion_diagnostics["index_cache"]`. A corrupt entry is rebuilt,
  never served and never an error; writes are atomic and checksummed, and no
  pickle is loaded. Without `cache_dir` nothing changes. `cache_dir` cannot be
  combined with `use_chromadb=True`, whose collection is already persistent
  and replaced on every call. Measured on a generated 200-document folder
  (1,800 chunk records, medians of 5): embedding-free cold 0.79s, warm hit
  0.18s; embedded restart with a warm embedding manifest 4.11s, warm hit
  0.38s with a deterministic fake embedding model. Reproduce with
  `python benchmarks/index_cache_benchmark.py`.

- **Folder re-index with change detection** (`ragsearch.folder_reindex`).
  `reindex_folder(folder, manifest_path=..., previous_engine=...)` fingerprints
  every candidate file (SHA-256, size, modification time) into a JSON manifest
  that holds no document text, diffs the next scan against it, and re-parses
  only added or changed files: unchanged, renamed and content-identical files
  reuse the previous engine's parsed records, removed files drop out, a touched
  but identical file is not re-parsed, and a parse failure is carried forward
  until the file changes. `result.changes` reports added, changed, removed,
  renamed, unchanged, touched and skipped files, and diagnostics (also on
  `engine.ingestion_diagnostics["reindex"]`) list the files actually parsed,
  reused and missed by the record store, with scan, parse, build and total
  timings. Without a record store the change set is still exact but parsing is
  full, and the diagnostics say so; the record-store interface
  (`load_records(source_path, fingerprint)`) is the seam a persistent index
  will plug into. `scan_folder()` and `diff_folder_manifests()` expose the pure
  detection pieces. A corrupt manifest raises and is never overwritten, and a
  failed re-index leaves the previous manifest untouched. Measured on a
  generated 200-document folder with `benchmarks/folder_reindex_benchmark.py`
  (embedding-free): 200 text documents at about 600 words each took a median 1595 ms full versus 694 ms with one file changed (2.3x, 1 parsed and 199 reused), and 200 PDFs took 5106 ms full versus 684 ms with one file changed (7.5x); the remaining incremental cost is hashing plus rebuilding the in-memory keyword index. Renamed files keep their parsed records but are
  re-embedded, because the embedding cache key includes the source path.

- **Local folder watch prototype, the first connector (ADR-0018).**
  `ragsearch.watch.watch_folder(folder, **setup_options)` polls a folder
  (standard library only, no account, no network) and rebuilds its index
  when the contents change and settle: a snapshot of exactly the files the
  folder index would read, a debounce window so bursts of edits rebuild
  once, a `max_wait` cap, and honest failure (a failed rebuild keeps the
  previous engine serving, records `watcher.last_error`, and retries on the
  next change). `on_rebuild(engine, changed_paths)` lets agent-tool users
  swap `toolkit.engine`; there is no MCP `--watch` flag yet. ADR-0018 also
  carries the demand assessment (local watch before remote sources, per the
  roadmap) and a Google Drive read-only design note covering auth model,
  scopes, token storage and rate limits, with the maintainer decision that
  must precede any Drive code. No Drive code ships in this change.

- **Consulting and support page.** `docs/consulting.md` describes fixed-scope
  help from the maintainer for teams putting retrieval over their own tables
  and documents into production, with insurance and document workflows first:
  a production RAG review, an integration sprint and a support retainer, each
  with deliverables and boundaries, plus how an engagement works and how to
  make contact. It states plainly that the library stays MIT licensed and
  complete, with nothing gated behind paid help. The page is in the docs site
  navigation under Support, in the docs index and in `llms.txt` (which the
  test suite requires for every published guide); it is not linked from the
  README.
- **DOCX files are read whole.** The built-in DOCX parser now reads headers,
  footers, text boxes, footnotes and endnotes as well as paragraphs and
  tables, so a document whose text lives in a letterhead, a sidebar or a
  footnote is no longer indexed empty or in part. Order is per section:
  headers, body, footers, with notes at the end and a text box after the
  paragraph it is anchored in. A header or footer repeated across sections,
  linked or copied, is indexed once; first-page and even-page variants count
  only when the document enables them, so a stale part Word no longer shows
  stays out. The DrawingML and VML copies of a text box are read once.
  Comments and shape text stored without a text box body (for example
  SmartArt) are still not read, and scanned PDFs still need OCR (#83).

### Changed

- **Post-release housekeeping: public links point at the live surfaces.**
  0.4.0 shipped on 22 Dec 2026, the documentation site is live at
  https://mrutunjay-kinagi.github.io/ragsearch/ and the official MCP
  Registry listing `io.github.mrutunjay-kinagi/ragsearch` 0.4.0 is active,
  so the README, docs index, docs landing page, MCP guide and `llms.txt`
  now link to both, and `llms.txt` states the current release. The
  `pyproject.toml` documentation URL moves from the GitHub `docs/` folder
  to the site, with an MCP Registry project URL added; both reach PyPI at
  the next release, because published metadata is frozen. `server.json`
  `websiteUrl` now points at the site's MCP page and reaches the registry
  with the next listing version. Stale wording swept in the same change:
  the roadmap records 0.4.0 as shipped (0.5.0 is next, with the official
  registry listing done), advanced usage no longer calls whole-document
  context planned, and the maintainer checklists record the docs deploy
  and registry publish as done, with the repository website field and
  topics still maintainer clicks. No code or install command changed;
  ChromaDB remains a supported optional extra.

- **Performance pass on larger corpora, with a reproducible benchmark.**
  `benchmarks/perf_benchmark.py` profiles setup and search on a synthetic
  10,000-record table and a 500-document folder, embedding-free and with a
  local embedder standing in for a local model; `docs/performance.md` has the
  method and the before/after numbers. Profiling found setup dominated by
  non-embedding work: the embedding cache manifest was written indented,
  which forces Python's pure-Python JSON encoder over millions of floats (the
  single largest cost of embedded setup); index building, cache keys and
  vector-store inserts built a pandas Series per record via `iterrows()`;
  FAISS inserts were one record at a time; and BM25 recomputed per-posting
  arithmetic per search, sorted every match, and scanned whole posting lists
  for hybrid candidate checks. The manifest is now written compact (older
  indented manifests still load, and cache keys are unchanged), those paths
  use column lists and record dicts, `VectorDB` gained a validated
  `insert_many` like the ChromaDB backend, and BM25 precomputes its
  term-frequency factors, selects top-k with a heap, and probes posting lists
  by binary search. On the benchmark machine, embedded setup of the
  10,000-record table fell from 21.70 s to 8.84 s (warm cache 23.99 s to
  10.12 s), embedding-free table setup from 5.39 s to 4.33 s, keyword search
  p50 on the table from about 3.7 ms to about 2.5 ms, and peak process RSS
  from 689 MB to 420 MB. Ranking, scores and result shapes are unchanged.
  The docs also note the FAISS OpenMP thread setting for CPU-quota
  containers, where the default thread count oversubscribes and semantic
  search gets much slower; ragsearch does not set it, as it is process-wide.

### Fixed

- **Scripts ending in `engine.run()` no longer have to fail with HTTP 500**
  (#98). `run()` returns immediately, so a script that ended right after it
  left the server thread accepting connections while the interpreter shut
  down, and `/query` and `/answer` failed with
  `RuntimeError: cannot schedule new futures after shutdown` from provider SDK
  thread pools. Scripts should end with the new blocking `engine.serve()`
  instead; the `threading.Event().wait()` workaround is no longer needed.
  `run()` itself keeps its non-blocking behaviour for notebooks.

## [0.4.0] - 2026-12-22

### Added

- **MCP registry listing assets and a `ragsearch` command alias.** `server.json`
  in the repository root describes the server for the official MCP Registry
  (`io.github.mrutunjay-kinagi/ragsearch`): the PyPI package run as
  `uvx --from 'ragsearch[mcp]==<version>' ragsearch <path>`, the no-key
  keyword-and-grep install, with one required argument for the file or folder
  to index. Registry clients launch a PyPI package by an executable named
  after the package, so `ragsearch` is now installed as an alias of
  `ragsearch-mcp` (same entry point); without it a registry install could not
  start. The README carries the `mcp-name:` ownership marker the registry
  checks against the PyPI description, so the listing can be published once
  the version in `server.json` is on PyPI; the maintainer steps are in
  `.github/maintainer-mcp-registry.md`. Tools now report a title and a
  read-only annotation, and the server reports its package version, so
  clients can show what the tools do and that none of them writes. The MCP
  guide now leads with the no-key install, shows the uvx form and a Cursor
  configuration, and the README MCP snippet shows the no-key and with-key
  installs separately.
- **Examples and a comparison page.** `examples/` has three runnable examples that work offline
  with no API key: cited search over a folder of documents (embedding-free), `engine.as_tools()`
  over a CSV driven by a scripted fake model, and MCP client configuration for Claude Code and
  Claude Desktop with verification steps. Each is smoke-tested as a subprocess with provider keys
  removed from the environment. `docs/comparison.md` compares ragsearch with LangChain,
  LlamaIndex and vector databases, including when to use those instead and ragsearch's honest
  limits; it is in the docs site navigation, the docs index, the README and `llms.txt`.
  `ROADMAP.md` is rewritten for the current state: 0.3.0 shipped, the unreleased 0.4.0 contents
  (folder index, embedding-free setup, slim base extras, whole-document context, ChromaDB,
  measured hybrid ranking), 0.5.0 as the MCP front door, 0.6.0 as teams and connectors, and an
  honest not-planned section. The library stays MIT and local-first; a hosted endpoint is a
  possible separate service, not a promise, and nothing has a date.

- **The documentation site is deploy-ready** (#111). The Sphinx site now has a
  curated API page generated from docstrings (`setup()`, `RagSearchEngine`,
  errors) in the navigation, a landing page grouped as Getting started,
  Guides, Reference and Architecture decisions, and the package version read
  from `pyproject.toml` instead of a stale hardcoded one. It builds with zero
  warnings using only the docs dependency group (`docs/conf.py` mocks runtime
  imports that are not installed). Deployment is GitHub Pages from `master`;
  the workflow file and the Pages setting need maintainer clicks, spelled out
  in `.github/maintainer-docs-site.md`. The site URL, the README link and the
  PyPI documentation URL follow once the first deploy is live.
- **Embedding-free setup mode** (#182). `setup(path, llm_provider=None, embedding_provider=None)`
  builds an engine with no embedding model, no API key, no model download and no vector index:
  the file is indexed for keyword (BM25) search and grep only, `search()` defaults to keyword
  mode, and the agent tools work as usual. Semantic and hybrid search raise the new
  `EmbeddingsNotConfiguredError` (a structured `embeddings_not_configured` error object from the
  tools), which says how to enable embeddings; they never fall back to keyword results silently.
  With an LLM configured, `answer()` answers from the keyword results. Nothing is cached and no
  embeddings directory is created, so upgrading later is just `setup()` again with an embedding
  provider. FAISS, the Cohere SDK and Flask are now imported only when used, so the
  embedding-free path loads none of them (and never PyTorch). **Changed behaviour:**
  `ragsearch-mcp file.csv` with no `COHERE_API_KEY` in the environment now serves keyword and
  grep search instead of exiting with a missing-key error, and logs a warning on stderr saying
  so; with the key set it uses Cohere as before, `--embedding-provider` picks a provider
  explicitly, and an explicit provider without its key still fails. The README no-key first run
  now uses this mode instead of local sentence-transformers embeddings.
- **A folder of documents as one index** (ADR-0016). `setup("contracts/")` or `setup(["a.pdf", "b.docx"])` builds one engine over all the documents: the folder is read recursively in path order, hidden files are skipped, and every result names its file by a path relative to the folder, so two files with the same name in different subfolders stay distinct. Documents only (PDF, DOCX, HTML, Markdown, text): a table or unsupported file in the folder is skipped and reported, a list that names a table raises and says to index it on its own, and one corrupt, empty or scanned file does not stop the rest. `engine.ingestion_diagnostics["files"]` lists every file with its status, parser, record count and skip reason; `setup()` raises only when no file gave any text, or with `on_error="raise"`. `include` and `exclude` filter a folder by glob, and `max_embedding_tokens` refuses to index, before any embedding request, when the estimated tokens to embed exceed the limit. The embedding cache is named after the folder and keyed per file, so adding a file embeds only that file. `engine.search(query, source=...)` and the agent tools' `search` and `grep` take an optional `source` (a file path or a glob), `describe_index` lists the files with their passage counts, grep matches name their file, and `ragsearch-mcp` accepts a folder or several document paths, with `--include`, `--exclude` and `--max-embedding-tokens`. A single file behaves exactly as before. **Changed results:** an engine holding several source files is now described to agents as that many documents, and tool results report a relative source path in full instead of only the file name, which is what tells duplicate names apart; absolute paths still collapse to the file name unless `full_source_paths=True`. Record ids are positions in the whole index and change when a file is added or removed, and ranking is not spread across files.

- **A roadmap and issue templates** (#113, #115). `ROADMAP.md` lists what is planned for the next releases and what is not planned. `.github/ISSUE_TEMPLATE/` has a bug report form (version, Python, providers, a script that reproduces it, the full error) and a feature request form.
- **The rest of the trust pack** (#115, #113). `CONTRIBUTING.md`,
  `SECURITY.md`, `CODE_OF_CONDUCT.md` and a pull request template, so a
  stranger can contribute, report a vulnerability privately, and find the
  project rules. The roadmap and issue templates landed separately, above.
- **A reranker can now bring in a result from outside `top_k`** (#116). With a reranker, `search()` retrieves a pool of `max(4 * top_k, 20)` results, gives the reranker all of them and returns the first `top_k` of its answer. Before, the reranker got only `top_k` results and could only reorder them. `setup(..., candidate_k=...)` sets the pool size. Without a reranker nothing changes: exactly `top_k` results are retrieved. The pool costs no extra embedding request. **Changed results:** an engine with a custom reranker now passes it more results, so what it returns can change. Measured with a small cross-encoder on three datasets, the wider pool helped on one and made no clear difference on two; see the amendment to ADR-0007.
- **A retrieval benchmark script** (#169). `benchmarks/retrieval_benchmark.py` measures the search modes on public BEIR datasets, on identifier lookups built from them and on the cookbook's tickets, with a local embedding model, and prints hit rates and nDCG per mode. It reproduces the table in ADR-0013. It is a development tool: it is not in the installed package and not run by the tests, which cover its ranking and metric code offline.

### Changed

- **Breaking: Flask and Cohere are optional extras, not base dependencies.** The web interface
  (`engine.run()`) now needs `pip install 'ragsearch[web]'`, and the Cohere provider needs
  `pip install 'ragsearch[cohere]'`. Cohere is still the default embedding and LLM provider, so
  this changes the install command for the default path: `pip install ragsearch` followed by
  `setup(path, key)` now raises `MissingOptionalDependencyError` naming
  `pip install 'ragsearch[cohere]'`, instead of working. Migration: add the extra you use
  (`ragsearch[cohere]` for the default providers, `ragsearch[web]` for `engine.run()`,
  `ragsearch[mcp,cohere]` for the MCP server with its default Cohere embeddings). Nothing else
  changes: provider names, defaults, model ids and results are the same, and the other providers
  (openai, ollama, sentence_transformers) never needed either package. Importing ragsearch no
  longer imports Flask or Cohere at all; both are imported lazily, only when the feature is used,
  and the missing-extra error replaces the old `RuntimeError: Cohere SDK is not installed`.
  Measured on Python 3.12 with a clean venv and no pip cache, base install before and after:
  48 packages down to 16 (including pip itself), 74.4 MB down to 59.4 MB downloaded, and 325 MB
  down to 261 MB installed in site-packages. Install time (162s to 88s, no pip cache) and import
  time (median 4.5s to 1.9s) also fell in the same measurement, on a shared machine, so those
  two numbers are indicative only. The remaining base dependencies are the core path itself
  (FAISS, pandas, numpy)
  and the built-in document parsers (pypdf, python-docx, beautifulsoup4).

- **`answer()` sends the whole source document when it fits** (#120). For a chunked result, the context sent to the LLM was the matched chunk only, so a fact elsewhere in the same document (the parties named in a contract, say) never reached the model. Now, when the whole document fits the remaining `max_context_tokens` budget, it is sent once per document, marked `scope: full document`; a document that does not fit falls back to its matched chunk, so long documents behave as before. Score order, the budget cap and citation order are preserved, and citations still point at the matched chunk. The result gains `context_whole_documents` and `whole_document_context`; `context_sources` now counts the blocks sent, which can be fewer than the results when several chunks share one expanded document. **Changed results:** answers over chunked documents can change, and a whole document can use budget that would have held other sources (reported via `context_truncated`). For the old chunk-only context, pass `whole_document_context=False` to `setup()` or to a single `answer()` call.
- **Cohere search queries are embedded as queries** (#92). Cohere's embedding models expect `input_type="search_query"` for a query and `"search_document"` for a record; ragsearch sent `search_document` for both. The Cohere adapter now has `embed_query()`, and the engine uses a model's `embed_query(texts)` for search queries when it defines one, and `embed(texts)` otherwise, so the other providers and custom models are unchanged. Indexed records are embedded as before: no cache is invalidated and nothing is re-embedded. **Changed results for Cohere:** similarity values are lower, and the order of semantic and hybrid results can change. Measured with `embed-v4.0` on the cookbook's support tickets: the right ticket was first for 9 of 10 questions both before and after (a different one missed), so this set shows no gain in ranking; the right ticket's mean similarity fell from 0.45 to 0.39. The weak-result threshold of 0.3 separated on-topic from off-topic questions better after the change (0.31 or more against 0.26 or less; before, one off-topic question scored 0.32). To keep the old behaviour, build the model with `CohereEmbeddingAdapter(client, query_input_type="search_document")`.
- **Hybrid search ranks a paraphrased answer above a record that only shares a common word** (#169). Hybrid mode used reciprocal rank fusion, which gave a record a full share for each ranking it was in: a ticket that shared the word "night" with a question outranked the ticket that answered it in other words. The fused score is now half the similarity (rescaled over the candidates) and half the share of the query that the record contains, and a record that holds an identifier from the query (a rare word with a digit, such as `CLM-1003`) comes first, also when the identifier is inside a sentence. On nine datasets the right record is first in 0.586 of cases (0.491 before) and nDCG@10 is 0.617 (0.570); it is a trade, slightly worse where keyword search is the stronger side (TREC-COVID nDCG@10 0.563, was 0.609). See the amendment to ADR-0013. **Changed results:** the order of `mode="hybrid"` results, which is the default of the agent tools and the MCP server; `fusion_score` now runs from 0 to 1 (above 1 for an identifier match) instead of at most 2/61. `semantic` and `keyword` modes, and so `search()` and `answer()` by default, are unchanged. New in `ragsearch.lexical`: `BM25Index.query_evidence()`, `BM25Index.identifier_matches()` and `evidence_weighted_fusion()`; `reciprocal_rank_fusion()` stays.
- **The dataset analytics cookbook is rewritten and tested** (#112). `docs/cookbook-dataset-analytics.md` now walks through one table of support tickets (`samples/cookbook/`): questions by meaning, by exact value and by counting (the `query_table` SQL tool), the weak-result signal, and a retrieval evaluation that compares the three search modes. Its examples run without an API key, except `answer()`, and run in the test suite. The notebook is generated from the page by `.github/ci/build_cookbook_notebook.py`, and a test fails when the two differ. The old page used examples that plain retrieval could not answer.

- **README slimmed for a 60-second decision** (36 KB to about 9 KB): one-line
  description, installation, the three ways to use ragsearch, and a no-API-key first run,
  verified end to end. (That first run originally used local sentence-transformers
  embeddings; it now uses the embedding-free mode above.) Advanced
  usage, the web interface and parser troubleshooting moved to
  `docs/advanced-usage.md` and `docs/troubleshooting.md`; `llms.txt` and the
  docs index updated, with the hybrid fusion, reranker candidate pool,
  Cohere query embedding and scanned PDF wording from this release carried
  into the moved pages.
- **Package keywords.** Added `agent-tools`, `hybrid-search` and `bm25`,
  which describe shipped features. No version change; takes effect on the
  next release.


### Fixed

- **The MCP server reports its version.** The `initialize` handshake's `serverInfo.version`
  was an empty string; it now carries the installed ragsearch version from package metadata,
  so MCP clients and registries can tell which release they are talking to.
- **Stale ChromaDB wording removed.** `SECURITY.md`, `CONTRIBUTING.md` and the maintainer
  metadata checklist still described ChromaDB mode as deprecated and removed in 0.4.0, after
  the #76 fix reversed that. They now say the mode works, the named collection is replaced on
  every `setup()`, and the extra stays optional because of the upstream server advisories.
- **A scanned PDF says what is wrong** (#83). A PDF with no text layer raised `NoDataFoundError: No data found in parsed input file`. The message now adds that the PDF has no extractable text, that ragsearch does no OCR, and how to run OCR first. A PDF in which only some pages have no text is still indexed, and now logs a warning that names those pages; before, they were dropped without a sign. There is still no OCR in ragsearch.

- **ChromaDB mode works (#76).** `setup(..., use_chromadb=True)` used to pass no vector backend to
  the engine, so `data_path` was never indexed and `search()` and `answer()` failed with
  `'NoneType' object has no attribute 'search'`. ChromaDB is now a real backend
  (`ragsearch.vector_db.ChromaVectorDB`) behind the same protocol as FAISS: `setup()` indexes the
  file into the named collection with the configured embedding provider (no ChromaDB embedding
  function, so no model download), and `search()`, `answer()`, keyword and hybrid modes and
  `engine.as_tools()` work as they do with FAISS, with `similarity` meaning cosine similarity in
  both backends. The named collection is replaced with a fresh index of `data_path` on every
  `setup()` call, mirroring the in-memory FAISS backend; do not point ragsearch at a collection
  whose contents you want to keep. `engine.chromadb_search()` now embeds the query with the
  engine's configured model and returns ChromaDB's raw result dict for collections indexed by
  ragsearch. The obsolete pre-built-collection integration test was removed; the #76 reproduction
  tests now pass as regular tests. This reverses the ChromaDB deprecation that was added on `develop` after 0.3.0 and never released: the `DeprecationWarning` is removed, ADR-0015 is marked superseded by this fix, and the mode is not removed in 0.4.0. The `chromadb` extra stays optional because of the upstream advisories named in ADR-0015.

## [0.3.0] - 2026-12-07

"Agent tools": an LLM agent can use a ragsearch index as tools. Highlights: `engine.as_tools()` gives
`search`, `get_record`, `describe_index` and `grep` in Anthropic and OpenAI formats, with result caps,
session budgets and usage tracking; search is semantic, keyword (BM25) or hybrid, and flags weak
results; an opt-in read-only SQL tool filters and aggregates tables; `ragsearch-mcp` serves the same
tools to MCP clients; `setup(..., llm_provider=None)` builds a search-only engine with no LLM key;
retrieval can be evaluated without LLM calls and agents can be evaluated against a real or scripted
model; numeric table columns are indexed; documents are indexed by their text only.

### Added

- **Hybrid and keyword search.** `search(query, top_k, mode=...)` accepts `"semantic"` (the default,
  unchanged), `"keyword"` (BM25 over the indexed text, no embedding request) and `"hybrid"`
  (reciprocal rank fusion, k=60, of both rankings). Exact identifiers and names such as `CLM-1003`
  are now found. `setup(..., search_mode=...)` sets the engine's default, which `answer()` also
  uses. Keyword and hybrid results carry `matched_by` and `keyword_score` / `fusion_score`;
  `similarity` remains the cosine similarity. The keyword index (`ragsearch.lexical.BM25Index`) is
  pure Python, built in memory at `setup()`, and adds no dependency. The agent toolkit's `search`
  tool gains a `mode` argument and defaults to hybrid (`as_tools(search_mode=...)`), reports
  `matched_by` per hit, and flags results that look weak (`weak_results`, `weak_reason` and a hint)
  without an LLM call; `weak_similarity_threshold` and `weak_similarity_spread` tune or disable the
  rule. `run_retrieval_eval(..., mode=...)` and the evaluation CLI's `--mode` compare modes on the
  same cases, and `ragsearch-mcp --search-mode` sets the served tool's default. See
  `docs/agent-tools.md` and ADR-0013.
  ([#150](https://github.com/mrutunjay-kinagi/ragsearch/issues/150))
  English function words in a query (`the`, `in`, `of`, ...) are not used as keywords, so a question
  unrelated to the data is not treated as a keyword match; `BM25Index(stopwords=...)` changes the list.

- **Agent evaluation harness.** `ragsearch.agent_eval.run_agent_eval(target, tasks, model, ...)` runs
  each task through a model in a tool loop over the agent toolkit and reports the task success
  rate, mean turns and tool calls, tool error rate, tokens as reported by the provider, and an
  estimated cost from prices you pass per million tokens. A task is a `question` with any of
  `expected_text`, `expected_record_ids`, `expected_tools`, `forbidden_tools` and `max_tool_calls`.
  `AnthropicMessagesModel` and `OpenAIChatCompletionsModel` run a real model (the SDK is imported
  only when used, the key comes from an environment variable, and you name the model);
  `ScriptedModel` replays fixed tool calls offline. A provider run does not start without
  `max_cost_usd` or `max_total_tokens` (or `allow_unguarded=True`); the limit is checked before
  every model request and a stopped run is reported as stopped. CLI:
  `python -m ragsearch.agent_eval` (also `python -m ragsearch.evaluation agent`), with thresholds
  and exit codes for CI. No new dependencies, no shipped model ids or prices. The provider adapters
  are tested against stand-in clients only. See
  [Evaluating an agent that uses ragsearch](./docs/agent-evaluation.md) and ADR-0014.
  ([#151](https://github.com/mrutunjay-kinagi/ragsearch/issues/151))

- **Synthetic evaluation cases.** `ragsearch.eval_generation.generate_eval_cases(engine,
  llm_client=None, n=20, seed=0)` samples records across the index, asks an LLM for a question and
  a short answer for each, and returns cases that `run_retrieval_eval` and `run_agent_eval` read.
  LLM requests are capped and counted; unusable replies are skipped and counted by reason. CLI:
  `python -m ragsearch.eval_generation --output cases.json` (also
  `python -m ragsearch.evaluation generate`). Synthetic questions are easier than real ones and
  need review by a person.
  ([#151](https://github.com/mrutunjay-kinagi/ragsearch/issues/151))

- **Agent toolkit: a `grep` tool for exact-match lookups.** `engine.as_tools()` now also offers
  `grep(pattern, field, ignore_case, regex, max_matches)`, which finds the records containing an
  exact string (an identifier, a code, a name, a phrase) that semantic search ranks poorly. It
  scans the indexed records, makes no embedding or LLM request, and returns matches in record
  order with `record_id`, the field and a short snippet, plus `total_matches` and `omitted`. It
  obeys the per-call token cap and the session budgets. Matching is literal by default; regex mode
  rejects patterns that can backtrack catastrophically and stops after 2 seconds. It is on by
  default and served by `ragsearch-mcp`; turn it off with `as_tools(include_grep=False)` or
  `ragsearch-mcp --no-grep`. Code that asserts the exact tool list now sees four tools. See
  [Exact-match lookups with grep](./docs/agent-tools.md#exact-match-lookups-with-grep).
  ([#152](https://github.com/mrutunjay-kinagi/ragsearch/issues/152))

- **`llms.txt`: a documentation index for coding agents.** The repository root now has an
  `llms.txt` in the [llmstxt.org](https://llmstxt.org) format: a summary of the library, then
  links to the Markdown source of each guide, example and ADR with a one-line description. The
  Sphinx build copies it to the root of the documentation site (`html_extra_path`). A test checks
  that every link into the repository points to a file that exists and that every guide is listed.
  ([#153](https://github.com/mrutunjay-kinagi/ragsearch/issues/153))

- **Read-only SQL tool for agents: filter, count and aggregate over a table.**
  `pip install 'ragsearch[sql]'` (DuckDB) and `engine.as_tools(include_sql=True)` add a
  `query_table(sql)` tool for CSV, JSON and Parquet engines; `ragsearch-mcp --sql` serves it over
  MCP. The table is named `data`, and the tool description gives the model its columns and types.
  Only one `SELECT` over that table is accepted. Each query runs in its own in-memory DuckDB
  database with external access and the local file system disabled, no extension loading, a locked
  configuration, a row limit (`sql_max_rows`, 1000), a timeout (`sql_timeout_seconds`, 10) and a
  memory limit; the DataFrame is never modified. Results are JSON rows that fit
  `max_result_tokens`, with `rows_returned`, `rows_total` and `truncated`; SQL errors come back as
  `invalid_arguments` with DuckDB's message. `ragsearch.sql.run_readonly_query(data, sql)` runs a
  query from Python with the same protections. The base install is unchanged. See
  `docs/agent-tools.md` and ADR-0009.
  ([#148](https://github.com/mrutunjay-kinagi/ragsearch/issues/148))

- **MCP server.** `pip install 'ragsearch[mcp]'` adds the `ragsearch-mcp` command, which indexes a
  file and serves the agent toolkit's tools (`search`, `get_record`, `describe_index`, and `answer`
  with `--llm-provider`) to Model Context Protocol clients over stdio. It is retrieval-only by
  default and reads API keys from environment variables only. `--engine-factory module.function`
  serves an engine built in Python; `ragsearch.mcp_server.build_server(toolkit)` embeds the server
  in another program. The base install is unchanged. See `docs/mcp-server.md` and ADR-0012.
  ([#145](https://github.com/mrutunjay-kinagi/ragsearch/issues/145))

- **Retrieval evaluation: hit rate, MRR and result tokens, with no LLM calls.**
  `ragsearch.evaluation.run_retrieval_eval(engine, cases, thresholds, k_values)` checks whether
  `search()` returns the right records. A case states what a correct result contains
  (`expected_text`) or which record it is (`expected_record_ids`). The summary reports the hit rate
  at each k, MRR, the mean estimated tokens of the results, latency, the queries that missed, and
  pass/fail against `RetrievalThresholds(min_hit_rate, min_mrr)`. The CLI gains `--retrieval`,
  `--k`, `--min-hit-rate` and `--min-mrr`. The existing `run_regression_gates()` is unchanged; it
  only checks that some results and citations came back, and calls the LLM once per case. The
  quickstart's `eval_cases.json` now carries expectations.
  ([#142](https://github.com/mrutunjay-kinagi/ragsearch/issues/142))

- **Agent toolkit: use an engine as tools for an LLM agent.** `engine.as_tools()` returns a
  `ragsearch.tools.RagSearchToolkit` with `search`, `get_record` and `describe_index` tools (and an
  opt-in `answer`), their definitions in Anthropic and OpenAI formats, and helpers that run a
  model's tool calls and build the reply messages. Results are plain JSON and capped at
  `max_result_tokens` per call, with paging for long values; `max_calls` and
  `max_total_result_tokens` cap a session. Failures the model can act on are returned as
  `{"error": {"type", "message", "hint"}}`. `usage`, `call_log` and `estimated_cost()` report what
  the calls consumed, and each call emits a `tool_call_completed` observability event. No new
  dependencies. See [Using ragsearch as an agent tool](./docs/agent-tools.md) and ADR-0011.
  ([#139](https://github.com/mrutunjay-kinagi/ragsearch/issues/139))

- **Retrieval-only engines, and no placeholder key for local providers.** `setup(...,
  llm_provider=None)` builds an engine with no LLM client: `search()` works, no LLM key is needed,
  and `answer()` raises the new `LLMNotConfiguredError` (the HTTP `/answer` route returns 501). With
  a local embedding model it needs no key at all:
  `setup(path, llm_provider=None, embedding_provider="sentence_transformers")`. `llm_api_key` is now
  optional, so `setup(path, llm_provider="ollama", embedding_provider="ollama")` works without a
  dummy string. Existing calls that pass the key, positionally or by name, are unchanged.
  For `cohere` and `openai`, a missing key now raises a `ValueError` naming the fix before any
  provider is contacted. ([#79](https://github.com/mrutunjay-kinagi/ragsearch/issues/79))

### Fixed

- **DOCX tables are indexed.** The built-in DOCX parser read paragraphs only, so a document that keeps its
  content in tables (forms, intake sheets) was indexed almost empty, without a warning. Tables are now read
  in document order with the paragraphs: one line per row, cells joined by ` | `, merged cells once, nested
  tables included. Text boxes, headers and footers are still not read; scanned PDFs still need OCR (#83).

- **`setup()` accepts the data path as text.** `setup("claims.csv")` raised `TypeError: data_path must be
  Path object, got str`; a `str` or any `os.PathLike` now works as well as a `pathlib.Path`.

- **Numeric columns are included in structured `combined_text`.** `utils.extract_textual_columns` only
  extracted `object` dtype columns, omitting numeric fields (counts, ages, amounts, ratings) from
  indexing and embeddings. Numeric columns are now extracted via `extract_numeric_columns` and
  formatted as `col: value` pairs in `combined_text` for CSV, JSON, and Parquet files. Because
  `combined_text` is included in the content hash, records with numeric fields are automatically
  re-indexed on upgrade. ([#78](https://github.com/mrutunjay-kinagi/ragsearch/issues/78))
- **Test suite subprocess compatibility on Windows.** Subprocess tests now preserve `SYSTEMROOT`
  and set `OPENBLAS_NUM_THREADS="1"` so Winsock DLLs and OpenBLAS initialize properly under clean
  subprocess environments on Windows.
- **Document text no longer ends with the file path and parser name.** For PDF, DOCX, HTML, Markdown
  and text files, the indexed text was the document's text followed by its metadata, source path and
  parser name, e.g. `... | {} | docs/report.pdf | fallback/pypdf`. That tail landed in the last chunk
  of every document, in its embedding and in the context sent to the LLM. Documents are now indexed
  by their text only; the path and parser are still in each citation. Control characters that
  parsers leave in extracted text (pypdf emits NULs for some PDFs) are removed; form feeds and
  vertical tabs become newlines. **On upgrade, the last chunk of each document, and any chunk that
  held control characters, is re-embedded once.** `RagSearchEngine` gains `text_columns` to choose
  which columns are indexed when you build an engine yourself.
  ([#119](https://github.com/mrutunjay-kinagi/ragsearch/issues/119))
- **Pull requests can add CHANGELOG entries again.** A packaging test written for the 0.2.0 release
  required the `Unreleased` section to be empty, so after the release every pull request that added
  an entry there (as this file asks) failed CI. That rule now runs only when a release is published
  (`check_release.py --changelog`, called by the publish workflow), where it also checks that the
  version being released has its own section.

## [0.2.0] - 2026-09-30

"It works": `pip install ragsearch` in a fresh environment and the README examples run, including on
multi-page PDFs. Highlights: working default Cohere models; `from ragsearch import setup` returns
the function; PDF, DOCX and HTML parsing out of the box; unstructured files chunked by default with
a context budget in `answer()`; API keys kept per provider; the web server bound to localhost;
Python 3.10–3.14; chromadb optional; CI on every pull request.

### Fixed

- **Ollama embeddings work with the current `ollama` client.** `ollama.Client.embed()` returns a
  typed `EmbedResponse` object rather than a dict, and the adapter only read dicts, so every
  `embedding_provider="ollama"` setup failed with `EmbeddingProbeError`. The adapter now reads both
  forms. Tests run the real `ollama` client and response types against a local stub server. ([#131](https://github.com/mrutunjay-kinagi/ragsearch/pull/131), [#129](https://github.com/mrutunjay-kinagi/ragsearch/issues/129))

- **PDF, DOCX and HTML files work after a plain `pip install ragsearch`.** The parsers
  `pypdf` (>= 6.16.2), `python-docx` (>= 0.8.11) and `beautifulsoup4` (>= 4.9.0) are now regular
  dependencies. They used to be optional, and without them every PDF and DOCX failed. If one is
  missing at runtime anyway, the error names the `pip install` command. ([#103](https://github.com/mrutunjay-kinagi/ragsearch/pull/103), [#100](https://github.com/mrutunjay-kinagi/ragsearch/issues/100))
- **No more failed LiteParse call before every document.** ragsearch invoked
  `npx --no-install @run-llama/liteparse`, a package that does not exist on npm, whenever
  Node.js was installed. That cost about 1.4 s per file before falling back, and broke `.doc` and
  image files with an npm 404. ([#103](https://github.com/mrutunjay-kinagi/ragsearch/pull/103), [#100](https://github.com/mrutunjay-kinagi/ragsearch/issues/100))

- **API keys are no longer sent to the wrong provider.** `embedding_api_key` defaulted to
  `llm_api_key` even when the two providers differed, so, for example, an OpenAI key was sent to
  Cohere. Separately, Cohere embeddings always used `llm_api_key` and ignored `embedding_api_key`, so
  an OpenAI LLM with Cohere embeddings could not work. Each provider now gets its own key, and
  mixed providers work. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))
- **Importing ragsearch no longer configures the root logger.** `ragsearch.vector_db` called
  `logging.basicConfig(level=INFO)` at import time, overriding the host application's logging
  setup. It now logs through a module-level logger. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))

- **Default Cohere setup works again.** The Cohere adapters now send an explicit model:
  `embed-v4.0` for embeddings and `command-a-03-2025` for chat. Before, Cohere fell back to its
  retired `large` embedding model and every default `setup()` failed. `embedding_model_name` and
  `llm_model_name` are now passed through to Cohere instead of being ignored. Embed requests send
  `input_type="search_document"`, which Cohere's v3+ embedding models require.
  ([#82](https://github.com/mrutunjay-kinagi/ragsearch/issues/82),
  [#90](https://github.com/mrutunjay-kinagi/ragsearch/pull/90))
- **`from ragsearch import setup` returns the `setup()` function.** It returned the
  `ragsearch.setup` module, so every README example failed with
  `TypeError: 'module' object is not callable`. `from ragsearch import RagSearchEngine` is also
  reliable regardless of import order.
  ([#91](https://github.com/mrutunjay-kinagi/ragsearch/issues/91),
  [#93](https://github.com/mrutunjay-kinagi/ragsearch/pull/93))
- **Embedding cache no longer reuses vectors from a different model.** The cache manifest (now
  schema version 2) records the embedding model and vector dimension. When either changes, or the
  cache predates this release, `setup()` logs a warning and re-embeds every record. Before, it
  failed with an empty `Embedding indexing failed` error, or with a same-dimension model it
  silently mixed vectors from two models. The reason is reported in
  `ingestion_diagnostics["indexing"]["cache_invalidated_reason"]`.
  ([#95](https://github.com/mrutunjay-kinagi/ragsearch/pull/95))

### Added

- **Continuous integration on pull requests** (`.github/workflows/ci.yml`): the test suite on Python
  3.10–3.14, once more with the chromadb extra, the docs build, and a clean install of the built
  wheel that checks chromadb is not installed and runs the quickstart offline on a CSV, a PDF and a
  DOCX. CI never calls real provider APIs. ([#127](https://github.com/mrutunjay-kinagi/ragsearch/pull/127), [#106](https://github.com/mrutunjay-kinagi/ragsearch/issues/106))

- `MissingOptionalDependencyError` (a `RagSearchError` and `ImportError`), raised when a feature
  needs an optional extra that is not installed. ([#126](https://github.com/mrutunjay-kinagi/ragsearch/pull/126), [#125](https://github.com/mrutunjay-kinagi/ragsearch/issues/125))

- `run(host="127.0.0.1", port=8080)`: the web server's host and port are now parameters; an
  invalid port raises `ValueError`. ([#122](https://github.com/mrutunjay-kinagi/ragsearch/pull/122), [#104](https://github.com/mrutunjay-kinagi/ragsearch/issues/104))

- **Answer context budget.** `answer()` adds retrieved sources in score order up to
  `max_context_tokens` estimated tokens (default 3000; set it on `setup()` or per `answer()` call,
  `None` disables it). The response gains `context_sources`, `context_truncated` and
  `context_tokens_estimate`. `FixedWordChunkingStrategy` gains `overlap_words`. ([#118](https://github.com/mrutunjay-kinagi/ragsearch/pull/118), [#77](https://github.com/mrutunjay-kinagi/ragsearch/issues/77), [#88](https://github.com/mrutunjay-kinagi/ragsearch/issues/88))

- `EmbeddingProbeError` (a `RagSearchError` and `RuntimeError`), raised when `setup()` cannot
  determine the embedding dimension. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))

- **A quickstart that uses the real API.** `docs/quickstart.md` now runs the real
  `setup()` / `answer()` path on a small insurance-claims sample. It needs only
  `pip install ragsearch` and a Cohere key, and no longer depends on demo embedding and LLM
  stand-ins or a repository checkout. The samples ship in `samples/quickstart/` (claims CSV, a
  claim letter, evaluation cases and an engine factory for the evaluation CLI). The demo
  stand-ins moved to test fixtures, and a test runs the quickstart script offline.
  ([#99](https://github.com/mrutunjay-kinagi/ragsearch/pull/99))
- README section on **OpenAI-compatible endpoints** (LM Studio, vLLM, gateways) via
  `llm_provider="openai"` + `llm_base_url` and `embedding_provider="openai"` +
  `embedding_base_url`. ([#99](https://github.com/mrutunjay-kinagi/ragsearch/pull/99))

- `ModelNotFoundError` (a `RagSearchError`), raised when a provider reports an unknown or retired
  model. The message names the parameter to change (`embedding_model_name` or `llm_model_name`).
  ([#90](https://github.com/mrutunjay-kinagi/ragsearch/pull/90))

### Changed

- **Package metadata and docs describe what 0.2.0 does.** New one-line PyPI description; the author
  email is fixed; project URLs (documentation, changelog, issues), keywords and classifiers (Alpha,
  Python 3.10–3.14) are added. The README gains notes on whole-document questions (raise `top_k`),
  on a fully local Ollama setup (a placeholder `llm_api_key` is still required, #79), and on Python
  support for the chromadb extra. ADR-0009 is accepted. The cookbook and notebook carry a note that
  they predate 0.2.0 and are being rewritten (#112). ([#130](https://github.com/mrutunjay-kinagi/ragsearch/pull/130), [#108](https://github.com/mrutunjay-kinagi/ragsearch/issues/108))

- **Release workflow hardened (maintainers).** Publishing runs only from a GitHub Release (the
  manual trigger is removed). The release tag must equal `v` + the `pyproject.toml` version, and the
  tagged commit must be on `master`, or on `develop`/`master` for candidates. Pre-releases with
  candidate versions (`X.Y.Z{a,b,rc}N`) publish to TestPyPI; final versions publish to PyPI.
  Poetry is pinned to 1.8.3, and `pypa/gh-action-pypi-publish` moves from v1.4.2 to v1.14.2
  (pinned by commit `dc37677`; 0.2.0rc1 was pinned to the annotated tag object instead and failed to
  upload, so CI now checks that every SHA-pinned action is a commit, [#133](https://github.com/mrutunjay-kinagi/ragsearch/pull/133)). ([#128](https://github.com/mrutunjay-kinagi/ragsearch/pull/128), [#107](https://github.com/mrutunjay-kinagi/ragsearch/issues/107))

- **`numpy` is now a declared dependency** (ragsearch already imported it): `>=2.2.6,<2.3` on
  Python 3.10 and `>=2.3.3` on Python 3.11+, so every supported Python, including 3.14, gets a numpy
  release with prebuilt wheels. ([#127](https://github.com/mrutunjay-kinagi/ragsearch/pull/127), [#106](https://github.com/mrutunjay-kinagi/ragsearch/issues/106))

- **chromadb is now an optional extra: `pip install 'ragsearch[chromadb]'`.** The base install no
  longer includes it (47 instead of 101 packages, about 248 MB instead of 556 MB of site-packages),
  and `from ragsearch import setup` is faster (about 420 ms instead of 660 ms). chromadb releases up to
  1.5.9 carry unpatched upstream advisories (GHSA-f4j7-r4q5-qw2c / CVE-2026-45829,
  GHSA-36p7-vc44-83pf, GHSA-2wm9-hf6c-p5cr). They affect Chroma's server, not the embedded client
  ragsearch uses, but security scanners flag every environment that installs it. If you use
  `use_chromadb=True`, install the extra; without it, `setup()` raises
  `MissingOptionalDependencyError` with the install command. ([#126](https://github.com/mrutunjay-kinagi/ragsearch/pull/126), [#125](https://github.com/mrutunjay-kinagi/ragsearch/issues/125))

- **Development dependencies refreshed** after dropping Python 3.9: the lock file was regenerated
  (for example numpy 2.2, faiss-cpu 1.15, click 8.5, soupsieve 2.10), and pytest moves to 9.x.
  Packages with known OSV advisories in the lock went from 11 to 1 (chromadb, which has no fixed
  release yet). These are the tested versions; your own `pip install` resolves its own. ([#124](https://github.com/mrutunjay-kinagi/ragsearch/pull/124), [#105](https://github.com/mrutunjay-kinagi/ragsearch/issues/105))

- **The web server listens on `127.0.0.1` by default.** `run()` used to bind `0.0.0.0` (every
  network interface) with no authentication, so anyone who could reach port 8080 could spend your
  API credits through `/answer` and read the indexed data. To serve other machines deliberately, call
  `run(host="0.0.0.0")` (ideally behind an authenticating reverse proxy); `run()` then logs a
  warning. ([#122](https://github.com/mrutunjay-kinagi/ragsearch/pull/122), [#104](https://github.com/mrutunjay-kinagi/ragsearch/issues/104))

- **Unstructured files are chunked by default.** PDF, DOCX, HTML, Markdown and text files are
  split into 150-word windows with 30 words of overlap, instead of one chunk per file. That used to
  send whole documents to the LLM: about 57,700 estimated tokens per question for an 80-page PDF.
  Structured files keep one chunk per row. The chunking settings are part of the embedding-cache
  identity (manifest schema v3), so the first `setup()` after upgrading re-embeds cached
  unstructured files once, with a warning. Pass `chunking_strategy=RowChunkingStrategy()` to keep
  the old behaviour. ([#118](https://github.com/mrutunjay-kinagi/ragsearch/pull/118), [#77](https://github.com/mrutunjay-kinagi/ragsearch/issues/77), [#88](https://github.com/mrutunjay-kinagi/ragsearch/issues/88))
- **`answer()["citations"]` lists only the sources sent to the LLM.** When the context budget
  leaves sources out, they stay in `results` but not in `citations`, so citation numbers always
  match the `[n]` markers in the answer. ([#118](https://github.com/mrutunjay-kinagi/ragsearch/pull/118), [#77](https://github.com/mrutunjay-kinagi/ragsearch/issues/77), [#88](https://github.com/mrutunjay-kinagi/ragsearch/issues/88))

- **LiteParse is no longer used automatically.** The official LiteParse CLI
  (`@llamaindex/liteparse`) has a different interface from the one ragsearch expects, so support is
  deferred to [#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102). ragsearch uses a
  LiteParse-compatible CLI only when `RAGSEARCH_LITEPARSE_CLI` is set. `.doc`, `.png` and `.jpg`
  files are therefore unsupported by default. The README no longer tells users to run
  `npx --yes @run-llama/liteparse`, which would have downloaded and executed whatever gets
  published under that unclaimed name. ([#103](https://github.com/mrutunjay-kinagi/ragsearch/pull/103), [#100](https://github.com/mrutunjay-kinagi/ragsearch/issues/100))

- **`setup()` fails fast when the embedding-dimension probe fails.** It used to log a warning
  and fall back to dimension 4096, which only suited Cohere's retired `large` model and otherwise
  failed later with `AssertionError: d == self.d`. It now raises `EmbeddingProbeError` naming the
  provider and the cause. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))
- **`embedding_api_key` is required when the embedding and LLM providers differ** (except for the
  keyless `ollama` and `sentence_transformers` embedding providers). `setup()` raises a
  `ValueError` instead of sending `llm_api_key` to a different provider. Same-provider setups
  (such as the Cohere default) keep defaulting to `llm_api_key`. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))
- **ragsearch no longer prints INFO logs by default.** Applications that want them should
  configure logging themselves, for example `logging.basicConfig(level=logging.INFO)`. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))

- **README rewritten so every example runs as written** (given a key). It adds a "what makes
  ragsearch different" summary, a known-issues link, a short sample-data excerpt instead of the raw
  recipe CSV, a clear "currently broken" label on the ChromaDB example (#76), and no internal
  jargon. `README.rst` is removed; `README.md` is the only README and the package long
  description. The Sphinx landing page no longer embeds the README.
  ([#99](https://github.com/mrutunjay-kinagi/ragsearch/pull/99))

- **Upgrading re-embeds existing caches once.** Caches written by 0.1.5 or earlier carry no model
  metadata, so the first `setup()` after upgrading re-embeds them (one embedding API pass per
  data file). ([#95](https://github.com/mrutunjay-kinagi/ragsearch/pull/95))
- **`ragsearch.setup` as an attribute is now the `setup()` function, not the module.** As a
  result, `import ragsearch.setup as m` binds the function, and pytest's string-form
  `monkeypatch.setattr("ragsearch.setup.X", ...)` fails with `AttributeError`. To reach the
  module, use `unittest.mock.patch("ragsearch.setup.X")` or
  `importlib.import_module("ragsearch.setup")`. `from ragsearch.setup import setup` is unchanged.
  ([#93](https://github.com/mrutunjay-kinagi/ragsearch/pull/93))
- A wrong embedding model name is no longer masked by `setup()`'s fallback to a 4096-dimension
  index. It raises `ModelNotFoundError` instead.
  ([#90](https://github.com/mrutunjay-kinagi/ragsearch/pull/90))

### Removed

- **Python 3.9 support.** ragsearch now requires Python 3.10 or newer (`Requires-Python: >=3.10,<4.0`);
  Python 3.9 reached end of life in October 2025. On Python 3.9, pip refuses to install this release
  and keeps 0.1.x. ([#124](https://github.com/mrutunjay-kinagi/ragsearch/pull/124), [#105](https://github.com/mrutunjay-kinagi/ragsearch/issues/105))

### Deprecated

- Reusing `llm_api_key` for the embedding provider when `llm_provider` needs no key (`ollama`)
  and `embedding_api_key` is not given. It still works, but emits a `DeprecationWarning`. Pass
  `embedding_api_key` instead; the fallback will be removed in a future release. ([#101](https://github.com/mrutunjay-kinagi/ragsearch/pull/101))
