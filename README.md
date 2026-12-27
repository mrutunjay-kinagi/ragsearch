# ragsearch

<!-- mcp-name: io.github.mrutunjay-kinagi/ragsearch -->

[![CI](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ragsearch)](https://pypi.org/project/ragsearch/)
[![Python](https://img.shields.io/pypi/pyversions/ragsearch)](https://pypi.org/project/ragsearch/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Search tools for LLM agents over your own CSVs and documents: agent toolkit,
MCP server, cited RAG answers, built-in evaluation.

Point ragsearch at one file, a table (CSV, JSON, Parquet) or a document (PDF,
DOCX, HTML, Markdown, text), at a whole folder of documents, or at a list
mixing documents, a folder and several tables. It indexes
the content, and an agent can then search it with hybrid search (semantic
plus BM25 keyword) when embeddings are configured, or with keyword and grep
and no API key at all when they are not, read records in full and cite what
it found. It also works
as a classic Retrieval-Augmented Generation (RAG) library: `answer()`
retrieves the relevant sources and has an LLM write a grounded, cited answer.

ragsearch is alpha software. The API works and is tested, but it is not frozen
yet; see [known limitations](./docs/troubleshooting.md#known-limitations) and
the [roadmap](./ROADMAP.md) before you build on it.

## Installation

Requires Python 3.10 or newer.

```bash
pip install ragsearch
```

That installs the core library: FAISS, pandas and the document parsers for
PDF (pypdf), DOCX (python-docx) and HTML (beautifulsoup4). It does not install
any provider SDK or the web server, so it stays as small as the core allows.
Node.js is not needed. The default embedding and LLM provider is Cohere, whose
SDK is an extra (first row below); the no-API-key path further down needs no
extra at all. Optional extras:

| Extra | Install | Adds |
|---|---|---|
| Cohere provider | `pip install 'ragsearch[cohere]'` | The Cohere SDK. Needed for the default providers: a plain `setup(path, key)` call uses Cohere for embeddings and chat, and without this extra it raises an error naming this command |
| Web interface | `pip install 'ragsearch[web]'` | Flask, for `engine.serve()` (scripts), `engine.run()` (notebooks) and `engine.create_app()` (WSGI servers): the browser search interface and HTTP API |
| MCP server | `pip install 'ragsearch[mcp]'` | The `ragsearch-mcp` command. With the default Cohere embeddings, install `pip install 'ragsearch[mcp,cohere]'` |
| SQL tool | `pip install 'ragsearch[sql]'` | Read-only SQL over tables (DuckDB) |
| ChromaDB | `pip install 'ragsearch[chromadb]'` | Persistent on-disk index instead of in-memory FAISS. `setup()` replaces the named collection with a fresh index of your file on every call. Kept out of the base install partly because current chromadb releases carry unpatched upstream server advisories; ragsearch uses only the embedded client. |

Scanned PDFs and images need OCR, which the built-in parser does not do.
Install [LiteParse](https://developers.llamaindex.ai/liteparse/) yourself
(`npm i -g @llamaindex/liteparse@2.15.0`, so `lit` is on your `PATH`) and
ragsearch uses it automatically for PDF, Word and image files, with
page-level citations; without it, nothing changes and ragsearch never
downloads it for you. See the
[parser guide](./docs/advanced-usage.md#unstructured-files-pdfdocxhtmlmarkdowntext)
([#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102)).

## Three ways to use it

| You have | Use | Where |
|---|---|---|
| An agent you write yourself (Anthropic, OpenAI or a local model) | `engine.as_tools()`: tool definitions, a dispatcher, token budgets and usage tracking | [Agent tools guide](./docs/agent-tools.md) |
| An agent you do not write (Claude Code, Claude Desktop, other MCP clients) | `ragsearch-mcp ./file.csv`: the same tools over the Model Context Protocol | [MCP server guide](./docs/mcp-server.md) |
| An application that needs answers, not tools | `engine.search()` and `engine.answer()` | [Quickstart](./docs/quickstart.md), [advanced usage](./docs/advanced-usage.md#basic-usage) |

## No API key first run

You can try ragsearch with no account, no key and no model download. An
embedding-free engine indexes the file for keyword (BM25) search and grep
only: nothing is embedded, nothing leaves your machine, and no cache
directory is created.

```bash
pip install ragsearch
```

Save this as `no_key.py` and run `python no_key.py`:

```python
from pathlib import Path

from ragsearch import setup

Path("claims.csv").write_text(
    "claim_id,policy_type,status,description\n"
    'CLM-1001,auto,approved,"Rear-end collision; bumper and trunk damage."\n'
    'CLM-1002,home,under review,"Burst pipe flooded the kitchen ceiling."\n'
    'CLM-1003,auto,denied,"Windshield cracked by road debris; no glass coverage."\n',
    encoding="utf-8",
)

# No API key, no embedding model, no LLM: keyword and grep search only.
engine = setup(Path("claims.csv"), llm_provider=None, embedding_provider=None)

for result in engine.search("burst pipe kitchen", top_k=2):
    print(result["metadata"]["claim_id"], round(result["keyword_score"], 3), result["citation"]["excerpt"][:60])

toolkit = engine.as_tools()
print(toolkit.call("grep", {"pattern": "CLM-1003"})["matches"][0]["snippet"])
print(engine.search("CLM-1003", top_k=1, mode="keyword")[0]["metadata"]["claim_id"])
```

Output:

```text
CLM-1002 3.014 CLM-1002 | home | under review | Burst pipe flooded the kitc
CLM-1003
CLM-1003
```

Keyword search matches whole words, so write queries with the words, names or
identifiers in the data. `search()` defaults to keyword mode on this engine,
and the agent tools (`search`, `get_record`, `describe_index`, `grep`) work
as usual. What it cannot do is search by meaning: `mode="semantic"` and
`mode="hybrid"` raise `EmbeddingsNotConfiguredError`, which explains how to
enable embeddings, instead of silently falling back to keyword results. With
an LLM provider configured, `answer()` still works and answers from the
keyword results.

To add embeddings later, call `setup()` again on the same file with an
embedding provider. Nothing was cached, so there is no stale index to clear,
and record ids are unchanged while the file and chunking are. For local
embeddings with no key, `pip install sentence-transformers` (it pulls in
PyTorch, so it is a large download) and pass
`embedding_provider="sentence_transformers"`; the first run downloads the
default model (`all-MiniLM-L6-v2`, about 90 MB) from Hugging Face, and after
that it runs fully offline. With a running [Ollama](https://ollama.com)
server you can skip the PyTorch download instead: `pip install ragsearch
ollama`, pull an embedding model (`ollama pull nomic-embed-text`), and pass
`embedding_provider="ollama", embedding_model_name="nomic-embed-text"`.

## With a provider key

The default providers are Cohere for embeddings and chat, and the Cohere SDK
is an extra: `pip install 'ragsearch[cohere]'`. With a
[Cohere API key](https://dashboard.cohere.com/api-keys) in `COHERE_API_KEY`,
the [quickstart](./docs/quickstart.md) builds an engine over a small
insurance-claims file and gets a cited answer in a few minutes:

```python
import os
from pathlib import Path

from ragsearch import setup

engine = setup(Path("claims.csv"), os.environ["COHERE_API_KEY"])
print(engine.answer("Why was the windshield claim denied?", top_k=3)["answer"])
```

OpenAI, OpenAI-compatible servers (LM Studio, vLLM, gateways) and Ollama are
also supported, and embedding and LLM providers can be mixed; ragsearch
refuses to send one provider's key to another. See
[providers and backends](./docs/advanced-usage.md#providers-backends-and-retrieval-only-engines).

For MCP clients, the same tools are one command. With no API key in the
environment it serves keyword and grep search only, so the first session
needs no account or key:

```bash
pip install 'ragsearch[mcp]'
ragsearch-mcp /data/claims.csv
# or, with uv and no install step:
uvx --from 'ragsearch[mcp]' ragsearch /data/claims.csv
```

That uvx form is also how the [official MCP Registry
listing](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch)
(`io.github.mrutunjay-kinagi/ragsearch`, 0.4.0) launches the server, pinned
to the listed version.

With a Cohere key, install the Cohere extra as well and set the key; the
server then searches by meaning with Cohere embeddings:

```bash
pip install 'ragsearch[mcp,cohere]'
COHERE_API_KEY=your-key ragsearch-mcp /data/claims.csv
```

## A folder of documents, or documents and tables together

`setup()` also takes a folder, or a list of paths, and builds one engine
over all of them. The list can mix documents, a folder and tables:

```python
engine = setup(Path("contracts/"), os.environ["COHERE_API_KEY"])
# or: engine = setup([Path("a.pdf"), Path("b.docx")], os.environ["COHERE_API_KEY"])
# or: engine = setup(["contracts/", "claims.csv", "regions.csv"], os.environ["COHERE_API_KEY"])

for result in engine.search("termination clause", top_k=3):
    print(result["citation"]["source_path"], result["citation"]["excerpt"][:60])
```

The folder is read recursively (PDF, DOCX, HTML, Markdown and text, plus
images and `.doc` when LiteParse is installed; hidden
files are skipped) and every result names its file by a path relative to the
folder, so two files with the same name in different subfolders stay
distinct. One bad file does not stop the rest: corrupt, empty, scanned,
unsupported and table files are skipped and listed, with the reason, in
`engine.ingestion_diagnostics["files"]`. A table inside the folder joins
the index only when named in the list, as in the third example above; then
every result names its source file, `describe_index` lists every source
with its kind and record count, and `query_table` (with
`as_tools(include_sql=True)` and the `sql` extra) can join the tables by
name: `claims` and `regions`, from their file names, with collisions
numbered in list order. One table beside documents also answers to `data`,
the single-table name; several tables have no `data` alias, because it
would be ambiguous. `include` and `exclude` take glob
patterns (`include=["**/*.pdf"]`), `on_error="raise"` stops at the first bad
file, and `max_embedding_tokens` refuses to index, before any embedding
request, when the estimated tokens to embed exceed a limit you set. Adding a
file to the folder and calling `setup()` again embeds only that file; the
rest come from the embedding cache. To also skip re-parsing unchanged files,
`ragsearch.folder_reindex.reindex_folder()` diffs the folder against a JSON
manifest of file fingerprints (added, changed, removed and renamed files)
and re-parses only what changed, reusing the previous engine's records for
the rest; see [advanced usage](./docs/advanced-usage.md#re-indexing-a-folder-that-changes).

Pass `cache_dir=` to save the whole built index and reload it on the next
`setup()` over unchanged sources, skipping parsing, chunking, tokenizing and
embedding: `setup("./contracts/", cache_dir=".ragsearch-cache", ...)`, or
`ragsearch-mcp ./contracts/ --cache-dir .ragsearch-cache` so a client restart
starts from the saved index. Any source or indexing-configuration change
rebuilds, with the reason in `engine.ingestion_diagnostics["index_cache"]`.
It is opt-in; without it nothing is written beyond the embedding cache an
embedded engine already keeps. Cached embeddings are reused only while the
embedding model's identity is unchanged; a custom model should expose a
`model_name`, or pass `embedding_cache_id=` to name its vector space
explicitly; see [changing the embedding model](./docs/advanced-usage.md#changing-the-embedding-model)
and [ADR-0017](./docs/adr/ADR-0017-persistent-index-cache.md).

The agent tools get the same view: `describe_index` lists the files, and
`search` and `grep` take an optional `source` (a file path or a glob) to
narrow to part of the index. The MCP server takes the same paths:
`ragsearch-mcp ./contracts/ ./claims.csv ./regions.csv` serves the mix and
offers `query_table` automatically when the `sql` extra is installed; a
single path is unchanged, with `--sql` opting in. See
[advanced usage](./docs/advanced-usage.md#a-folder-of-documents),
[ADR-0016](./docs/adr/ADR-0016-document-folders.md) and
[ADR-0019](./docs/adr/ADR-0019-multi-source-index.md).

## A retrieval evaluation report

One command indexes a file or a folder, runs your questions in every search mode the engine has, and writes one HTML page you can open or send to someone. With no key it measures keyword search only:

```bash
python -m ragsearch.evaluation report contracts/ --cases cases.json --embedding-provider none
# keyword: hit_rate@1=... hit_rate@3=... hit_rate@5=... mrr=... missed=... unflagged_misses=...
# report written to ragsearch-eval-report.html
```

The same works on a CSV. With an embedding provider (Cohere by default, so `COHERE_API_KEY` set and the `cohere` extra installed) it measures semantic, keyword and hybrid search side by side. The page shows, per search mode, how often the right record came first and in the top k, the questions that went wrong with what came back instead (on a folder index, the file it came from), and the **unflagged misses**: questions with no right record in the results and no weak-result flag, which is where an agent is wrong without a sign of it.

- It calls `search()` only: no LLM request, and one embedding request per question for semantic and for hybrid mode. Keyword mode, and the whole `--embedding-provider none` run, make no embedding requests.
- The cases are those of `run_retrieval_eval`: a `query` with `expected_text` or `expected_record_ids`. `python -m ragsearch.evaluation generate` can draft them with an LLM.
- Options: `--out`, `--json` (the numbers as JSON), `--modes semantic,hybrid`, `--k 1,3,5`, `--title`, `--embedding-provider` and `--embedding-model`, `--include` and `--exclude` for a folder, `--engine-factory module.function` instead of a file or folder, and `--no-text` to leave the text and source file of the top results out of the page.
- The page is one file with no scripts and no network requests. It contains your questions and, unless you pass `--no-text`, the start of the top result for each, so treat it like the data.
- From Python: `ragsearch.eval_report.write_retrieval_report(engine, cases, "report.html")` returns the numbers as a dict. See [advanced usage](./docs/advanced-usage.md#evaluation).

## What makes ragsearch different

- **Built for agents.** Tool results are plain JSON and capped in size, so one
  call cannot flood the agent's context. Failures come back as error objects
  with a hint, so the agent can recover. Every call is counted: tokens,
  requests and estimated cost.
- **One library for tables and documents.** Structured data and unstructured
  documents sit behind the same `setup()` call and the same tools.
- **Exact-match escape hatches.** Semantic, keyword (BM25) and hybrid search,
  a `grep` tool for identifiers and quoted phrases, and an opt-in read-only
  SQL tool so an agent can filter, count and aggregate a table exactly.
- **Citations everywhere.** Every result and every answer points back to the
  source record, file and parser, so you can check what the model saw.
- **Measurable.** Retrieval can be scored (hit rate, MRR, tokens returned)
  without a single LLM call, agents can be evaluated against a real or
  scripted model with spending guards, and answers can be gated in CI.
- **Small.** No server to run and no framework to adopt: an in-memory FAISS
  index, an embedding cache on disk, and your choice of provider. One engine
  covers one file, a folder of documents, or a list mixing documents and tables.

## Documentation

- [Documentation site](https://mrutunjay-kinagi.github.io/ragsearch/):
  every guide below, with search. The same pages are in
  [`docs/`](./docs/INDEX.md) for browsing on GitHub.
- [MCP Registry listing](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch):
  `io.github.mrutunjay-kinagi/ragsearch`, version 0.4.0, active in the
  official MCP Registry. The listing installs the no-key server with
  `uvx --from 'ragsearch[mcp]==0.4.0' ragsearch <path>`.
- [Quickstart](./docs/quickstart.md): install, index a small claims file, get
  a cited answer. The script is tested as written.
- [Using ragsearch as an agent tool](./docs/agent-tools.md): tool definitions
  for the Anthropic and OpenAI APIs, complete tool loops, budgets, usage
  tracking and errors.
- [Serving an index over MCP](./docs/mcp-server.md): the `ragsearch-mcp`
  command and client configuration.
- [Advanced usage](./docs/advanced-usage.md): basic usage in full,
  diagnostics and incremental indexing, retrieval tuning, evaluation, the web
  interface, provider configuration and the ChromaDB backend.
- [API reference and cheat sheet](./docs/reference-api-cheat-sheet.md): every
  `setup()` parameter and result shape.
- [Evaluating an agent](./docs/agent-evaluation.md) and
  [benchmark interpretation](./docs/benchmark-interpretation.md).
- [Troubleshooting](./docs/troubleshooting.md): empty results, setup and
  parser errors, and known limitations.
- [Examples](./examples/README.md): six runnable, offline, no-key examples
  (folder of documents, agent tools over a CSV, MCP client configuration,
  LangChain and OpenAI Agents SDK wrappers, synthetic finance cookbook),
  and [how ragsearch compares](./docs/comparison.md) with LangChain,
  LlamaIndex and vector databases.
- [Documentation index](./docs/INDEX.md), the
  [finance cookbook](./docs/cookbook-finance.md) (synthetic annual reports
  plus a prices table in one multi-source index) and the
  [dataset analytics cookbook](./docs/cookbook-dataset-analytics.md): one
  table, three kinds of question (by meaning, by exact value, by counting),
  with a weak-result check and a measured comparison of the search modes.
  Runs without an API key; also a Jupyter notebook.
- [CHANGELOG](./CHANGELOG.md) for what changed in each release.

Coding agents: [llms.txt](./llms.txt) is a short index of this documentation
in the [llmstxt.org](https://llmstxt.org) format.

## Development and contributing

```bash
poetry install
poetry run pytest -rsx
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for setup, extras, code style and
pull request expectations, [SECURITY.md](./SECURITY.md) for reporting
vulnerabilities, [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md), and
[ROADMAP.md](./ROADMAP.md) for where the project is going. Contributions are
welcome: open an issue, a feature request, or a pull request against
`develop`.

## License

MIT. See [LICENSE](./LICENSE).
