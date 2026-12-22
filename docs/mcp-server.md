# Serving an index over MCP

`ragsearch-mcp` indexes one file, a folder of documents, or several documents as one index, and serves search tools to any [Model Context Protocol](https://modelcontextprotocol.io) client, such as Claude Code or Claude Desktop. Use it when the agent is a program you do not write yourself. If your own code calls a model API, use the [agent toolkit](./agent-tools.md) directly; the MCP server is a thin layer over it and offers the same tools.

## Install

No API key (keyword and grep search only, nothing downloaded):

```bash
pip install 'ragsearch[mcp]'
ragsearch-mcp /data/claims.csv
```

Or with [uv](https://docs.astral.sh/uv/) and no install step. The command is
`ragsearch`, the package name, which is an alias of `ragsearch-mcp`; MCP
registry clients launch a PyPI package by that name, so this is also the form
the registry listing in `server.json` uses:

```bash
uvx --from 'ragsearch[mcp]' ragsearch /data/claims.csv
```

With a Cohere key (search by meaning, the default embedding provider):

```bash
pip install 'ragsearch[mcp,cohere]'
COHERE_API_KEY=your-key ragsearch-mcp /data/claims.csv
```

The `mcp` extra installs version 2 of the `mcp` package. The `cohere` extra is
there because Cohere is the default embedding provider and its SDK is not part
of the base install, so the no-key install stays slim. If you use another
embedding provider (local sentence-transformers, Ollama or OpenAI),
`pip install 'ragsearch[mcp]'` plus that provider's package is enough. With
`COHERE_API_KEY` set but the Cohere extra missing, startup exits with an error
naming the install command.

## Run

```bash
ragsearch-mcp /data/claims.csv
```

The command indexes the file, then speaks MCP on stdin and stdout until the client disconnects. A folder of documents works the same way, read recursively with every result naming its file relative to the folder, and several document paths can be listed to index them as one:

```bash
COHERE_API_KEY=... ragsearch-mcp /data/contracts/
COHERE_API_KEY=... ragsearch-mcp /data/a.pdf /data/b.docx
```

`--include` and `--exclude` filter a folder by glob (repeatable), and `--max-embedding-tokens` refuses to index, before spending, when the estimated embedding tokens exceed the limit. Tables in a folder are skipped and reported at startup in the engine diagnostics; index a table on its own. A client normally starts it for you (see below). Logs and errors go to stderr.

With no API key in the environment, that first session is embedding-free: keyword and grep search only, with no account, no key and no model download, and a warning on stderr saying so. With `COHERE_API_KEY` set, it uses Cohere embeddings instead, as before. `--embedding-provider` picks a provider explicitly (`none`, `cohere`, `openai`, `ollama` or `sentence_transformers`); an explicit provider without its key is a startup error naming the variable to set.

By default the server is retrieval-only: it builds no LLM client. It offers four tools:

| Tool | What it does |
|------|--------------|
| `search(query, top_k, mode)` | Hybrid search by default, or keyword when embedding-free (`mode`: `hybrid`, `keyword` or `semantic`; semantic and hybrid on an embedding-free index return a structured error explaining how to enable embeddings); each result has a `record_id`. `--search-mode` sets the default |
| `get_record(record_id, field, offset)` | Read one record in full, paging through long text |
| `describe_index()` | What is indexed: source, kind, size, fields |
| `grep(pattern, field, ignore_case, regex, max_matches)` | Find an exact string (an identifier, a code, a phrase); no embedding request |

Results, the per-call token cap and the error objects are described in the [agent tools guide](./agent-tools.md). A tool error is returned with `isError` set and the error object as its content, so the model can read the hint and recover.

### No API key at all

Just run it: with no key in the environment the server is embedding-free (keyword and grep only), and `--embedding-provider none` asks for that explicitly even when a key is set. Nothing is downloaded and no embedding cache directory is created.

To search by meaning with no key, use a local embedding model; nothing leaves the machine:

```bash
pip install 'ragsearch[mcp]' sentence-transformers
ragsearch-mcp /data/handbook.pdf --embedding-provider sentence_transformers
```

or, with a running Ollama server, `--embedding-provider ollama --embedding-model nomic-embed-text`.

## Connect a client

**Claude Code**

```bash
claude mcp add claims --env COHERE_API_KEY=your-key -- \
  ragsearch-mcp /data/claims.csv --name-prefix claims_ --embeddings-dir /data/.ragsearch-cache
```

**Claude Desktop and other clients that read an `mcpServers` configuration**

```json
{
  "mcpServers": {
    "claims": {
      "command": "ragsearch-mcp",
      "args": ["/data/claims.csv", "--name-prefix", "claims_", "--embeddings-dir", "/data/.ragsearch-cache"],
      "env": {"COHERE_API_KEY": "your-key"}
    }
  }
}
```

**Cursor** reads the same `mcpServers` shape from `.cursor/mcp.json` in the
project (or `~/.cursor/mcp.json` for every project). The no-key form, with uv
doing the install:

```json
{
  "mcpServers": {
    "ragsearch": {
      "command": "uvx",
      "args": ["--from", "ragsearch[mcp]", "ragsearch", "/data/contracts/"]
    }
  }
}
```

Use absolute paths: a client starts the server in a working directory of its own choosing. For the same reason pass `--embeddings-dir` when embeddings are on; without it the embedding cache goes to `./embeddings` under that directory, and the file may be embedded again on each start. An embedding-free server writes no cache unless `--cache-dir` is passed. If `ragsearch-mcp` is installed in a virtual environment, give the full path to the command.

Pass `--cache-dir /data/.ragsearch-cache` to save the built index and reload it on the next start over unchanged sources, skipping parsing and embedding (ADR-0017). A changed source or indexing option rebuilds, and the reason is logged and reported in the engine diagnostics. The cache holds a copy of the indexed text, so treat the directory like the data.

To serve several unrelated files or tables as separate indexes, add one server entry per file, each with its own `--name-prefix`. A folder, or a list of documents, is one index and needs one entry.

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `data_path` | | File to index (CSV, JSON, Parquet, PDF, DOCX, HTML, Markdown or text), a folder of documents, or several document paths |
| `--include GLOB`, `--exclude GLOB` | | Folder only: index only, or skip, files matching the glob (repeatable) |
| `--max-embedding-tokens N` | | Refuse to index when the estimated embedding tokens exceed N |
| `--engine-factory module.function` | | Instead of `data_path`: a function that returns a ready engine |
| `--embedding-provider` | `cohere` when `COHERE_API_KEY` is set, otherwise `none` | `none` (keyword and grep only), `cohere` (needs `pip install 'ragsearch[cohere]'`), `openai`, `ollama` or `sentence_transformers` |
| `--embedding-model` | provider default | Embedding model name |
| `--embedding-base-url` | | OpenAI-compatible or Ollama server URL |
| `--embedding-api-key-env` | see below | Environment variable holding the embedding key |
| `--embeddings-dir` | `./embeddings` | Embedding cache directory (unused when embedding-free) |
| `--cache-dir` | | Persistent index cache directory: save the built index and reload it on the next start over unchanged sources (ADR-0017) |
| `--llm-provider` | `none` | `cohere`, `openai` or `ollama` adds the `answer` tool |
| `--llm-model`, `--llm-base-url`, `--llm-api-key-env` | | As for embeddings |
| `--name-prefix` | | Prefix for tool names, for example `claims_` |
| `--description` | | One sentence on what the data is, shown to the model |
| `--max-result-tokens` | 2000 | Cap on the estimated tokens of one tool result |
| `--max-top-k` | 20 | Largest `top_k` a search may use |
| `--full-source-paths` | off | Report full source paths; by default a folder reports paths relative to the folder and an absolute path collapses to the file name |
| `--no-grep` | off | Do not offer the `grep` tool |
| `--sql` | off | Tables only: also offer `query_table`, a read-only SQL tool. Needs `pip install 'ragsearch[sql]'` |
| `--server-name` | `ragsearch` | Name the server reports to the client |
| `--verbose` | off | Log progress, and usage totals on exit, to stderr |

### API keys

Keys are read from environment variables only, so they do not appear in process listings or shell history. By default the server reads `COHERE_API_KEY` for Cohere and `OPENAI_API_KEY` for OpenAI. `--embedding-api-key-env NAME` and `--llm-api-key-env NAME` name a different variable.

### The `answer` tool

`--llm-provider cohere` (or `openai`, `ollama`) adds `answer(query, top_k)`, which has ragsearch's own LLM write a cited answer. Most agents do not need it: they read the search results and write the answer themselves, and each `answer` call costs an extra LLM request.

### The `query_table` tool (SQL)

For a CSV, JSON or Parquet file, `--sql` adds `query_table(sql)`, which runs one read-only SQL query over the table so the agent can filter, count, sort and aggregate exactly:

```bash
pip install 'ragsearch[mcp,sql,cohere]'
COHERE_API_KEY=... ragsearch-mcp /data/claims.csv --sql
```

The table is named `data`; the tool description lists its columns and types. Only a single `SELECT` over that table is accepted, and it runs in a sandbox with no file or network access, a row limit and a 10 second timeout. The model can read every column of the table through this tool, so leave it off if the file holds data the agent's user must not see. The checks are described in the [agent tools guide](./agent-tools.md).

`--sql` with a document (PDF, DOCX, HTML, Markdown, text), or without the extra installed, is a startup error.

## A custom engine

For a custom chunking strategy, a reranker or anything else `setup()` accepts, write a function that returns the engine and name it:

```python
# my_index.py
import os
from pathlib import Path

from ragsearch import setup


def build_engine():
    return setup(
        Path("/data/claims.csv"),
        llm_provider=None,
        embedding_api_key=os.environ["COHERE_API_KEY"],
        embeddings_dir="/data/.ragsearch-cache",
    )
```

```bash
ragsearch-mcp --engine-factory my_index.build_engine
```

The module must be importable (on `PYTHONPATH` or installed). The `answer` tool is offered when the engine has an LLM client. `--sql` works with a factory too.

To embed the server in your own program, `ragsearch.mcp_server.build_server(toolkit)` returns the `mcp` low-level `Server` for a toolkit, and `serve_stdio(toolkit)` runs it.

## Startup errors

If the server cannot start (missing file, missing key, missing extra), it prints one line beginning `ragsearch-mcp:` to stderr and exits with status 2. Clients usually show this in their MCP server log.

## Limits

- One file per server, as with `setup()`.
- Stdio transport only; there is no HTTP transport or authentication.
- The file is indexed at startup. A large file with a remote embedding provider delays the first tool listing; the embedding cache makes later starts faster, and `--cache-dir` skips parsing and embedding entirely over unchanged sources.
- The toolkit's session budgets (`max_calls`, `max_total_result_tokens`) are not exposed as options, because a server process outlives a single conversation. The per-call cap applies.
- The `ragsearch-mcp` command indexes with the default FAISS backend; it has no ChromaDB option. To serve a ChromaDB-backed index, build the engine with `setup(..., use_chromadb=True)` in your own program and pass `engine.as_tools()` to `build_server()`.

## MCP registry listing

`server.json` in the repository root is the listing for the official MCP
Registry (`io.github.mrutunjay-kinagi/ragsearch`). It describes the no-key
install above: PyPI package `ragsearch`, run with
`uvx --from 'ragsearch[mcp]==<version>' ragsearch <path>`, stdio transport, one
required positional argument for the file or folder to index. The version in
`server.json` must match a release already on PyPI whose README carries the
`mcp-name:` ownership marker, so a registry publish happens after the PyPI
release, never before; the maintainer steps are in
`.github/maintainer-mcp-registry.md`. The registry is still in preview, so
the listing format may change before general availability.
