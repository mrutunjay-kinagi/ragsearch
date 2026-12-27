# Serving an index over MCP

`ragsearch-mcp` indexes one file, a folder of documents, or several paths (documents, a folder and tables mixed) as one index, and serves search tools to any [Model Context Protocol](https://modelcontextprotocol.io) client, such as Claude Code or Claude Desktop. Use it when the agent is a program you do not write yourself. If your own code calls a model API, use the [agent toolkit](./agent-tools.md) directly; the MCP server is a thin layer over it and offers the same tools. Search is hybrid (semantic plus BM25 keyword) when
embeddings are configured, and keyword and grep with no API key when they
are not.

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

With a Cohere key (hybrid search, meaning plus exact words; Cohere is the default embedding provider):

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

The command indexes the file, then speaks MCP on stdin and stdout until the client disconnects. A folder of documents works the same way, read recursively with every result naming its file relative to the folder, and several paths can be listed to index them as one, mixing documents, a folder and tables:

```bash
COHERE_API_KEY=... ragsearch-mcp /data/contracts/
COHERE_API_KEY=... ragsearch-mcp /data/a.pdf /data/b.docx
```

`--include` and `--exclude` filter folder entries by glob (repeatable), and `--max-embedding-tokens` refuses to index, before spending, when the estimated embedding tokens exceed the limit. Tables inside a folder are skipped and reported at startup in the engine diagnostics; name the table as its own path to index it beside the folder, as in `ragsearch-mcp ./contracts/ ./claims.csv ./regions.csv`. With several paths including a table, `query_table` is offered automatically when the `sql` extra is installed (a missing extra warns on stderr and serves the search tools); `--sql` makes it required. A single path is unchanged: `query_table` only with `--sql`. A path that does not exist is a startup error. A client normally starts it for you (see below). Logs and errors go to stderr.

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

Every configuration below starts the same server the
official MCP Registry listing
installs, pinned to the current release:

```bash
uvx --from 'ragsearch[mcp]==0.4.0' ragsearch /absolute/path
```

Replace `/absolute/path` with the absolute path to your file or folder of
documents. Absolute paths matter: a client starts the server in a working
directory of its own choosing. `uvx` must be on the `PATH` the client sees;
if the client cannot find it, use the full path to `uvx` as the command
(`which uvx` on macOS or Linux, `where uvx` on Windows). The first start
downloads the package and its dependencies, so it is slower than later
starts.

Two variants are given per client:

- **No key.** Keyword and grep search only. Nothing is downloaded beyond the
  package itself, no account is needed, and no data leaves the machine. The
  `--embedding-provider none` flag makes this explicit, so a key that happens
  to be in the environment is not picked up by accident.
- **Cohere.** Search by meaning with Cohere embeddings. This needs the
  `cohere` extra as well as the `mcp` extra, so the package spec becomes
  `ragsearch[mcp,cohere]==0.4.0`, plus your key in `COHERE_API_KEY`. The
  `--embeddings-dir` flag keeps the embedding cache in a known place;
  without it the cache goes to `./embeddings` under whatever directory the
  client starts the server in, and the file may be embedded again on each
  start. Replace `/absolute/path/.ragsearch-cache` with a directory you own.

To serve several unrelated files or tables as separate indexes, add one
server entry per file, each with its own name and `--name-prefix`. A folder,
or a list of paths mixing documents and tables, is one index and needs one
entry. After connecting,
check that the server lists the `search`, `get_record`, `describe_index`
and `grep` tools, then ask the client to describe the index.

### Claude Desktop

Claude Desktop reads local servers from `claude_desktop_config.json`. Open it
from the app (Claude menu, then Settings, then the Developer tab, then Edit
Config, which creates the file if it does not exist), or edit it directly:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`

If the file already has an `mcpServers` object, add `ragsearch` inside it
rather than replacing the file. On Windows, write paths with doubled
backslashes (`C:\\Users\\you\\contracts`) or forward slashes. Save, then quit
Claude Desktop completely and reopen it; a running app does not pick up an
edited file. Format and locations per the
[MCP guide to connecting local servers](https://modelcontextprotocol.io/docs/draft/develop/connect-local-servers).

No key:

```json
{
  "mcpServers": {
    "ragsearch": {
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "none"
      ]
    }
  }
}
```

Cohere (replace `your-key`; keep this file private, it now holds a secret):

```json
{
  "mcpServers": {
    "ragsearch": {
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp,cohere]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "cohere",
        "--embeddings-dir", "/absolute/path/.ragsearch-cache"
      ],
      "env": {"COHERE_API_KEY": "your-key"}
    }
  }
}
```

### Claude Code

Claude Code registers a local stdio server with `claude mcp add`. Everything
after `--` is the server command, passed through untouched, so the server's
own flags are not read as Claude Code options. `--env` accepts several
`KEY=value` pairs, so another option (`--transport stdio`) sits between it
and the server name; otherwise the CLI reads the name as one more pair and
rejects it. The default scope is local (this project, private to you, stored
in `~/.claude.json`); add `--scope user` for every project, or
`--scope project` to write a `.mcp.json` at the project root that a team can
share through version control. Do not commit a real key in a project file:
in `.mcp.json`, write the value as `${COHERE_API_KEY}` and Claude Code
expands it from your environment. Check the result with `claude mcp get
ragsearch` or `/mcp` in a session. Command form and scopes per the
[Claude Code MCP reference](https://code.claude.com/docs/en/mcp).

No key:

```bash
claude mcp add ragsearch -- \
  uvx --from 'ragsearch[mcp]==0.4.0' ragsearch /absolute/path \
  --embedding-provider none
```

Cohere (replace `your-key`):

```bash
claude mcp add --env COHERE_API_KEY=your-key --transport stdio ragsearch -- \
  uvx --from 'ragsearch[mcp,cohere]==0.4.0' ragsearch /absolute/path \
  --embedding-provider cohere \
  --embeddings-dir /absolute/path/.ragsearch-cache
```

### Cursor

Cursor reads `mcp.json` in two places: `.cursor/mcp.json` in the project
(that project only, shareable through version control) and
`~/.cursor/mcp.json` in your home directory (every project). Save the file,
then check the server under Customize, then MCPs. Cursor resolves
`${env:NAME}` in `env` values, so the Cohere variant below reads the key
from the environment Cursor was started with instead of storing it in the
file; make sure `COHERE_API_KEY` is set there and restart Cursor after
setting it. Format and locations per the
[Cursor MCP documentation](https://cursor.com/docs/context/mcp).

No key:

```json
{
  "mcpServers": {
    "ragsearch": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "none"
      ]
    }
  }
}
```

Cohere:

```json
{
  "mcpServers": {
    "ragsearch": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp,cohere]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "cohere",
        "--embeddings-dir", "/absolute/path/.ragsearch-cache"
      ],
      "env": {"COHERE_API_KEY": "${env:COHERE_API_KEY}"}
    }
  }
}
```

### VS Code

For new setups, VS Code's own MCP reference recommends the portable
`mcpServers` format, read by the Copilot harness: `~/.copilot/mcp-config.json`
for your user (or `$COPILOT_HOME/mcp-config.json` when `COPILOT_HOME` is
set), or `.mcp.json` at the workspace root to share definitions with a team.
The guided route is Chat: Open Customizations, then MCP Servers, then Add
Server, choosing Copilot Global or the workspace-root file; editing the file
directly with the entries below is equivalent. Note the `type` and `tools`
fields, which the portable format carries and the Claude Desktop and Cursor
entries do not need. Portable entries expand `${NAME}` environment
references in `env` values, so the Cohere variant keeps the key out of the
file; set `COHERE_API_KEY` in the environment VS Code runs with.

The older editor-managed format, a top-level `servers` object in
`.vscode/mcp.json` or the user profile `mcp.json`, belongs to the deprecated
Local harness. VS Code says not to use it for new configurations; eligible
existing entries are forwarded to Copilot sessions, but a `mcpServers` block
pasted into `.vscode/mcp.json` (or a `servers` block in `.mcp.json`) is the
wrong shape for that file. Format, locations and the deprecation per the
[VS Code MCP configuration reference](https://code.visualstudio.com/docs/agents/reference/mcp-configuration).

No key:

```json
{
  "mcpServers": {
    "ragsearch": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "none"
      ],
      "tools": ["*"]
    }
  }
}
```

Cohere:

```json
{
  "mcpServers": {
    "ragsearch": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--from", "ragsearch[mcp,cohere]==0.4.0",
        "ragsearch", "/absolute/path",
        "--embedding-provider", "cohere",
        "--embeddings-dir", "/absolute/path/.ragsearch-cache"
      ],
      "env": {"COHERE_API_KEY": "${COHERE_API_KEY}"},
      "tools": ["*"]
    }
  }
}
```

Use absolute paths: a client starts the server in a working directory of its own choosing. For the same reason pass `--embeddings-dir` when embeddings are on; without it the embedding cache goes to `./embeddings` under that directory, and the file may be embedded again on each start. An embedding-free server writes no cache unless `--cache-dir` is passed. If `ragsearch-mcp` is installed in a virtual environment, give the full path to the command.

Pass `--cache-dir /data/.ragsearch-cache` to save the built index and reload it on the next start over unchanged sources, skipping parsing and embedding (ADR-0017). A changed source or indexing option rebuilds, and the reason is logged and reported in the engine diagnostics. The cache holds a copy of the indexed text, so treat the directory like the data.


## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `data_path` | | File to index (CSV, JSON, Parquet, PDF, DOCX, HTML, Markdown or text), a folder of documents, or several paths mixing documents, a folder and tables |
| `--include GLOB`, `--exclude GLOB` | | Folder entries only: index only, or skip, files matching the glob (repeatable) |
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
| `--sql` | off | Also offer `query_table`, a read-only SQL tool over the table(s). Needs `pip install 'ragsearch[sql]'`. With several paths including a table it is offered automatically when the extra is installed; `--sql` makes it required |
| `--server-name` | `ragsearch` | Name the server reports to the client |
| `--verbose` | off | Log progress, and usage totals on exit, to stderr |

### API keys

Keys are read from environment variables only, so they do not appear in process listings or shell history. By default the server reads `COHERE_API_KEY` for Cohere and `OPENAI_API_KEY` for OpenAI. `--embedding-api-key-env NAME` and `--llm-api-key-env NAME` name a different variable.

### The `answer` tool

`--llm-provider cohere` (or `openai`, `ollama`) adds `answer(query, top_k)`, which has ragsearch's own LLM write a cited answer. Most agents do not need it: they read the search results and write the answer themselves, and each `answer` call costs an extra LLM request.

### The `query_table` tool (SQL)

For a CSV, JSON or Parquet file, `--sql` adds `query_table(sql)`, which runs one read-only SQL query over the table so the agent can filter, count, sort and aggregate exactly. Several paths including tables offer it automatically, and one query can join the tables:

```bash
pip install 'ragsearch[mcp,sql,cohere]'
COHERE_API_KEY=... ragsearch-mcp /data/claims.csv --sql
```

A single table is named `data`. In a multi-source index each table is named from its file (`claims.csv` becomes `claims`, collisions are numbered in path order), one table beside documents also answers to `data`, and several tables have no `data` alias; the tool description and `describe_index` list the names, columns and types. Only a single `SELECT` over those tables is accepted, and it runs in a sandbox with no file or network access, a row limit and a 10 second timeout. The model can read every column of every table through this tool, so leave it off if a file holds data the agent's user must not see. The checks are described in the [agent tools guide](./agent-tools.md).

`--sql` with documents only, or without the extra installed, is a startup error.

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

The server is listed in the official MCP Registry as
[`io.github.mrutunjay-kinagi/ragsearch`](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch),
version 0.4.0, status active. `server.json` in the repository root is that
listing's source. It describes the no-key install above: PyPI package
`ragsearch`, run with `uvx --from 'ragsearch[mcp]==0.4.0' ragsearch <path>`,
stdio transport, one required positional argument for the file or folder to
index. Published registry versions are immutable, so each release publishes a
new listing version after the matching PyPI release, never before; the
maintainer steps are in `.github/maintainer-mcp-registry.md`. The registry is
still in preview, so the listing format may change before general
availability.
