# ragsearch

[![CI](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/mrutunjay-kinagi/ragsearch/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ragsearch)](https://pypi.org/project/ragsearch/)
[![Python](https://img.shields.io/pypi/pyversions/ragsearch)](https://pypi.org/project/ragsearch/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Search tools for LLM agents over your own CSVs and documents: agent toolkit,
MCP server, cited RAG answers, built-in evaluation.

Point ragsearch at one file, a table (CSV, JSON, Parquet) or a document (PDF,
DOCX, HTML, Markdown, text). It embeds and indexes the content, and an agent
can then search it, read records in full and cite what it found. It also works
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
| Web interface | `pip install 'ragsearch[web]'` | Flask, for `engine.run()`: the browser search interface and HTTP API |
| MCP server | `pip install 'ragsearch[mcp]'` | The `ragsearch-mcp` command. With the default Cohere embeddings, install `pip install 'ragsearch[mcp,cohere]'` |
| SQL tool | `pip install 'ragsearch[sql]'` | Read-only SQL over tables (DuckDB) |
| ChromaDB | `pip install 'ragsearch[chromadb]'` | Persistent on-disk index instead of in-memory FAISS. `setup()` replaces the named collection with a fresh index of your file on every call. Kept out of the base install partly because current chromadb releases carry unpatched upstream server advisories; ragsearch uses only the embedded client. |

LiteParse is not supported yet: its official CLI has a different interface
from the one ragsearch was written for, so ragsearch does not use it
automatically. Proper support, including OCR for scanned PDFs, is planned in
[#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102).

## Three ways to use it

| You have | Use | Where |
|---|---|---|
| An agent you write yourself (Anthropic, OpenAI or a local model) | `engine.as_tools()`: tool definitions, a dispatcher, token budgets and usage tracking | [Agent tools guide](./docs/agent-tools.md) |
| An agent you do not write (Claude Code, Claude Desktop, other MCP clients) | `ragsearch-mcp ./file.csv`: the same tools over the Model Context Protocol | [MCP server guide](./docs/mcp-server.md) |
| An application that needs answers, not tools | `engine.search()` and `engine.answer()` | [Quickstart](./docs/quickstart.md), [advanced usage](./docs/advanced-usage.md#basic-usage) |

## No API key first run

You can try ragsearch with no account and no key, using local embeddings.
`sentence-transformers` is not part of the base install (it pulls in PyTorch,
so it is a large download), and the first run downloads the default embedding
model (`all-MiniLM-L6-v2`, about 90 MB) from Hugging Face. After that first
download it runs fully offline and nothing leaves your machine.

```bash
pip install ragsearch sentence-transformers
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

# No API key: local embeddings, and no LLM client at all.
engine = setup(
    Path("claims.csv"),
    llm_provider=None,
    embedding_provider="sentence_transformers",
)

for result in engine.search("water damage in the kitchen", top_k=2):
    print(result["metadata"]["claim_id"], round(result["similarity"], 3), result["citation"]["excerpt"][:60])

toolkit = engine.as_tools()
print(toolkit.call("grep", {"pattern": "CLM-1003"})["matches"][0]["snippet"])
print(engine.search("CLM-1003", top_k=1, mode="keyword")[0]["metadata"]["claim_id"])
```

Output:

```text
CLM-1002 0.316 CLM-1002 | home | under review | Burst pipe flooded the kitc
CLM-1003 0.123 CLM-1003 | auto | denied | Windshield cracked by road debris
CLM-1003
CLM-1003
```

The first line is semantic search finding the burst pipe for "water damage"
without the words appearing in the row. The last two lines are the exact-match
escape hatches: the agent `grep` tool and keyword (BM25) search. Both make no
embedding request when they run, but building an engine still embeds the file
once, which is why this example needs a local embedding model. There is no
embedding-free setup mode yet.

With a running [Ollama](https://ollama.com) server you can skip the PyTorch
download instead: `pip install ragsearch ollama`, pull an embedding model
(`ollama pull nomic-embed-text`), and pass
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

For MCP clients, the same tools are one command (add
`--embedding-provider sentence_transformers` for the no-key path):

```bash
pip install 'ragsearch[mcp,cohere]'
COHERE_API_KEY=... ragsearch-mcp /data/claims.csv
```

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
  covers one file.

## Documentation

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
- [Documentation index](./docs/INDEX.md) and the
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
