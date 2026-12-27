# ragsearch compared with LangChain, LlamaIndex and vector databases

Short version: ragsearch is not a framework and not a database. It is the
small layer between an agent and your own files, tables and folders: one
`setup()` call indexes a CSV or a folder of documents, and the agent gets
search, exact-match grep, read-only SQL, citations, token budgets and a
weak-result signal, as Python tools (`engine.as_tools()`) or over MCP
(`ragsearch-mcp`). LangChain and LlamaIndex are much larger toolkits for
building LLM applications. A vector database is infrastructure for
storing and querying embeddings at scale. They solve different problems,
and they compose: nothing stops you using ragsearch inside a LangChain
or LlamaIndex app, or pointing it at a persistent backend.

This page is written by the ragsearch maintainers, so read it as a
position statement, not a benchmark. Where another tool is the better
choice, it says so.

## At a glance

| | ragsearch | LangChain | LlamaIndex | Vector database (Pinecone, Qdrant, Weaviate, pgvector, Chroma) |
|---|---|---|---|---|
| What it is | Agent search tools over your own files and tables | Framework for LLM apps: chains, agents, integrations | Data framework for LLM apps: ingestion, indexing, querying | Storage and similarity search over vectors |
| Unit of work | One file, one table, a folder of documents, or a list mixing documents and tables per engine | Whatever you compose | Indexes over data sources you connect | Collections of vectors with metadata |
| Tables and documents | Both, behind the same `setup()` and the same tools | Via loaders and retrievers you wire up | Via readers and indexes you wire up | Documents as vectors; tables are your problem |
| Exact match and SQL | Built in: `grep` tool, opt-in read-only SQL over tables | Possible with extra components | Possible with extra components | Metadata filters; no grep or SQL over source tables |
| Citations and budgets | Every result cited; per-call caps, session budgets, usage and cost tracking | Depends on what you build | Depends on what you build | Scores and metadata; the rest is yours |
| Weak-result signal | Built in, no LLM call | Build it yourself | Build it yourself | Build it yourself |
| Evaluation | Retrieval scoring and agent evaluation built in | Separate tooling (for example LangSmith) | Evaluation modules available | Not its job |
| MCP server | Built in: `ragsearch-mcp`, no key needed for keyword and grep | Via community or custom servers | Via community or custom servers | Some offer MCP servers for the database itself |
| First run | No key, no model download: keyword and grep over your file | Needs a model provider for most useful paths | Needs a model provider for most useful paths | Needs embeddings, and usually an account or a server to run |
| Scale | One machine, in-memory index by default; alpha software | As large as your architecture | As large as your architecture | Millions to billions of vectors, replication, access control |
| Licence and hosting | MIT library, local-first; no hosted service today | MIT, with paid platform products around it | MIT, with paid cloud products around it | Varies: managed services, open source servers, or both |

## When ragsearch fits

- An agent needs to answer from **your** data: a claims CSV, a contracts
  folder, a handbook PDF, support tickets. You want search by meaning
  and by exact word, a grep for identifiers like `CLM-1003`, and SQL for
  counts and filters, without building that plumbing.
- You want the agent to **show its work**: citations on every result, a
  flag when results look weak instead of confident nonsense, and errors
  with hints the model can recover from.
- You want **budgets**: capped result sizes, a cap on calls per session,
  and usage counted per tool, so one agent run cannot flood a context
  window or a bill.
- You want to **measure before you trust**: score retrieval on your own
  questions with no LLM calls, and evaluate the agent against a scripted
  or real model with spending guards.
- You want it **local and small**: MIT, no account, no server to run, an
  embedding-free first run with no key at all, and your choice of
  embedding and LLM provider (Cohere, OpenAI, Ollama, local
  sentence-transformers), including none.
- Your agent is a program you do not write (Claude Code, Claude Desktop,
  another MCP client) and you want one command, `ragsearch-mcp ./data`,
  between it and your files.

## When LangChain is the better choice

LangChain is a broad framework: hundreds of integrations, chains, agent
runtimes, memory, and a large community. Choose it when you are building
a whole LLM application, not just giving an agent search over a file:
multi-step workflows, many third-party services, routing between models
and tools, or a team standard that already speaks LangChain. ragsearch
deliberately has no agent loop, no prompt chains and no workflow engine,
and will not grow them. If you need those, use a framework, and consider
ragsearch as the retrieval tool inside it.

## When LlamaIndex is the better choice

LlamaIndex is built around connecting many data sources to LLMs:
readers for dozens of formats and services, index structures, query
engines and agent tooling on top. Choose it when your problem is breadth
of ingestion (many sources, kept in sync), when you want its index and
query abstractions, or when its ecosystem already covers your stack.
ragsearch reads one file, a folder of documents, or a mixed list of documents and tables per engine and keeps
the surface small on purpose; it is not trying to be a data platform.

## When a vector database is the better choice

Choose a vector database when the index itself is the product: millions
of vectors or more, many writers and readers, replication, backups,
access control, hybrid search served to many services at once, or a
managed service with an SLA. ragsearch indexes in memory by default
(FAISS), with an embedding cache on disk and an optional ChromaDB
backend for a persistent local collection. That is the right size for a
file or a folder on one machine, and the wrong size for a shared,
multi-tenant corpus. If you outgrow it, the honest path is a real
vector database, and ragsearch results and citations are plain JSON you
can carry with you.

## Honest limits of ragsearch

- Alpha software. The API works and is tested, but it is not frozen.
- One engine covers one file, one folder of documents, or an explicit
  list mixing documents, a folder and tables. Tables inside a folder join
  only when named in the list, and there is no sync or hosted tier.
- No hosted service, no accounts, no access control, no sync connectors
  today. Local-first is the design, not a missing tier.
- No OCR: a scanned PDF with no text layer is reported as such, not read.
- Keyword search matches whole words, with no stemming. Search by
  meaning needs an embedding provider, local or hosted.
- Retrieval quality is measured and published, including where a change
  made things worse; see the
  [benchmark interpretation guide](./benchmark-interpretation.md) and
  the changelog. Small numbers on small datasets are labelled as such.

## The wedge, in one sentence

Agent search over your own tables and documents, with budgets, citations
and proof it works, running locally with no key for the first session,
and the same tools over MCP for agents you do not write.

Start with the [examples](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/examples/README.md): a folder of documents
with cited results, agent tools over a CSV with a scripted model, and
MCP client configuration, each runnable offline. Then the
[quickstart](./quickstart.md) and the [roadmap](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/ROADMAP.md).
