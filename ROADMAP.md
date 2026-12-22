# Roadmap

Where ragsearch is going, in order. This is a plan, not a promise: it
can change, and nothing here has a date. The
[changelog](./CHANGELOG.md) is the record of what has actually shipped,
and items link to the issue where they are discussed when there is one.

## Direction

ragsearch is the search tool an agent uses over your own data. Point it
at a file, a table (CSV, JSON, Parquet) or a folder of documents, and an
agent can search by meaning or by exact word, grep for identifiers, run
read-only SQL over a table, read records in full, and cite what it
found, within token budgets it cannot blow. It works as a Python
library, as tools for an agent you write (`engine.as_tools()`), and as
an MCP server (`ragsearch-mcp`) for agents you do not write.

Three commitments shape everything below:

- **Results an agent can trust come first.** Citations on every result,
  a signal when results look weak, structured errors with hints, and
  search quality measured on public datasets before a default changes,
  with the measurements published, including the ones that got worse.
- **First contact needs no key.** Install to a cited result over your
  own folder, with no account, no API key and no model download, is the
  test every release has to pass.
- **The library stays MIT and complete.** ragsearch is local-first: your
  files stay on your machine unless you choose a hosted embedding or LLM
  provider. Core search, the local MCP server and evaluation will not be
  moved behind a paywall. If a hosted service ever exists, it will be a
  separate, optional service for operation (a hosted MCP endpoint,
  shared team indexes, connectors that stay in sync), never permission
  to use the code. It is not promised and has no date; see
  [not planned](#not-planned) for what is ruled out either way.

ragsearch is the tool, and the agent is yours. It does not include an
agent loop, prompt chains or a workflow engine, and there is no plan to
add them. How it compares with frameworks and vector databases, and when
to use those instead, is in the
[comparison page](./docs/comparison.md).

## Shipped: 0.4.0

**0.4.0** (22 December 2026, current release on PyPI): more than one
file, no key needed. A folder of documents as one index, an
embedding-free first session, a slimmer base install, and an honest
surface. The [documentation site](https://mrutunjay-kinagi.github.io/ragsearch/)
is live, and the MCP server is listed in the official MCP Registry as
`io.github.mrutunjay-kinagi/ragsearch` (0.4.0). The changelog's 0.4.0
section is the detailed record, including migration notes for the
breaking changes.

- **A folder of documents as one index.** `setup("contracts/")` or a
  list of document paths builds one engine over all of them, read
  recursively, every result naming its file relative to the folder.
  One bad file does not stop the rest; skipped files are reported with
  reasons. `include` and `exclude` globs, `on_error="raise"`, and a
  `max_embedding_tokens` guard that refuses before spending.
- **Embedding-free setup.** `setup(path, llm_provider=None,
  embedding_provider=None)` indexes for keyword search and grep only:
  no key, no model download, no cache directory. Semantic and hybrid
  search raise a clear error instead of silently falling back.
  `ragsearch-mcp file.csv` with no key in the environment now serves
  this mode instead of exiting.
- **Slimmer base install (breaking).** Flask and the Cohere SDK moved
  behind the `web` and `cohere` extras, so `pip install ragsearch`
  installs only the core. The default Cohere path now needs
  `pip install 'ragsearch[cohere]'`, the web interface
  `ragsearch[web]`, and MCP with Cohere embeddings
  `ragsearch[mcp,cohere]`. Importing ragsearch no longer imports Flask
  or Cohere at all.
- **Whole-document context in `answer()`** ([#120](https://github.com/mrutunjay-kinagi/ragsearch/issues/120)):
  when the whole source document fits the context budget it is sent
  once, marked as such, instead of only the matched chunk, so facts
  elsewhere in the document reach the model. Opt out with
  `whole_document_context=False`.
- **ChromaDB mode works** ([#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76)):
  `setup(..., use_chromadb=True)` indexes through a real persistent
  backend behind the same tools, reversing an unreleased deprecation.
  The named collection is replaced with a fresh index on every
  `setup()` call. It stays an optional extra.
- **Search quality, measured.** Hybrid ranking rewritten so a
  paraphrased answer outranks a record sharing one common word, with
  identifier matches first ([#169](https://github.com/mrutunjay-kinagi/ragsearch/issues/169));
  Cohere queries embedded as queries
  ([#92](https://github.com/mrutunjay-kinagi/ragsearch/issues/92));
  a reranker receives a wider candidate pool than `top_k`
  ([#116](https://github.com/mrutunjay-kinagi/ragsearch/issues/116)).
  Numbers, including where results got worse, are in the changelog and
  ADR-0013.
- **Trust and docs.** A live documentation site
  ([#111](https://github.com/mrutunjay-kinagi/ragsearch/issues/111)),
  contributing, security and conduct files, issue templates, runnable
  [examples](./examples/README.md) that run offline with no key, a
  [comparison page](./docs/comparison.md), and a scanned PDF that says
  it has no text layer and what to do
  ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)).
- **0.3.0** (December 2026) shipped the agent toolkit
  (`engine.as_tools()` for Anthropic and OpenAI tool calling, with result
  caps, session budgets and usage tracking), the `ragsearch-mcp` server,
  semantic, keyword (BM25) and hybrid search, the weak-result signal,
  exact-match `grep`, opt-in read-only SQL over tables, cited
  `answer()`, retrieval and agent evaluation, numeric table columns and
  DOCX tables. Earlier releases are in the changelog. Trusted Publishing
  for PyPI ([#110](https://github.com/mrutunjay-kinagi/ragsearch/issues/110))
  is still to adopt; 0.4.0 shipped on the existing token.

## Next: 0.5.0, the MCP front door

Theme: one command from any MCP client to cited search over a folder.
The official MCP Registry listing is live (`io.github.mrutunjay-kinagi/ragsearch`,
0.4.0, install verified from a clean environment); what remains is the
rest of the front door.

- Other MCP directories that ingest the official registry, and server
  metadata kept current in the repository at each release.
- Zero-config folder serving that starts fast, with cold-start time
  measured and published. A persistent index cache
  (`setup(cache_dir=...)`, `ragsearch-mcp --cache-dir`, ADR-0017) saves the
  built index and reloads it over unchanged sources, so a restart skips
  parsing and embedding; it is opt-in and fingerprint-invalidated.
- Client configuration examples for the main MCP clients (Claude Code,
  Claude Desktop, Cursor), verified rather than copied.
- An evaluation report as a shareable page: retrieval scores, weak
  results and the worst questions on your own data. Done, unreleased:
  `python -m ragsearch.evaluation report` writes one self-contained HTML
  page, keyword only with no key on a folder or a CSV
  (`--embedding-provider none`), or in every search mode with embeddings.
- A public benchmark page, updated each release, including numbers that
  got worse.
- Several tables, or tables and documents together, behind one tool set,
  if user demand shows it. LiteParse parser support for scanned PDFs
  ([#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102)) if
  it unblocks them honestly.

## Later: 0.6.0, teams and connectors

Theme: from one developer's folder to a team's shared index, without
breaking local-first.

- Folder watch or re-index on change, on top of the persistent index cache
  (ADR-0017), with stable record ids across rebuilds.
- A first remote connector (for example Drive or S3), chosen by what
  users ask for, done well rather than many connectors done thinly.
- Access-control design for shared indexes, before any shared hosting.
- Measuring whether a hosted MCP endpoint is wanted at all (a waitlist
  or design partners), before building one. If the demand is not there,
  ragsearch stays a library plus consulting, and that is a success
  outcome, not a failure.

## Later still, in no order

- Web server: non-blocking start and a production (WSGI) entry point
  ([#98](https://github.com/mrutunjay-kinagi/ragsearch/issues/98)).
- OCR for scanned PDFs behind an optional extra, and DOCX text boxes,
  headers and footers
  ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)).
- The embedding cache's identity for custom providers
  ([#96](https://github.com/mrutunjay-kinagi/ragsearch/issues/96),
  [#97](https://github.com/mrutunjay-kinagi/ragsearch/issues/97)).
- Integrations as distribution, without adopting framework breadth: for
  example a LangChain tool wrapper or a LlamaIndex reader.
- Before 1.0: rename the internal `setup` module so that
  `ragsearch.setup` is only the function
  ([#94](https://github.com/mrutunjay-kinagi/ragsearch/issues/94)), and
  freeze the public API.

## Not planned

- An agent framework, prompt chains or a workflow engine. Use LangChain,
  LlamaIndex or your own loop for that; ragsearch is the search tool
  inside it.
- A vector database of its own. The index is in memory, with an embedding
  cache and an opt-in persistent index cache on disk, or a persistent
  ChromaDB collection; a shared, multi-tenant corpus belongs in a real
  vector database.
- A generic hosted RAG chat product, reselling model tokens (bring your
  own keys), or gating the library, local MCP server or evaluation
  behind a paywall. A hosted MCP endpoint as a separate service is
  possible one day if users ask for it; it is not promised, and the
  local library stays complete either way.
- Chasing connector count. One connector done well beats ten done
  thinly.

## How to influence this

Open an issue that describes what you are trying to do and where
ragsearch gets in the way. A concrete case, with a small file and the
question that fails, moves an item up faster than a feature name. If you
are running ragsearch on real files, saying so in an issue or discussion
is the strongest signal there is: adoption, not features, decides what
gets built next.
