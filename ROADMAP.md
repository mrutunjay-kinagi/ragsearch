# Roadmap

This is what the maintainers intend to work on, in order. It is a plan and can change; nothing here is a promise or has a date. The [changelog](./CHANGELOG.md) is the record of what has shipped, and each item links to the issue where it is discussed.

## Direction

ragsearch is a retrieval library that an AI agent can use as a tool. One call indexes a file; the agent then searches it, reads records, runs exact-match and SQL queries, and gets results with citations and a signal when the results are weak. It also works as a plain Python library and as an MCP server.

Two things follow from that:

- **Results an agent can trust come first.** A wrong result returned with confidence costs an agent more than a missing feature, so search quality is measured on public datasets before a default changes, and the measurements are published, including the ones that got worse.
- **ragsearch is the tool, and the agent is yours.** It does not include an agent loop, prompt chains or a workflow engine, and there is no plan to add them.

## Shipped

- **0.3.0** (December 2026): the agent toolkit (`engine.as_tools()` for Anthropic and OpenAI tool calling), the MCP server, keyword and hybrid search, the weak-result signal, exact-match `grep` and read-only SQL tools, the agent evaluation harness, numeric columns in tables, DOCX tables.
- **0.2.0** (September 2026): the library installs and its examples run as written: working default models, PDF, DOCX and HTML parsing out of the box, documents split into chunks by default with a context limit in `answer()`, Python 3.10 to 3.14, ChromaDB moved to an optional extra.

## Next: 0.3.1, search quality

Small release, no new surface.

| Item | Issue | State |
| --- | --- | --- |
| Hybrid search ranks a paraphrased answer above a record that shares one common word | [#169](https://github.com/mrutunjay-kinagi/ragsearch/issues/169) | Done, unreleased |
| Cohere queries are embedded as queries | [#92](https://github.com/mrutunjay-kinagi/ragsearch/issues/92) | Done, unreleased |
| A reranker receives a wider candidate pool than `top_k` | [#116](https://github.com/mrutunjay-kinagi/ragsearch/issues/116) | Done, unreleased |
| A scanned PDF says it has no text layer and what to do | [#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83) | Done, unreleased |
| ChromaDB mode is deprecated | [#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76) | Done, unreleased |

## Then: 0.4.0, more than one file

| Item | Issue | State |
| --- | --- | --- |
| A folder of documents as one index: `setup()` takes a directory or a list of files, and every result says which file it came from. Design: [ADR-0016](./docs/adr/ADR-0016-document-folders.md) | not filed yet | Design proposed |
| A one-command evaluation report: retrieval scores, weak results and the worst questions on your own data, as a page you can share | not filed yet | Planned |
| Remove ChromaDB mode, which has never worked | [#76](https://github.com/mrutunjay-kinagi/ragsearch/issues/76) | Planned |
| `answer()` sends the whole document when it fits the context limit | [#120](https://github.com/mrutunjay-kinagi/ragsearch/issues/120) | Planned |
| Support the official LiteParse command-line tool as an optional parser | [#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102) | Planned |

## Later, in no order

- Web server: non-blocking start and a production (WSGI) entry point ([#98](https://github.com/mrutunjay-kinagi/ragsearch/issues/98)).
- Several tables, or tables and documents together, behind one set of agent tools.
- OCR for scanned PDFs behind an optional extra, and DOCX text boxes, headers and footers ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)).
- The embedding cache's identity for custom providers ([#96](https://github.com/mrutunjay-kinagi/ragsearch/issues/96), [#97](https://github.com/mrutunjay-kinagi/ragsearch/issues/97)).
- Before 1.0: rename the internal `setup` module so that `ragsearch.setup` is only the function ([#94](https://github.com/mrutunjay-kinagi/ragsearch/issues/94)).

## Project housekeeping

- Publish to PyPI with Trusted Publishing instead of an API token ([#110](https://github.com/mrutunjay-kinagi/ragsearch/issues/110)).
- Deploy the documentation site automatically ([#111](https://github.com/mrutunjay-kinagi/ragsearch/issues/111)).
- Open issue creation to everyone, with templates ([#115](https://github.com/mrutunjay-kinagi/ragsearch/issues/115)).

## Not planned

- An agent framework, prompt chains or a workflow engine.
- A hosted service.
- A vector database of its own. The index is in memory with an embedding cache on disk; a persistent or external index would be an optional backend.

## How to influence this

Open an issue that describes what you are trying to do and where ragsearch gets in the way. A concrete case, with a small file and the question that fails, moves an item up faster than a feature name.
