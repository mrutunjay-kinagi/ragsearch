---
orphan: true
---

# ragsearch documentation

The map of this folder, for browsing on GitHub. The same pages are built into
the [documentation site](https://mrutunjay-kinagi.github.io/ragsearch/)
(Sphinx, see `conf.py` and `index.rst`); this file is kept out of the site navigation because the site
has its own. The MCP server is also listed in the [official MCP
Registry](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch)
as `io.github.mrutunjay-kinagi/ragsearch` (0.4.0).

## Quick Start

- **New to ragsearch?** → [Quickstart Guide](./quickstart.md) (5 min read)
- **Try an example?** → [Cookbook: Dataset Analytics](./cookbook-dataset-analytics.md) or [Cookbook: Finance](./cookbook-finance.md)
- **Need API details?** → [API Reference & Cheat Sheet](./reference-api-cheat-sheet.md)

## Core Documentation

### Using ragsearch

| Document | Purpose | Audience |
|----------|---------|----------|
| [Quickstart Guide](./quickstart.md) | Get up and running in 5 minutes | New users |
| [Cookbook: Dataset Analytics](./cookbook-dataset-analytics.md) | One table of support tickets: semantic and keyword search, SQL, weak results, evaluation | All users |
| [Cookbook: Finance](./cookbook-finance.md) | Synthetic annual reports plus a prices table in one multi-source index: cited search, SQL aggregation | All users |
| [Using ragsearch as an agent tool](./agent-tools.md) | Tool definitions, agent loops, budgets, usage and errors | Agent builders |
| [Serving an index over MCP](./mcp-server.md) | The `ragsearch-mcp` command and client configuration | Users of MCP clients |
| [Comparison with LangChain, LlamaIndex and vector databases](./comparison.md) | What ragsearch is and is not, and when to use the others instead | Evaluators |
| [Examples](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/examples/README.md) | Six runnable offline examples: folder search, CSV agent tools, MCP client configuration, LangChain and OpenAI Agents SDK wrappers, finance cookbook | New users |
| [Evaluating an agent that uses ragsearch](./agent-evaluation.md) | Agent tasks, spending limits, the report, and generating cases with an LLM | Agent builders, QA |
| [API Reference & Cheat Sheet](./reference-api-cheat-sheet.md) | Complete API contract and schemas | Developers |
| [API reference (generated)](./api.rst) | `setup()` and `RagSearchEngine` signatures from the docstrings, built into the site | Developers |
| [Advanced Usage](./advanced-usage.md) | Diagnostics, retrieval tuning, evaluation, web interface, providers and backends | Developers |

### Troubleshooting & Quality

| Document | Purpose | Audience |
|----------|---------|----------|
| [Troubleshooting Guide](./troubleshooting.md) | Common issues and solutions | Users experiencing problems |
| [Benchmarks](./benchmarks.md) | Retrieval quality by search mode, install size, first cited result and MCP start, with method and limits | Evaluators |
| [Benchmark Interpretation Guide](./benchmark-interpretation.md) | Understanding test results and metrics | QA & maintainers |
| [Performance](./performance.md) | Setup and search timings on a 10,000-record table and a 500-document folder, and how to reproduce them | Developers, QA & maintainers |

## Architecture & Design

- **Architecture Decision Records** → See [ADR overview](./adr/README.md)
- **Document parsing pipeline** → [ADR-0002](./adr/ADR-0002-document-parsing-pipeline.md)
- **Embedding model abstraction** → [ADR-0003](./adr/ADR-0003-embedding-model-abstraction.md)
- **LLM provider registry/factory** → [ADR-0004](./adr/ADR-0004-llm-provider-registry.md)
- **Retrieval-to-generation pipeline** → [ADR-0005](./adr/ADR-0005-retrieval-generation-pipeline.md)
- **Incremental indexing manifest** → [ADR-0006](./adr/ADR-0006-incremental-indexing-manifest.md)
- **Retrieval quality hooks** → [ADR-0007](./adr/ADR-0007-retrieval-quality-hooks.md)
- **Observability & evaluation baseline** → [ADR-0008](./adr/ADR-0008-observability-evaluation-baseline.md)
- **Structured-data aggregation via read-only SQL** (accepted; implemented for the agent toolkit) → [ADR-0009](./adr/ADR-0009-structured-aggregation-readonly-sql.md)
- **Default chunking and answer context budget** (accepted) → [ADR-0010](./adr/ADR-0010-default-chunking-and-context-budget.md)
- **Agent toolkit** (accepted) → [ADR-0011](./adr/ADR-0011-agent-toolkit.md)
- **MCP server** (accepted) → [ADR-0012](./adr/ADR-0012-mcp-server.md)
- **Hybrid search and weak-result signal** (accepted) → [ADR-0013](./adr/ADR-0013-hybrid-search.md)
- **Agent evaluation** (accepted) → [ADR-0014](./adr/ADR-0014-agent-evaluation.md)
- **Remove ChromaDB mode** (superseded by the #76 fix; ChromaDB mode works and stays) → [ADR-0015](./adr/ADR-0015-remove-chromadb-mode.md)
- **A folder of documents as one index** (accepted, implemented) → [ADR-0016](./adr/ADR-0016-document-folders.md)
- **Persistent index cache** (accepted) → [ADR-0017](./adr/ADR-0017-persistent-index-cache.md)
- **Connectors, local folder watch first** (proposed, prototype implemented; Drive design note) → [ADR-0018](./adr/ADR-0018-connectors-local-watch-first.md)
- **A multi-source index, documents and tables behind one engine** (accepted, implemented) → [ADR-0019](./adr/ADR-0019-multi-source-index.md)

## Support

- **Consulting and support** → [Consulting and support](./consulting.md) (production RAG review, integration sprint, support retainer; the library stays MIT and complete)
- **Report issues** → [GitHub Issues](https://github.com/mrutunjay-kinagi/ragsearch/issues)
- **Suggest improvements** → Open a discussion or PR
- **Questions?** → See [Troubleshooting](./troubleshooting.md) first

---

## Documentation Map

```
docs/
├── INDEX.md                              # This file
├── quickstart.md                         # Getting started (5 min)
├── cookbook-dataset-analytics.md         # Walkthrough on one table: search, SQL, evaluation
├── cookbook-finance.md                   # Synthetic reports plus prices in one multi-source index
├── agent-tools.md                        # Search tools for LLM agents
├── mcp-server.md                         # The ragsearch-mcp command
├── comparison.md                         # Versus LangChain, LlamaIndex, vector databases
├── consulting.md                         # Consulting and support offers from the maintainer
├── agent-evaluation.md                   # Agent evaluation and generated cases
├── reference-api-cheat-sheet.md          # API contracts + examples
├── api.rst                               # Generated API reference (site only)
├── index.rst                             # Site landing page and navigation
├── conf.py                               # Sphinx configuration
├── advanced-usage.md                     # Diagnostics, tuning, evaluation, web UI, providers
├── troubleshooting.md                    # Common issues & solutions
├── benchmarks.md                         # Mode comparison, install and first-run numbers
├── benchmark-interpretation.md           # Metrics & test results
├── performance.md                        # Setup/search timings and the benchmark
├── adr/                                  # Architecture decisions
│   ├── README.md
│   ├── ADR-0002-document-parsing-pipeline.md
│   ├── ADR-0003-embedding-model-abstraction.md
│   ├── ADR-0004-llm-provider-registry.md
│   ├── ADR-0005-retrieval-generation-pipeline.md
│   ├── ADR-0006-incremental-indexing-manifest.md
│   ├── ADR-0007-retrieval-quality-hooks.md
│   ├── ADR-0008-observability-evaluation-baseline.md
│   ├── ADR-0009-structured-aggregation-readonly-sql.md
│   ├── ADR-0010-default-chunking-and-context-budget.md
│   ├── ADR-0011-agent-toolkit.md
│   ├── ADR-0012-mcp-server.md
│   ├── ADR-0013-hybrid-search.md
│   ├── ADR-0014-agent-evaluation.md
│   ├── ADR-0015-remove-chromadb-mode.md
│   ├── ADR-0016-document-folders.md
│   └── ADR-0017-persistent-index-cache.md
└── build/                                # Generated Sphinx docs (HTML, not committed)
```

---

*Comprehensive API docs, troubleshooting, and benchmarking guides.*
