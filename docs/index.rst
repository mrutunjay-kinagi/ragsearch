ragsearch
=========

Search tools for LLM agents over your own CSVs and documents: agent toolkit,
MCP server, cited RAG answers, built-in evaluation.

Install with ``pip install ragsearch`` (current release 0.4.0 on
`PyPI <https://pypi.org/project/ragsearch/>`_), then start with the
:doc:`quickstart`. The MCP server is listed in the official MCP Registry as
`io.github.mrutunjay-kinagi/ragsearch
<https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch>`_
(0.4.0), which launches the no-key server with
``uvx --from 'ragsearch[mcp]==0.4.0' ragsearch <path>``.
The project overview, including a no-API-key first run, lives in the
`README on GitHub <https://github.com/mrutunjay-kinagi/ragsearch#readme>`_.
Coding agents should start from `llms.txt <llms.txt>`_.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   quickstart
   cookbook-dataset-analytics
   cookbook-finance

.. toctree::
   :maxdepth: 2
   :caption: Guides

   agent-tools
   mcp-server
   comparison
   benchmarks
   agent-evaluation
   advanced-usage
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference-api-cheat-sheet
   api
   benchmark-interpretation
   performance

.. toctree::
   :maxdepth: 2
   :caption: Support

   consulting

.. toctree::
   :maxdepth: 1
   :caption: Architecture decisions

   adr/README
   adr/ADR-0002-document-parsing-pipeline
   adr/ADR-0003-embedding-model-abstraction
   adr/ADR-0004-llm-provider-registry
   adr/ADR-0005-retrieval-generation-pipeline
   adr/ADR-0006-incremental-indexing-manifest
   adr/ADR-0007-retrieval-quality-hooks
   adr/ADR-0008-observability-evaluation-baseline
   adr/ADR-0009-structured-aggregation-readonly-sql
   adr/ADR-0010-default-chunking-and-context-budget
   adr/ADR-0011-agent-toolkit
   adr/ADR-0012-mcp-server
   adr/ADR-0013-hybrid-search
   adr/ADR-0014-agent-evaluation
   adr/ADR-0015-remove-chromadb-mode
   adr/ADR-0016-document-folders
   adr/ADR-0017-persistent-index-cache
   adr/ADR-0018-connectors-local-watch-first
   adr/ADR-0019-multi-source-index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
