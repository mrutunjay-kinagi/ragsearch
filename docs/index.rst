Welcome to ragsearch's Documentation!
=====================================

ragsearch is a Python library for Retrieval-Augmented Generation over structured and
unstructured data, with citations on every result and a built-in evaluation harness.
Start with the :doc:`quickstart`; the project overview lives in the
`README on GitHub <https://github.com/mrutunjay-kinagi/ragsearch#readme>`_.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started:

   quickstart
   agent-tools
   mcp-server
   agent-evaluation
   cookbook-dataset-analytics
   INDEX

.. toctree::
   :maxdepth: 2
   :caption: Reference:

   reference-api-cheat-sheet
   advanced-usage
   troubleshooting
   benchmark-interpretation

.. toctree::
   :maxdepth: 1
   :caption: Architecture Decisions:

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


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
