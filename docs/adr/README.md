# Architecture Decision Records

This folder stores Architecture Decision Records (ADRs) for ragsearch.

## Current ADRs

- ADR-0002: document parsing pipeline
- ADR-0003: embedding model abstraction
- ADR-0004: llm provider registry/factory
- ADR-0005: retrieval-to-generation pipeline
- ADR-0006: incremental indexing manifest and changed-file detection
- ADR-0007: retrieval quality hooks for chunking and reranking
- ADR-0008: structured observability and evaluation harness baseline
- ADR-0009: structured-data aggregation via read-only SQL (accepted; implemented for the agent toolkit as the `query_table` tool)
- ADR-0010: default chunking for unstructured files and an answer context budget (accepted)
- ADR-0011: agent toolkit, the engine as LLM tools with budgets and usage tracking (accepted)
- ADR-0012: MCP server over the agent toolkit (accepted)
- ADR-0013: hybrid search, a keyword index beside the embeddings, and a weak-result signal (accepted)
- ADR-0014: agent evaluation harness and synthetic evaluation cases (accepted)
- ADR-0015: remove ChromaDB mode (superseded by the #76 fix; ChromaDB mode works and stays)
- ADR-0016: a folder of documents as one index (accepted; implemented for 0.4.0)
- ADR-0017: persistent index cache, opt-in save and reload (accepted)
- ADR-0018: connectors, local folder watch first, Drive by design note (proposed; local-watch prototype implemented)
- ADR-0019: a multi-source index, documents and tables behind one engine (accepted)

## Conventions

- Keep only active or historical decisions here.
- Follow existing accepted ADR format when drafting new ADRs.
- Remove bootstrap/planning-only files once decisions are finalized into real ADRs.
