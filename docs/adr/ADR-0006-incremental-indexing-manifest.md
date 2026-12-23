# ADR-0006: Incremental indexing manifest and changed-file detection

- Status: accepted
- Date: 2026-04-04
- Related issue: #56

## Context

Full re-embedding on every setup run is wasteful when most source records are unchanged.
For the FAISS path, we need deterministic skip-unchanged behavior while keeping the in-memory
vector index complete for each engine instance.

## Decision

Implement incremental indexing with an on-disk embedding manifest:

- Persist a manifest under the embeddings directory with per-record content hash and embedding.
- Compute deterministic cache keys per record and compare content hash to detect changes.
- Reuse embeddings for unchanged records and generate embeddings only for new/changed records.
- Rebuild the in-memory FAISS index on each run using a mix of reused and newly generated embeddings.
- Expose deterministic indexing counters on `engine.indexing_diagnostics`, and include them in
  `engine.ingestion_diagnostics["indexing"]` for setup consumers.

## Consequences

Positive:

- Repeated setup runs avoid unnecessary embedding API calls for unchanged data.
- Changed/new records are explicitly re-embedded, reducing stale-index risk.
- Diagnostics provide deterministic observability for first-run, no-change rerun,
  and changed-file rerun scenarios.

Trade-offs:

- Manifest files introduce local state management requirements.
- Cache key strategy is tied to record ordering plus available source metadata.

## Amendment 1: embedding model identity in the manifest (proposed, 2026-09-29)

### Context

The cache key and content hash describe the record, not the model that embedded it. After
`embedding_provider`/`embedding_model_name` changed, cached vectors were reused anyway: with a new
dimension `setup()` failed with an empty `Embedding indexing failed` error, and with the same
dimension retrieval silently mixed vectors from two models. PR #90 changed the default Cohere
embedding model (`large`, 4096-d, retired by Cohere, to `embed-v4.0`, 1536-d), so every existing
default cache would break on upgrade.

### Decision

- Manifest schema version 2 adds `embedding_model` (the adapter class plus its model name, e.g.
  `CohereEmbeddingAdapter:embed-v4.0`) and `embedding_dim`.
- If the cached identity or dimension differs from the current engine, the whole cache is
  discarded, a warning is logged, every record is re-embedded, and
  `indexing_diagnostics["cache_invalidated_reason"]` explains why.
- A version 1 manifest (no identity) that still has records is treated as a mismatch: the model
  that produced it cannot be known, so it is re-embedded once and rewritten as version 2.
- As a second guard, a cached vector is never reused if its length differs from the vector
  backend's dimension.

### Consequences

- Upgrading from 0.1.5 or earlier re-embeds each cached corpus once, even if the model did not
  change. That one-time cost was chosen over silently reusing vectors of unknown origin.
  Checking only the dimension would avoid it, but would miss same-dimension model changes.
- Custom embedding models are identified by class name, plus a string `model_name` or `model`
  attribute when present. Custom models without one are only protected by the dimension check
  when switched between two configurations of the same class.

## Amendment 2: the identity is a compatibility contract, and can be set explicitly (#96, #97)

### Context

Amendment 1 left two gaps. A custom embedding provider with no string
`model_name` or `model` attribute is identified by its class name alone, so
switching it to another model with the same vector dimension reused stale
vectors and retrieval silently mixed two models. And nothing said the
identity string is a contract: a harmless-looking refactor (renaming an
adapter class or its model attribute, changing the format, changing a
default model) would make every user re-embed their corpora on upgrade,
costing embedding API money and time with no warning.

### Decision

- The identity format and its inputs are a cache compatibility contract.
  Any change to an adapter class name, its model attribute, the identity
  format or a default embedding model invalidates user caches and needs a
  CHANGELOG entry under "Changed" saying a one-time re-embed will happen.
  The built-in adapter identities, defaults included, are pinned by tests
  (`libs/tests/test_embedding_cache_identity.py`) so an accidental rename
  fails CI; updating a pin is the deliberate act that triggers the
  changelog rule. CONTRIBUTING.md carries the same rule for contributors.
- Custom providers should expose a string `model_name` (or `model`)
  attribute naming the model they call; the docs say so where custom models
  are introduced.
- `setup(..., embedding_cache_id=...)`, and the same keyword on
  `RagSearchEngine`, set the identity explicitly, replacing the derived one
  verbatim. It is an additive keyword; public contracts are unchanged. The
  caller owns the contract: keep it stable for one vector space, change it
  whenever the model, its weights or the text preprocessing change. It also
  covers one model name served by two endpoints with different weights,
  which the derived identity cannot tell apart. An empty or non-string
  value, the reserved `"none"`, and combining it with an embedding-free
  engine are rejected before any parsing or provider call.
- No cache format change. The explicit identity is stored in the existing
  manifest `embedding_model` field; the manifest version is unchanged, and
  without the option the derived identity is byte for byte what it was, so
  existing embedding caches keep matching. First adopting the option, or
  changing its value, is an identity change like any other: one re-embed,
  with the warning naming both identities. Setting it to the identity an
  existing cache already records keeps that cache, which is the migration
  path when the vectors really are from the same model.
- The persistent index cache (ADR-0017) fingerprint gains a `cache_id`
  entry in its embedding configuration only when the option is set, so
  entries saved before it existed keep their exact fingerprint and still
  hit. With it set, a changed identity is a configuration change: the entry
  is rebuilt and overwritten, never served, so two custom models never
  share a persistent index either.

## Verification

Tests cover:

- first-run indexing (all records new)
- no-change rerun (all records reused)
- changed-record rerun (only changed records embedded)
- upgrade from a version 1 manifest written with a different model and dimension (all re-embedded, warning logged)
- same-dimension model change and dimension-only change (all re-embedded)
- unchanged model and dimension (cache reused, no warning)
- custom provider without a model name plus an explicit identity: same
  identity reuses, changed identity re-embeds, for both the embedding
  manifest and the persistent index cache (#96)
- built-in adapter identities pinned, defaults included (#97)
