# ADR-0015: Remove ChromaDB mode

- Status: superseded (2026-12-21) by the ChromaDB fix for #76. The deprecation was implemented on
  `develop` after 0.3.0 and never released; the planned removal in 0.4.0 is cancelled. The original
  decision is kept below for history.
- Date: 2026-12-08
- Related issues: #76, #125

## Amendment: superseded by the fix (2026-12-21)

ChromaDB mode is fixed instead of removed, so this ADR no longer describes the plan:

- `ChromaVectorDB` implements the `VectorBackend` protocol (cosine space, no ChromaDB embedding
  function, so queries use the configured provider and no model is downloaded), and `setup()`
  routes both backends through one indexing path. `search()`, `answer()`, keyword and hybrid
  modes and `engine.as_tools()` work in ChromaDB mode as they do with FAISS, which answers the
  second-class-mode concern below: the 0.3.0 features sit on the indexed table and the protocol,
  not on FAISS itself.
- The `DeprecationWarning` added with this ADR is removed before any release carried it, and the
  deprecation tests become behaviour tests that pin the absence of the warning.
- What stands from the original decision: chromadb stays an optional extra because of the
  unpatched upstream advisories, and ragsearch uses only the embedded client.
- Two semantics come with the fix. The named collection is replaced with a fresh index of
  `data_path` on every `setup()` call, mirroring the in-memory FAISS backend, so it must not
  point at a collection whose contents should be kept. And `engine.chromadb_search()` now embeds
  the query with the configured model and only serves collections indexed by ragsearch; a
  collection built elsewhere is queried with chromadb directly.
- Removal would be reconsidered if the advisories worsen, if the backend cannot keep up with a
  future multi-source design, or if nobody uses it once it works. That would be a new ADR.

## Context

`setup(..., use_chromadb=True)` has been in the public API since 0.1, and it has never worked:

- It builds the engine with no vector index, so the data is not embedded or indexed.
- `search()` and `answer()` fail with `'NoneType' object has no attribute 'search'`.
- The agent toolkit, the MCP server, keyword and hybrid search all refuse such an engine.
- The one path that returns something, `engine.chromadb_search()`, queries a collection the user built elsewhere, with Chroma's own embedding function instead of the configured embedding model, and returns Chroma's raw result instead of ragsearch results with citations.

Issue #76 proposed fixing it with a `ChromaBackend` behind the `VectorBackend` protocol. Since then:

- chromadb became an optional extra in 0.2.0 (#125) because its releases carry unpatched security advisories, including a pre-authentication code injection in its server (GHSA-f4j7-r4q5-qw2c). On 2026-12-08 the latest release, 1.5.9, still lists them. ragsearch uses only the embedded client, but security scanners flag the dependency.
- Everything added in 0.3.0 (keyword and hybrid search, record lookup, the agent tools) is built on the in-memory index and the indexed table. A Chroma backend would need its own version of each, or would stay a second-class mode.
- No issue, discussion or question from a user of this mode exists.

## Decision

1. **ChromaDB mode is removed in 0.4.0**, not fixed: `use_chromadb`, `chromadb_sqlite_path`, `chromadb_collection_name`, `RagSearchEngine.chromadb_search()`, the helpers in `vector_db.py`, the `chromadb` extra, the two samples and the mode's tests.
2. **Until then it is deprecated, with no change in behaviour.** `setup()` with any of the three options, and `chromadb_search()`, emit a `DeprecationWarning` that names 0.4.0 and the FAISS backend. The warning points at the caller's line.
3. **It is not removed in a 0.3.x release**, because a call that passes `use_chromadb=False` explicitly would start failing with a `TypeError`, and `chromadb_search()` does return results for someone who built a collection themselves.
4. **The `VectorBackend` protocol stays.** A different persistent or external index remains possible; it would be designed with the multi-source work planned for 0.4, with all search modes in scope from the start.

## Consequences

Positive:

- The public API stops advertising a mode that fails.
- One fewer dependency with open advisories to explain, and the error messages that mention issue #76 can go.

Trade-offs:

- Anyone relying on `chromadb_search()` has to query their collection with chromadb directly, which is what that method does in three lines.
- ragsearch has no persistent vector store other than its own embedding cache until a new backend is designed.

## Verification

Originally `libs/tests/test_chromadb_deprecation.py`. Since the amendment, `libs/tests/test_chromadb_not_deprecated.py` pins the opposite: no `DeprecationWarning` from `setup()` in ChromaDB mode, from a ChromaDB option without the mode, from `chromadb_search()`, or from the default `setup()`; the backend itself is covered by `libs/tests/test_chromadb_backend.py`.
