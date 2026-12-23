# ADR-0017: Persistent index cache, opt-in save and reload

- Status: accepted
- Date: 2026-12-22
- Related: ADR-0006 (embedding manifest), ADR-0016 (folder index), #182 (embedding-free setup)

## Context

Every `setup()` rebuilt the whole index. An embedded engine reused vectors
from the embedding manifest (ADR-0006), but still parsed every file, chunked,
tokenized for BM25 and re-inserted every vector into FAISS. An embedding-free
engine cached nothing at all. For the MCP server that means every client
restart pays the full indexing cost of the folder before the first tool
listing, which is the front-door experience 0.5.0 is meant to fix. Profiling
a generated 200-document folder (1,800 chunk records) showed BM25
tokenization as the largest cold cost, then parsing, then chunking, so
caching only parsed text would have bought little: the keyword postings have
to be part of the saved index.

## Decision

`setup(..., cache_dir=...)` opts in to a persistent index cache. Without it,
nothing changes: an embedding-free engine writes nothing, an embedded engine
keeps only its embedding manifest. `ragsearch-mcp --cache-dir` exposes the
same option.

- One entry per source set in the cache directory, named
  `<label>-<identity digest>.json`, plus `<label>-<identity digest>.vectors.npy`
  for an embedded engine. The identity is the kind (file, folder, list) plus
  the resolved source paths, so corpora sharing a cache directory do not
  collide and a relative and an absolute path to the same folder share an
  entry. Indexing configuration is not part of the identity: a configuration
  change overwrites the same slot, so stale entries do not accumulate.
- The manifest is two JSON lines. The header holds the format version (1),
  the fingerprint and a SHA-256 checksum of the payload line. The payload
  holds the ingestion diagnostics, the parsed frame, the chunked index frame
  (with the whole-document text deduplicated out of chunk rows and restored
  on load) and the BM25 state (postings as parallel lists, lengths, ranking
  settings). A stale check reads only the header.
- Vectors are float32 in a NumPy file loaded with `allow_pickle=False`, with
  their own checksum in the payload. JSON floats would be several times
  larger and slower at Cohere dimensions. No pickle anywhere: a cache
  directory can be shared or copied, and loading it must never execute code.
- The fingerprint is each candidate file's absolute path, size and
  modification time (`mtime_ns`), the skipped files' names and reasons
  (hidden files excluded, so a `.git` directory churning file names does not
  invalidate), and the indexing configuration: kind, structured or not,
  chunking identity, embedding provider, model name and base URL,
  `embedding_cache_id` when one is set (#96; the key is absent otherwise, so
  entries saved before the option existed keep their exact fingerprint and
  still hit), include/exclude, on_error, the LiteParse CLI environment, and
  the ragsearch
  version. Serving options (search mode, reranker, candidate pool, the LLM,
  whole-document context) are excluded, so changing them still hits.
- Any fingerprint difference is a miss with a named reason in
  `engine.ingestion_diagnostics["index_cache"]` (sources changed,
  configuration changed, or both), and the index is rebuilt and the entry
  overwritten. A corrupt, truncated, tampered or unsupported-version entry
  is also a miss with a named reason. A cache problem never fails `setup()`:
  an unwritable cache directory or a frame the JSON format cannot represent
  builds the engine and reports `saved: false` with the error.
- Writes are atomic per file (temporary file in the same directory, fsync,
  `os.replace`), vectors first and manifest last, so the manifest is the
  commit point. A crash mid-save leaves the old entry or a checksum
  mismatch, both of which rebuild cleanly. There is no locking: two
  processes saving the same entry concurrently can interleave, and the
  checksum turns the loser into a rebuild rather than a wrong index.
- On a hit, parsing, chunking, tokenizing, embedding and the embedding
  dimension probe are all skipped. The embedding model object is still
  constructed (queries need it; a sentence-transformers model still loads),
  and provider and key validation run exactly as on a cold build, so a
  missing key fails the same way. `max_embedding_tokens` does not apply on a
  hit, because nothing is embedded and there is no spend to guard.
- With `cache_dir` and no `embeddings_dir`, the embedding manifest also
  lives in the cache directory, so one directory holds all local state. The
  manifest remains the incremental-rebuild insurance: after a source change,
  unchanged records are not re-embedded. It is JSON float lists and can be
  larger than the index entry at high dimensions; deleting it costs a
  re-embed on the next rebuild and nothing on a hit.
- A cache directory inside the indexed folder is pruned from discovery, so
  the cache never indexes or invalidates itself. `cache_dir` equal to the
  indexed folder is rejected.
- `cache_dir` with `use_chromadb=True` is rejected. A ChromaDB collection is
  already persistent and `setup()` replaces it on every call, so an index
  cache beside it would disagree about what is stored. ChromaDB users who
  want fast restarts need the collection-replacement semantics revisited
  first; that is a separate decision, not silently approximated here.

## Consequences

Positive:

- MCP and library restarts over an unchanged folder skip the indexing cost.
  Measured on a generated 200-document folder (1.6 MB of Markdown, 1,800
  chunk records, medians of 5, `benchmarks/index_cache_benchmark.py`):
  embedding-free cold 0.79s, cold with save 1.09s, warm hit 0.18s (4.4x);
  embedded with a deterministic 384-dimension fake model, restart with a
  warm embedding manifest 4.11s, warm hit 0.38s (10.8x). Provider latency is
  excluded from the embedded numbers, so a real provider makes the warm gain
  larger. The cache entry is 4.1 MB embedding-free and 6.8 MB with vectors,
  before the embedding manifest.
- Search results on a hit are identical to the cold build, including scores,
  citations, grep and the SQL tool over a restored table. Tests assert the
  equality and that a hit parses and embeds nothing.
- Invalidation is explicit and observable instead of time-based. Nothing is
  served stale silently within the fingerprint's limits.

Trade-offs and limits:

- The fingerprint is size and modification time, not a content hash, so an
  edit preserving both (for example `touch -r` after editing, or a
  filesystem with coarse timestamps) is not detected and the cached index is
  served. Hashing every file on every start would read the whole corpus to
  save parsing it, which for text formats gives back much of the win.
  Deleting the entry forces a rebuild. A test pins this behavior so it stays
  a documented choice, not an accident.
- The cache holds a copy of the indexed text and vectors. Treat the
  directory like the data; it is not encrypted.
- Frames with values JSON cannot represent (exotic parquet types, for
  example) are built but not cached, with the reason reported. Category
  dtypes restore without unused categories. Datetimes restore as timestamps.
- A custom chunking strategy is identified by class name and public scalar
  attributes, the same identity the embedding manifest uses; changing the
  strategy's code without changing its settings is not detected. The same
  applies to a provider serving a different model behind an unchanged name
  and base URL; `embedding_cache_id` (#96) is the explicit identity for that
  case, and changing it rebuilds instead of serving the old vectors.
- One slot per source set means alternating two configurations over the same
  folder rebuilds each time. That was chosen over accumulating an entry per
  configuration with no eviction policy.
- Saving costs time on the cold build (about 0.3s on the benchmark folder)
  and disk. That is why it is opt-in rather than a default cache location:
  ragsearch does not write into a directory the user did not name.

## Verification

`libs/tests/test_index_cache.py` covers round-trip search equality
(embedding-free folder, single document, list of paths, structured CSV with
types and SQL, embedded semantic, keyword and hybrid with zero embedding
calls on a hit), stale invalidation (changed, added, removed and touched
files; chunking, include and embedding model changes; embedding-free to
embedded switches), corruption (garbled, truncated and tampered manifest,
unsupported format version, corrupt and missing vectors, unwritable cache
directory), the cache inside the indexed folder, the ChromaDB rejection, the
MCP `--cache-dir` flag, and BM25 state and batch vector insert units.
`benchmarks/index_cache_benchmark.py` reproduces the cold and warm numbers.
