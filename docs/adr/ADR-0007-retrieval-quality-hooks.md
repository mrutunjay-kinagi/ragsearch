# ADR-0007: Retrieval quality hooks for chunking and reranking

- Status: accepted
- Date: 2026-04-04
- Related issue: #57

## Context

Retrieval quality needs configurable extension points without changing baseline
behavior. The existing path indexes one embedding per row and returns raw
similarity-ranked results. We need additive hooks for chunking and reranking
while preserving deterministic defaults and backward compatibility.

## Decision

Introduce optional retrieval quality hooks:

- Add chunking strategy interface (`chunk_text(text) -> list[str]`) used before indexing.
- Add reranker interface (`rerank(query, results) -> list[dict]`) used after retrieval.
- Keep defaults equivalent to current behavior:
  - `RowChunkingStrategy`: row-level indexing parity.
  - `NoOpReranker`: no change to retrieval ordering.
- Wire hooks through `setup()` into `RagSearchEngine` as optional parameters.
- Keep hook behavior additive and deterministic, with explicit tests for parity and boundaries.

## Consequences

Positive:

- Enables retrieval quality experiments without forcing framework migration.
- Preserves stable behavior for existing users when hooks are not configured.
- Creates a clean contract for future quality upgrades (e.g., semantic chunking, model-based rerankers).

Trade-offs:

- Chunking changes can alter retrieval boundaries and manifest/cache cardinality.
- Misconfigured custom hooks can degrade relevance or latency if not validated.

## Verification

Tests cover:

- default path parity against explicit default hooks
- deterministic chunking boundary behavior
- reranker-enabled ordering behavior
- setup wiring for chunking and reranker parameters

## Amendment: the reranker's candidate pool (after 0.3.0)

Issue #116. `search()` retrieved `top_k` results, gave them to the reranker and returned them. A reranker could reorder those results but never return one the first ranking had placed lower, which is the main reason to rerank.

- **With a reranker, `search()` retrieves a pool, reranks it and returns the first `top_k`.** The pool is `candidate_k` when set, otherwise `max(4 * top_k, 20)`; it is never smaller than `top_k`. In hybrid mode the two rankings are fused to at least that depth first.
- **Without a reranker nothing changes.** The default `NoOpReranker` gets exactly `top_k` results, so results, cost and call patterns are as before. An explicit `candidate_k` with the default reranker retrieves more and returns the same results.
- **It is configured on the engine**, `setup(..., candidate_k=...)`, not per call, so `search()`, `answer()`, `/query` and `/answer` keep their signatures.
- The pool costs no extra embedding request; it asks the index for more neighbours. The cost is the reranker's own work on more results.

**Changed behaviour:** an engine that already has a custom reranker now gives it more results than `top_k`, so its results can change. `candidate_k=top_k` cannot be expressed for every `top_k` at once; a reranker that wants the old behaviour can cut its input to the first results itself.

### Measurement

A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranking the semantic results of `all-MiniLM-L6-v2`, `top_k=5`. "Right record first" per pool size:

| Dataset | Queries | No reranker | Pool 5 (= top_k) | Pool 10 | Pool 20 | Pool 50 |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 300 | 0.503 | 0.577 | 0.567 | 0.567 | 0.563 |
| NFCorpus | 323 | 0.418 | 0.452 | 0.461 | 0.474 | 0.495 |
| FiQA | 648 | 0.347 | 0.373 | 0.373 | 0.370 | 0.361 |

The support for a wider pool is modest. Reranking helps on all three. Widening the pool helps on NFCorpus, and makes no difference beyond noise on SciFact and FiQA (three queries in either direction). A pool of 20 was never clearly worse than a pool of 5 and was better on one dataset; a pool of 50 costs 2.5 times the reranking work for a gain on one dataset and a small loss on another. So the default is 20 for the usual `top_k` of 5 or less, by the same rule hybrid search uses for its candidates. A stronger reranker may gain more from a wider pool; this was one small model.

## Verification of the amendment

`libs/tests/test_candidate_pool.py`: a reranker returns a result from outside `top_k`; the default path retrieves exactly `top_k`; `candidate_k` and its lower bound; all three search modes; a pool larger than the data; `answer()`; validation; `setup()` wiring.

