# ADR-0013: Hybrid search, a keyword index beside the embeddings, and a weak-result signal

- Status: accepted (2026-12-07). Implemented in 0.3.0.
- Date: 2026-12-07
- Related issues: #150

## Context

Search was dense-only: the query is embedded and FAISS returns the nearest vectors. That works for questions about meaning. It is unreliable for exact lookups, such as "claim CLM-1003", a version string, a part number or a surname, because an embedding does not reliably separate `CLM-1003` from `CLM-1004`. The agent tools guide listed this as a limit.

An agent has a second problem. Dense search always returns `top_k` results, however poor, and nothing in the result says that they are poor. The model then answers from irrelevant rows, or keeps searching with no reason to stop.

## Decision

1. **A BM25 index in pure Python.** `ragsearch.lexical.BM25Index` indexes `engine.index_data["combined_text"]`, the same text and the same rows, in the same order, as the vectors. Position `i` in the keyword index is `record_id` `i` in FAISS. It is built in memory when the engine is built and is not written to disk. It is built from the indexed rows, not from the embedding cache, so a run that reuses cached vectors indexes the same text as a run that embeds everything. It adds no dependency.
2. **The tokenizer keeps identifiers whole and also indexes their parts.** Text is lower-cased. A token is a run of letters, digits and `_`; runs joined by one `.` or `-` stay together, so `CLM-1003`, `v0.2.0`, `a_b` and `3.5` are single tokens. A joined token is also indexed as its parts (`clm-1003`, `clm`, `1003`), so a query for `1003` or `water` finds `CLM-1003` and `water-damage`. The full identifier still ranks first, because it matches the whole token and the parts. There is no stemming, no stop-word list and no prefix matching.
3. **Terms found in more than half of the records are ignored** when the index has at least three records. Such a term cannot tell records apart, and in the classic BM25 formula its weight is zero or negative. Without this rule every row of a table with `CLM-` ids would be a keyword match for an id that does not exist.
4. **Three modes on `search()`.** `search(query, top_k=5, mode=None)` accepts `"semantic"`, `"keyword"` and `"hybrid"`. `None` uses the engine's `search_mode`, which `setup(..., search_mode="semantic")` sets and which defaults to `"semantic"`. `answer()` uses the engine's mode. Keyword mode makes no embedding request and returns only records that contain a query term, so it can return fewer than `top_k` results, or none.
5. **Hybrid is reciprocal rank fusion with k=60.** Each ranking contributes `1 / (60 + rank)`. The candidates are the top `max(4 * top_k, 20)` of each ranking. RRF uses ranks only, so cosine similarities and BM25 scores need no common scale and no tuning weight. On equal fused scores the keyword match comes first. The reranker hook (ADR-0007) runs on the fused results.
6. **Score fields by mode.** A semantic result is `{metadata, citation, similarity}`, exactly as before. A keyword result has `keyword_score` (BM25) and `matched_by: ["keyword"]`, and no `similarity`. A hybrid result has `fusion_score`, `matched_by`, `similarity` when it was among the semantic candidates, and `keyword_score` when it was among the keyword candidates. `similarity` always means cosine similarity and is absent when none was computed.
7. **The toolkit defaults to hybrid.** The `search` tool gains `mode` (an enum of the three) and the toolkit option `search_mode="hybrid"`. The toolkit is unreleased, so this changes no released behaviour. Each tool result carries `mode`, and each hit carries `matched_by` and one `score`: the cosine similarity in semantic mode, the BM25 score in keyword mode, and in hybrid mode the fused score scaled so that 1.0 means "first in both rankings".
8. **A weak-result signal, without an LLM.** The search tool adds `weak_results: true`, a `weak_reason` and a hint (rephrase, try keyword mode, or conclude that the data lacks the answer) when:
   - a keyword search matched nothing (`no_keyword_match`); or
   - no returned record contains a query term, and the best cosine similarity is below `weak_similarity_threshold`, default 0.3 (`no_keyword_overlap_low_similarity`); or
   - no returned record contains a query term, at least three results were returned, and their similarities differ by less than `weak_similarity_spread`, default 0.02 (`no_keyword_overlap_flat_similarity`).

   Both values are toolkit options, and `None` switches a rule off. The results are still returned; the flag is advice.

## Alternatives considered

- **A BM25 library (`rank_bm25`, `bm25s`) or a search engine (Tantivy, SQLite FTS5).** Each is a dependency or a build step for about a hundred lines of arithmetic. The index is small enough to hold in memory at the sizes ragsearch targets. A faster backend can replace `BM25Index` later behind the same two methods.
- **Weighted score fusion (`alpha * cosine + (1 - alpha) * bm25`).** It needs both scores on one scale and an `alpha` tuned per corpus and per embedding model. RRF needs neither.
- **Changing the default of `setup()` to hybrid.** It would change the results and the result fields of released code. The default can change in a later release once hybrid has been measured on real corpora.
- **Keeping identifiers whole only, with no parts.** Then `1003` would not find `CLM-1003` and `water` would not find `water-damage`. Indexing only the parts would lose the exact-identifier boost.
- **A stop-word list as the only rule.** It is language-specific and misses corpus-specific filler, such as a column name repeated in every row; the document-frequency rule covers that. A short list of English function words was added for query terms after the first run with a real embedding model: in the eight-row sample table `the` is in four rows and `in` in two, so neither is "too common", and "zebra migration patterns in the Serengeti" counted as a keyword match, was not flagged as weak (best cosine similarity 0.05) and brought keyword noise into the hybrid ranking. The list applies to queries only, a query of nothing but such words is searched as written, and `BM25Index(stopwords=...)` replaces it or switches it off.
- **A similarity threshold alone for the weak signal.** Cosine ranges differ too much between embedding models. Requiring that no query term appears in the results makes the rule fire far less often on good results.
- **Asking an LLM to judge the results.** It costs a request per search and needs a model the engine may not have.

## Consequences

- An exact identifier is found in keyword and hybrid mode; the test suite shows a query that misses in semantic mode and hits in both.
- `search()` with no `mode` and no `search_mode` returns what it returned before. The `search_completed` observability event gains a `mode` field.
- Custom rerankers that read `result["similarity"]` must handle its absence when they are used with keyword or hybrid mode.
- Building the engine also tokenizes every indexed record. Memory grows with the number of distinct terms and postings. The index is not persisted, so it is rebuilt at every `setup()`.
- Keyword matching is on whole tokens: no stemming (`claim` does not find `claims`), no prefix or fuzzy matching, and text without spaces between words (Chinese, Japanese) is not segmented.
- The common-term rule can drop a term the user cares about when more than half of the records contain it. In a corpus of three or four records that happens easily; semantic and hybrid mode still rank those records.
- The weak-result signal is a heuristic:
  - The default threshold of 0.3 was chosen from typical cosine ranges of current embedding models and was not measured against real providers. Models whose similarities rarely fall below 0.7 never trigger the threshold rule; only the spread rule can fire for them.
  - A correct result found by paraphrase alone (no shared word) with a low similarity is flagged. A wrong result that happens to share an uncommon word with the query is not.
  - The spread rule needs three results, and several equally relevant records that share no word with the query look "flat" too.
- Not covered: filters and aggregates over table columns (ADR-0009, #148), and ChromaDB mode (#76), where no keyword index is built.
