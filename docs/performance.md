# Performance

`benchmarks/perf_benchmark.py` measures setup time, search latency and memory
on a larger synthetic corpus, so a change can be compared before and after on
the same machine:

```bash
python benchmarks/perf_benchmark.py --runs 2 --repeats 20 --faiss-threads 1
python benchmarks/perf_benchmark.py --profile          # cProfile of one setup plus searches
python benchmarks/perf_benchmark.py --sentence-transformers   # real local model, if installed
```

The corpus is generated deterministically (seed 42): a table of 10,000 records
and a folder of 500 documents of about 600 words each (2,546 chunks after
chunking). Each corpus is indexed two ways:

- **embedding-free**: `setup(path, llm_provider=None, embedding_provider=None)`,
  keyword search only, nothing beyond the base install.
- **local-embeddings**: the full `setup()` path with a deterministic local hash
  embedder (bag of words hashed into 384 dimensions) standing in for a local
  model. This measures ragsearch's own overhead (chunking, the embedding cache
  manifest, FAISS inserts, BM25, fusion) and excludes model inference, which
  dominates a real local model's setup time and is not ragsearch code.
  Semantic and hybrid latencies from this configuration are a floor, not a
  prediction for a real model. `--sentence-transformers` runs the real
  provider instead when it is installed.

Search latency is per call over a fixed query set (identifier lookups, common
terms, topic terms) after a warmup pass. Setup time is the median of cold
setups with a fresh embedding cache, plus one warm-cache setup for the
embedded configuration. Memory is the whole-process peak RSS after setup.

## Measured results (December 2026)

One shared, CPU-quota-limited container (4 visible cores, about 1.5 CPUs of
quota), Python 3.12, `--runs 2 --repeats 20 --faiss-threads 1`, before and
after the performance pass described below, same corpus and flags. Absolute
numbers will differ on other hardware; the before/after ratios are the point.
The p95 column carries periodic pauses from the shared container's CPU
throttling (visible in both columns), so p50 is the reliable signal here.

| Corpus | Config | Setup before | Setup after | Warm-cache setup before | Warm-cache setup after |
|---|---|---:|---:|---:|---:|
| table, 10,000 records | embedding-free | 5.39 s | 4.33 s | n/a | n/a |
| table, 10,000 records | local-embeddings | 21.70 s | 8.84 s | 23.99 s | 10.12 s |
| folder, 500 docs (2,546 chunks) | embedding-free | 2.05 s | 1.80 s | n/a | n/a |
| folder, 500 docs (2,546 chunks) | local-embeddings | 5.56 s | 3.24 s | 6.17 s | 3.51 s |

Search latency, p50/p95 in milliseconds:

| Corpus | Config | Mode | Before | After |
|---|---|---|---:|---:|
| table | embedding-free | keyword | 3.61 / 65.25 | 2.47 / 49.09 |
| table | local-embeddings | semantic | 1.06 / 2.41 | 1.34 / 7.52 |
| table | local-embeddings | keyword | 3.72 / 57.32 | 2.59 / 58.97 |
| table | local-embeddings | hybrid | 6.43 / 70.06 | 5.24 / 67.91 |
| folder | embedding-free | keyword | 0.91 / 1.51 | 0.70 / 1.28 |
| folder | local-embeddings | semantic | 0.52 / 0.99 | 0.51 / 1.09 |
| folder | local-embeddings | keyword | 1.00 / 1.80 | 0.58 / 1.75 |
| folder | local-embeddings | hybrid | 1.53 / 5.53 | 1.47 / 8.03 |

Peak process RSS over the whole run fell from 689 MB to 420 MB, mostly the
embedding cache manifest no longer being built as one indented string.

Semantic search did not change: it is bound by the FAISS scan and the query
embedding, neither of which this pass touched. Keyword and hybrid p50
improved from the BM25 changes below.

## What was slow, and what changed

Profiling (`--profile`) showed setup dominated by work that had nothing to do
with embeddings:

- **The embedding cache manifest was written indented.** `json.dumps(...,
  indent=2)` forces Python's pure-Python JSON encoder; with millions of
  floats (10,000 records by 384 dimensions) it was the single largest cost of
  embedded setup, about 41% of profiled time. The manifest is now written
  compact, which uses the C encoder and a smaller file. Older indented
  manifests still load.
- **`iterrows()` everywhere.** Building the index, computing cache keys,
  embedding batches and inserting into the vector store each built a pandas
  Series per record. These now use column lists and `to_dict("records")`,
  which produce the same dicts.
- **FAISS inserts were one record at a time.** `VectorDB` now has
  `insert_many`, like the ChromaDB backend already had: the batch is
  validated, normalised as one matrix and added with one FAISS call. A zero
  vector or wrong dimension now leaves the index unchanged instead of half
  inserted.
- **BM25 recomputed per-posting arithmetic on every search**, sorted every
  match to return a handful, and scanned a common term's whole posting list
  to answer questions about a few hybrid candidates. The term-frequency
  factor is now precomputed at index build, top-k selection uses a heap when
  `top_k` is smaller than the match count, and candidate lookups probe the
  posting list with binary search when it is the longer side. Tokenising also
  no longer splits every token looking for separators most tokens do not have.
  Scores and ordering are unchanged; regression tests pin them.
- **`source_paths()` was quadratic** in the number of distinct files (a list
  membership test per chunk). It now keeps a set beside the ordered list.

## FAISS threads in containers

FAISS uses one OpenMP thread per visible core by default. In a container
whose CPU quota is below the visible core count, that oversubscribes: on the
machine above, semantic search over the 10,000-record table took about
56 to 66 ms at p50 with the default 4 threads and about 1.1 to 1.3 ms with
one thread. ragsearch does not set this itself, because the setting is
process-wide and belongs to the host application. If you run in a
CPU-quota-limited container, cap it in your application before building an
engine:

```python
import faiss

faiss.omp_set_num_threads(1)  # or your CPU quota, rounded down
```

## What was not changed

- No change to ranking, scores, cache keys or the manifest format beyond
  whitespace; a cache written before this pass is reused after it.
- Folder embedding-free setup is mostly file parsing, which this pass did not
  touch.
- Real local-model inference (sentence-transformers) and provider API latency
  are outside these numbers. With a hosted provider, setup time is dominated
  by embedding requests; the batch size and cache behaviour are unchanged.
