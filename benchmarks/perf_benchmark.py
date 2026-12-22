"""
Performance benchmark: setup time, search latency and memory on a larger synthetic corpus.

Two corpora, generated deterministically (seed 42) into a temporary directory:

- a table of 10,000 records (CSV: identifier, title, description, category, status, amount);
- a folder of 500 documents (about 600 words each, so chunking gives roughly 2,500 chunks).

Two configurations per corpus:

- ``embedding-free``: ``setup(path, llm_provider=None, embedding_provider=None)``, keyword
  search only. This is the no-key path and needs nothing beyond the base install.
- ``local-embeddings``: the full ``setup()`` path with a deterministic local hash embedder
  (bag of words hashed into 384 dimensions) standing in for a local model such as
  sentence-transformers. It measures ragsearch's own overhead (chunking, cache manifest,
  FAISS inserts, BM25, fusion) and excludes model inference, which dominates a real local
  model's setup time and is not ragsearch code. Semantic and hybrid numbers from this
  configuration are therefore a floor for latency, not a prediction for a real model.
  Pass ``--sentence-transformers`` to use the real provider instead when it is installed;
  that run includes model load and inference.

    python benchmarks/perf_benchmark.py
    python benchmarks/perf_benchmark.py --runs 3 --repeats 20 --json results.json
    python benchmarks/perf_benchmark.py --profile          # cProfile of one setup + searches
    python benchmarks/perf_benchmark.py --sentence-transformers

Search latency is per call over a fixed query set (identifier lookups, common terms, topic
terms), after a warmup pass. Setup time is the median of ``--runs`` cold setups (a fresh
embedding cache each time), plus one warm-cache setup for the embedded configuration.
FAISS uses one OpenMP thread per visible core by default. In a container with a CPU
quota below the visible core count that oversubscribes and semantic search gets slower,
not faster; ``--faiss-threads 1`` shows the difference. ragsearch does not set this
itself, because the setting is process-wide and belongs to the host application.

Memory is the process peak RSS (``ru_maxrss``) after setup; it is a whole-process peak, so
compare configurations within one run with care and prefer one configuration per process
(``--only``) for memory comparisons.

Numbers are machine dependent. Compare before and after a change on the same machine,
same corpus (the generator is seeded) and same flags; see docs/performance.md.
"""

import argparse
import csv
import cProfile
import io
import json
import pstats
import random
import resource
import statistics
import sys
import tempfile
import time
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "libs"))

TOPICS = {
    "water damage": "leak pipe burst flooding ceiling plumbing drain valve moisture repair plumber".split(),
    "fire claim": "smoke flame kitchen electrical wiring alarm extinguisher soot burn inspection".split(),
    "vehicle": "collision bumper windshield tyre engine brake garage towing accident driver".split(),
    "travel": "flight hotel baggage passport delay cancellation itinerary airport luggage refund".split(),
    "health": "hospital surgery clinic prescription diagnosis treatment recovery therapy doctor".split(),
    "property": "roof window door lock fence garden burglary vandalism storm gutter".split(),
    "liability": "injury witness statement negligence settlement court lawyer compensation incident".split(),
    "equipment": "laptop screen battery charger warranty replacement repair technician serial".split(),
}
COMMON = "claim customer policy report status review document payment amount date office".split()
STATUSES = ["open", "pending", "approved", "rejected", "closed"]
QUERIES = [
    "CLM-04242",
    "What is the status of CLM-07777?",
    "water damage leak pipe repair",
    "claim customer policy payment",
    "hospital surgery treatment recovery",
    "flight baggage delay refund",
    "roof storm gutter repair",
    "laptop battery warranty replacement",
    "collision windshield towing",
    "smoke kitchen electrical inspection",
]


def _sentences(rng, topic_words, count):
    words = []
    for _ in range(count):
        length = rng.randint(8, 14)
        sentence = [
            rng.choice(topic_words) if rng.random() < 0.65 else rng.choice(COMMON)
            for _ in range(length)
        ]
        words.extend(sentence)
    return " ".join(words)


def write_table(path, records=10_000):
    rng = random.Random(42)
    topics = sorted(TOPICS)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["claim_id", "title", "description", "category", "status", "amount"])
        for i in range(records):
            topic = topics[i % len(topics)]
            writer.writerow([
                f"CLM-{i:05d}",
                f"{topic} report {i}",
                _sentences(rng, TOPICS[topic], 4),
                topic,
                STATUSES[i % len(STATUSES)],
                round(rng.uniform(50, 20000), 2),
            ])


def write_folder(folder, documents=500):
    rng = random.Random(42)
    topics = sorted(TOPICS)
    folder.mkdir(parents=True)
    for i in range(documents):
        topic = topics[i % len(topics)]
        text = f"Document {i} about {topic}. " + _sentences(rng, TOPICS[topic], 55)
        (folder / f"doc-{i:04d}.txt").write_text(text, encoding="utf-8")


class HashEmbedder:
    """Deterministic local stand-in for an embedding model: hashed bag of words, dim 384."""

    model_name = "hash-embedder-384"

    def embed(self, texts):
        import numpy as np

        from ragsearch.embedding_models import EmbeddingResponse

        vectors = []
        for text in texts:
            vector = np.zeros(384, dtype=np.float64)
            for token in str(text).lower().split():
                vector[zlib.crc32(token.encode("utf-8")) % 384] += 1.0
            norm = np.linalg.norm(vector) or 1.0
            vectors.append((vector / norm).tolist())
        return EmbeddingResponse(embeddings=vectors)


def build_engine(path, configuration, embeddings_dir, use_sentence_transformers=False):
    from ragsearch import setup

    if configuration == "embedding-free":
        return setup(path, llm_provider=None, embedding_provider=None)
    if use_sentence_transformers:
        return setup(
            path,
            llm_provider=None,
            embedding_provider="sentence_transformers",
            embeddings_dir=str(embeddings_dir),
        )
    # Full setup() path, with the local stand-in injected where setup builds the provider.
    import importlib

    setup_module = importlib.import_module("ragsearch.setup")

    original = setup_module.create_embedding_model
    setup_module.create_embedding_model = lambda **kwargs: HashEmbedder()
    try:
        return setup(
            path,
            llm_provider=None,
            embedding_provider="sentence_transformers",
            embeddings_dir=str(embeddings_dir),
        )
    finally:
        setup_module.create_embedding_model = original


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def peak_rss_mb():
    # ru_maxrss is kilobytes on Linux, bytes on macOS.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def benchmark(path, corpus, configuration, runs, repeats, use_sentence_transformers):
    modes = ["keyword"] if configuration == "embedding-free" else ["semantic", "keyword", "hybrid"]
    setup_times = []
    engine = None
    with tempfile.TemporaryDirectory() as tmp:
        for run in range(runs):
            started = time.perf_counter()
            engine = build_engine(
                path, configuration, Path(tmp) / f"emb-{run}", use_sentence_transformers
            )
            setup_times.append(time.perf_counter() - started)
        warm_setup = None
        if configuration != "embedding-free":
            started = time.perf_counter()
            engine = build_engine(
                path, configuration, Path(tmp) / f"emb-{runs - 1}", use_sentence_transformers
            )
            warm_setup = time.perf_counter() - started
        result = {
            "corpus": corpus,
            "configuration": configuration,
            "indexed_records": int(len(engine.index_data)),
            "setup_s_median": statistics.median(setup_times),
            "setup_s_runs": setup_times,
            "warm_cache_setup_s": warm_setup,
            "peak_rss_mb": peak_rss_mb(),
            "search": {},
        }
        for mode in modes:
            for query in QUERIES:  # warmup
                engine.search(query, top_k=5, mode=mode)
            latencies_ms = []
            for _ in range(repeats):
                for query in QUERIES:
                    started = time.perf_counter()
                    engine.search(query, top_k=5, mode=mode)
                    latencies_ms.append((time.perf_counter() - started) * 1000)
            result["search"][mode] = {
                "p50_ms": percentile(latencies_ms, 0.50),
                "p95_ms": percentile(latencies_ms, 0.95),
                "calls": len(latencies_ms),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="cold setups per configuration")
    parser.add_argument("--repeats", type=int, default=20, help="passes over the query set")
    parser.add_argument("--only", choices=["table", "folder", "embedding-free", "local-embeddings"])
    parser.add_argument("--faiss-threads", type=int,
                        help="cap FAISS OpenMP threads (try 1 in a CPU-quota container, "
                             "where FAISS sees every host core and oversubscribes)")
    parser.add_argument("--sentence-transformers", action="store_true",
                        help="use the real sentence-transformers provider (must be installed)")
    parser.add_argument("--profile", action="store_true", help="cProfile one setup plus searches")
    parser.add_argument("--json", help="write results as JSON to this path")
    args = parser.parse_args()
    if args.faiss_threads:
        import faiss

        faiss.omp_set_num_threads(args.faiss_threads)

    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "claims.csv"
        folder = Path(tmp) / "docs"
        write_table(table)
        write_folder(folder)
        corpora = [("table-10k", table), ("folder-500", folder)]
        configurations = ["embedding-free", "local-embeddings"]
        if args.only in ("table", "folder"):
            corpora = [c for c in corpora if c[0].startswith(args.only)]
        if args.only in configurations:
            configurations = [args.only]

        if args.profile:
            profiler = cProfile.Profile()
            profiler.enable()
            for corpus, path in corpora:
                for configuration in configurations:
                    benchmark(path, corpus, configuration, 1, 5, args.sentence_transformers)
            profiler.disable()
            pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative").print_stats(30)
            return

        results = [
            benchmark(path, corpus, configuration, args.runs, args.repeats,
                      args.sentence_transformers)
            for corpus, path in corpora
            for configuration in configurations
        ]

    print(f"{'corpus':<12} {'config':<18} {'records':>8} {'setup s':>8} {'warm s':>8} "
          f"{'RSS MB':>8}  search p50/p95 ms")
    for result in results:
        warm = f"{result['warm_cache_setup_s']:.2f}" if result["warm_cache_setup_s"] else "-"
        search = "  ".join(
            f"{mode} {values['p50_ms']:.2f}/{values['p95_ms']:.2f}"
            for mode, values in result["search"].items()
        )
        print(f"{result['corpus']:<12} {result['configuration']:<18} "
              f"{result['indexed_records']:>8} {result['setup_s_median']:>8.2f} {warm:>8} "
              f"{result['peak_rss_mb']:>8.0f}  {search}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
