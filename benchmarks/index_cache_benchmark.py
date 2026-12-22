"""
Cold versus warm setup() with the persistent index cache (ADR-0017).

Generates a folder of documents (200 Markdown files of about 1,000 words by
default, 1,800 chunk records), then measures, as medians:

- cold setup() with no cache (today's restart cost),
- cold setup() with cache_dir (build plus save),
- warm setup() with cache_dir (a cache hit),

for an embedding-free engine and for an embedded engine with a deterministic
384-dimension fake embedding model (local-model sized vectors; provider
latency and model loading are excluded, so an embedded cold start with a real
provider is slower and the warm gain larger). The embedded cold no-cache
measurement reuses the embedding manifest, as a restart today does: it still
parses, chunks, tokenizes and rebuilds the vector index, it just does not
re-embed. The embedded cold with-cache measurement starts from an empty cache
directory each repetition, so it includes embedding and writing both the
manifest and the index cache.

    python benchmarks/index_cache_benchmark.py
    python benchmarks/index_cache_benchmark.py --docs 200 --reps 5 --json results.json

Timings are setup() only, in one process, on the machine that runs it. Treat
the ratios as the result, not the absolute seconds.
"""

import argparse
import hashlib
import importlib
import json
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT))

WORDS = (
    "contract termination notice clause payment invoice delivery warranty liability "
    "harbour ferry ticket refund weather crossing office dawn schedule cargo customs "
    "coffee filter ceramic vinyl record camera lens aperture shutter exposure"
).split()


def generate_docs(folder: Path, count: int) -> int:
    random.seed(7)
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        paragraphs = [
            " ".join(random.choice(WORDS) for _ in range(100)) + f" marker{index} section{section}."
            for section in range(10)
        ]
        (folder / f"doc{index:03d}.md").write_text(
            f"# Document {index}\n\n" + "\n\n".join(paragraphs), encoding="utf-8"
        )
    return sum(path.stat().st_size for path in folder.iterdir())


class Fake384EmbeddingModel:
    """Deterministic 384-dimension vectors from a hash; no provider, no latency."""

    model_name = "fake-384"

    def embed(self, texts):
        class Response:
            pass

        response = Response()
        vectors = []
        for text in texts:
            digest = hashlib.sha256(str(text).encode("utf-8")).digest()
            vectors.append([digest[i % 32] / 255.0 + 0.01 for i in range(384)])
        response.embeddings = vectors
        return response


def timed(function, reps: int):
    times = []
    result = None
    for _ in range(reps):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return statistics.median(times), [round(value, 3) for value in times], result


def measure(setup, docs: Path, cache: Path, reps: int, **setup_kwargs) -> dict:
    cold_median, cold_runs, engine = timed(lambda: setup(docs, **setup_kwargs), reps)
    records = len(engine.index_data)

    def cold_with_cache():
        shutil.rmtree(cache, ignore_errors=True)
        return setup(docs, cache_dir=cache, **setup_kwargs)

    save_median, save_runs, _ = timed(cold_with_cache, reps)
    cache_files = {path.name: path.stat().st_size for path in sorted(cache.iterdir())}
    warm_median, warm_runs, engine = timed(lambda: setup(docs, cache_dir=cache, **setup_kwargs), reps)
    assert engine.ingestion_diagnostics["index_cache"]["hit"], "the warm run must be a cache hit"
    return {
        "records": records,
        "cold_no_cache_s": round(cold_median, 3),
        "cold_no_cache_runs_s": cold_runs,
        "cold_with_cache_s": round(save_median, 3),
        "cold_with_cache_runs_s": save_runs,
        "warm_hit_s": round(warm_median, 3),
        "warm_hit_runs_s": warm_runs,
        "warm_speedup_vs_cold_no_cache": round(cold_median / warm_median, 1),
        "cache_files_bytes": cache_files,
        "cache_total_bytes": sum(cache_files.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=200, help="documents to generate (default 200)")
    parser.add_argument("--reps", type=int, default=5, help="repetitions per measurement (default 5)")
    parser.add_argument("--json", help="also write the results as JSON to this path")
    args = parser.parse_args()

    setup_module = importlib.import_module("ragsearch.setup")
    results = {"docs": args.docs, "reps": args.reps}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        docs = root / "docs"
        results["source_bytes"] = generate_docs(docs, args.docs)
        results["embedding_free"] = measure(
            setup_module.setup, docs, root / "cache-free", args.reps,
            llm_provider=None, embedding_provider=None,
        )
        setup_module.create_embedding_model = lambda **kwargs: Fake384EmbeddingModel()
        results["embedded_fake_384"] = measure(
            setup_module.setup, docs, root / "cache-embedded", args.reps,
            llm_provider=None, embedding_provider="ollama",
            embeddings_dir=str(root / "embeddings"),
        )
    for name in ("embedding_free", "embedded_fake_384"):
        result = results[name]
        print(
            f"{name}: {result['records']} records, cold {result['cold_no_cache_s']}s, "
            f"cold with cache {result['cold_with_cache_s']}s, warm hit {result['warm_hit_s']}s "
            f"({result['warm_speedup_vs_cold_no_cache']}x), "
            f"cache {result['cache_total_bytes'] / 1e6:.1f} MB"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
