"""
Retrieval benchmark for the search modes (#169): semantic, keyword, and two ways of fusing them.

It measures ragsearch's own ranking code (``BM25Index``, ``evidence_weighted_fusion``,
``reciprocal_rank_fusion``) on public BEIR datasets and on the cookbook's support tickets, with a
local sentence-transformers model. It is not part of the test suite: it downloads data and a model.

    pip install sentence-transformers
    python benchmarks/retrieval_benchmark.py                        # the default datasets
    python benchmarks/retrieval_benchmark.py --datasets cookbook scifact scifact+ids scifact+idsent
    python benchmarks/retrieval_benchmark.py --model BAAI/bge-small-en-v1.5 --json results.json

Datasets:

- a BEIR name (``scifact``, ``nfcorpus``, ``scidocs``, ``fiqa``, ``arguana``, ``trec-covid``, ...):
  the corpus and the test queries, downloaded once into the cache directory;
- ``<name>+ids``: the first 5,000 records of that corpus, each starting with an identifier
  (``REC-10007 | ...``), and 300 questions that are a bare identifier;
- ``<name>+idsent``: the same, with the identifier inside a sentence ("What is the status of ...?");
- ``cookbook``: ``samples/cookbook`` of this repository.

Methods: ``semantic`` and ``keyword`` are the two rankings; ``embedding-free`` is the keyword
ranking an engine built with no embedding model returns, which is the same BM25 ranking, so its
numbers equal ``keyword`` by construction and the difference is operational (no model, no key, no
download; see benchmarks/first_run_benchmark.py); ``rrf`` is reciprocal rank fusion with k=60,
which hybrid mode used up to 0.3.0; ``hybrid`` is the fusion hybrid mode uses now. The candidates
are the top ``max(4 * top_k, 20)`` of each ranking, as in the engine.

Metrics: the share of queries whose first result is relevant (``hit@1``) or that have a relevant
result in the top 3 (``hit@3``), for a ``top_k=5`` search; mean reciprocal rank and nDCG at 10
(``mrr@10``, ``ndcg@10``) for a ``top_k=10`` search. The JSON output also carries the raw
``hit@1`` and ``hit@3`` counts, so a rate can always be checked against its denominator.

The numbers depend on the embedding model, and a difference of a few thousandths between two
methods on a few hundred queries is noise. See docs/adr/ADR-0013-hybrid-search.md.
"""

import argparse
import csv
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DEFAULT_DATASETS = ("cookbook", "scifact+ids", "scifact+idsent", "scifact", "nfcorpus")
METHODS = ("semantic", "keyword", "embedding-free", "rrf", "hybrid")
ID_VARIANT_RECORDS = 5000
ID_VARIANT_QUERIES = 300
ID_TEMPLATES = (
    "What does {} say?",
    "Show me the record {}",
    "What is the status of {}?",
    "summarise {} for me",
    "Can you find {} and tell me the details",
    "{} details please",
)

Ranking = List[Tuple[int, float]]


def candidate_depth(top_k: int) -> int:
    """How many candidates of each ranking are fused: the engine's rule."""
    from ragsearch.engine import HYBRID_CANDIDATE_MULTIPLIER, HYBRID_MIN_CANDIDATES

    return max(int(top_k) * HYBRID_CANDIDATE_MULTIPLIER, HYBRID_MIN_CANDIDATES)


def rank(method: str, index, query: str, dense: Ranking, lexical: Ranking, top_k: int) -> List[int]:
    """The ``top_k`` record ids that ``method`` returns, from the full semantic and keyword rankings."""
    from ragsearch.lexical import evidence_weighted_fusion, reciprocal_rank_fusion

    if method == "semantic":
        return [doc for doc, _ in dense[:top_k]]
    if method in ("keyword", "embedding-free"):
        # An embedding-free engine has no vector index; its search is this BM25 ranking.
        return [doc for doc, _ in lexical[:top_k]]
    depth = candidate_depth(top_k)
    dense, keyword_ids = dense[:depth], [doc for doc, _ in lexical[:depth]]
    if method == "rrf":
        fused = reciprocal_rank_fusion([keyword_ids, [doc for doc, _ in dense]])
    elif method == "hybrid":
        fused = evidence_weighted_fusion(
            keyword_ids, dense, index.query_evidence(query, keyword_ids), index.identifier_matches(query, keyword_ids)
        )
    else:
        raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")
    return [doc for doc, _ in fused[:top_k]]


def first_hit(ranked: Sequence[int], relevant: Dict[int, int]) -> int:
    """The 1-based rank of the first relevant record in ``ranked``, or 0 when there is none."""
    return next((position for position, doc in enumerate(ranked, start=1) if relevant.get(doc, 0) > 0), 0)


def ndcg(ranked: Sequence[int], relevant: Dict[int, int], k: int = 10) -> float:
    """Normalised discounted cumulative gain at ``k``, with gain ``2 ** grade - 1``."""
    gain = sum((2 ** relevant.get(doc, 0) - 1) / math.log2(position + 2) for position, doc in enumerate(ranked[:k]))
    grades = sorted((grade for grade in relevant.values() if grade > 0), reverse=True)[:k]
    ideal = sum((2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(grades))
    return gain / ideal if ideal else 0.0


def evaluate(method: str, index, queries: Sequence[str], relevant: Sequence[Dict[int, int]], dense, lexical) -> Dict[str, float]:
    """Mean ``hit@1``, ``hit@3``, ``mrr@10`` and ``ndcg@10`` over the queries that have a relevant record.

    ``hit@1_count`` and ``hit@3_count`` are the raw numerators behind the rates.
    """
    hit1 = hit3 = 0
    reciprocal = total = 0.0
    count = 0
    for query, wanted, dense_ranking, lexical_ranking in zip(queries, relevant, dense, lexical):
        if not any(grade > 0 for grade in wanted.values()):
            continue
        count += 1
        first = first_hit(rank(method, index, query, dense_ranking, lexical_ranking, 5), wanted)
        hit1 += first == 1
        hit3 += 1 <= first <= 3
        first10 = first_hit(rank(method, index, query, dense_ranking, lexical_ranking, 10), wanted)
        reciprocal += 1.0 / first10 if first10 else 0.0
        total += ndcg(rank(method, index, query, dense_ranking, lexical_ranking, 10), wanted)
    if not count:
        return {"queries": 0, "hit@1": 0.0, "hit@3": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0,
                "hit@1_count": 0, "hit@3_count": 0}
    return {"queries": count, "hit@1": hit1 / count, "hit@3": hit3 / count,
            "mrr@10": reciprocal / count, "ndcg@10": total / count,
            "hit@1_count": hit1, "hit@3_count": hit3}


# --- Data ---------------------------------------------------------------------------------------------


def _download(name: str, cache_dir: Path) -> Path:
    folder = cache_dir / name
    if (folder / "corpus.jsonl").exists():
        return folder
    print(f"downloading {name} ...", file=sys.stderr)
    request = urllib.request.Request(BEIR_URL.format(name=name), headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = response.read()
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            base = member.rsplit("/", 1)[-1]
            if base in ("corpus.jsonl", "queries.jsonl", "test.tsv"):
                (folder / base).write_bytes(archive.read(member))
    return folder


def _load_beir(name: str, cache_dir: Path):
    folder = _download(name, cache_dir)
    doc_ids, texts = [], []
    with (folder / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            texts.append((str(row.get("title") or "") + " " + str(row.get("text") or "")).strip())
    query_texts = {}
    with (folder / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query_texts[str(row["_id"])] = str(row["text"])
    position = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    judged: Dict[str, Dict[int, int]] = {}
    with (folder / "test.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0 and row["corpus-id"] in position and row["query-id"] in query_texts:
                judged.setdefault(row["query-id"], {})[position[row["corpus-id"]]] = int(row["score"])
    return texts, [query_texts[query_id] for query_id in judged], list(judged.values())


def identifier_variant(texts: Sequence[str], in_sentence: bool):
    """A table-like variant: records that start with an identifier, and questions that name one."""
    texts = list(texts[:ID_VARIANT_RECORDS])
    labels = [f"REC-{10000 + index * 7}" for index in range(len(texts))]
    records = [f"{label} | {text}" for label, text in zip(labels, texts)]
    step = max(len(records) // ID_VARIANT_QUERIES, 1)
    chosen = list(range(0, len(records), step))[:ID_VARIANT_QUERIES]
    if in_sentence:
        queries = [ID_TEMPLATES[number % len(ID_TEMPLATES)].format(labels[index]) for number, index in enumerate(chosen)]
    else:
        queries = [labels[index] for index in chosen]
    return records, queries, [{index: 1} for index in chosen]


def load_cookbook():
    folder = REPO_ROOT / "samples" / "cookbook"
    with (folder / "support_tickets.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    texts = [" | ".join(f"{key}: {value}" for key, value in row.items()) for row in rows]
    ticket = {row["ticket_id"]: index for index, row in enumerate(rows)}
    cases = json.loads((folder / "eval_cases.json").read_text(encoding="utf-8"))
    return texts, [case["query"] for case in cases], [{ticket[case["expected_text"]]: 1} for case in cases]


def load_dataset(name: str, cache_dir: Path):
    if name == "cookbook":
        return load_cookbook()
    for suffix, in_sentence in (("+idsent", True), ("+ids", False)):
        if name.endswith(suffix):
            texts, _, _ = _load_beir(name[: -len(suffix)], cache_dir)
            return identifier_variant(texts, in_sentence)
    return _load_beir(name, cache_dir)


# --- Rankings -----------------------------------------------------------------------------------------


def rankings(texts: Sequence[str], queries: Sequence[str], encode: Callable, depth: int):
    """The keyword index, and for every query its top ``depth`` semantic and keyword rankings."""
    import numpy as np

    from ragsearch.lexical import BM25Index

    documents = np.asarray(encode(list(texts)), dtype="float32")
    questions = np.asarray(encode(list(queries)), dtype="float32")
    depth = min(depth, len(texts))
    dense = []
    for start in range(0, len(queries), 64):
        scores = questions[start : start + 64] @ documents.T
        for row in scores:
            top = np.argpartition(-row, depth - 1)[:depth] if depth < len(row) else np.arange(len(row))
            order = top[np.argsort(-row[top], kind="stable")]
            dense.append([(int(position), float(row[position])) for position in order])
    index = BM25Index(texts)
    lexical = [[(int(doc), float(score)) for doc, score in index.search(query, depth)] for query in queries]
    return index, dense, lexical


def run(datasets: Sequence[str], model_name: str, cache_dir: Path) -> List[dict]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(batch):
        return model.encode(batch, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

    results = []
    for name in datasets:
        texts, queries, relevant = load_dataset(name, cache_dir)
        index, dense, lexical = rankings(texts, queries, encode, candidate_depth(10))
        row = {"dataset": name, "records": len(texts), "model": model_name, "methods": {}}
        for method in METHODS:
            row["methods"][method] = evaluate(method, index, queries, relevant, dense, lexical)
        row["queries"] = row["methods"]["semantic"]["queries"]
        results.append(row)
        print(f"{name}: {len(texts)} records, {row['queries']} queries", file=sys.stderr)
    return results


def format_table(results: Sequence[dict]) -> str:
    lines = []
    for metric in ("hit@1", "hit@3", "mrr@10", "ndcg@10"):
        lines.append(f"\n{metric}\n")
        lines.append("| Dataset | Records | Queries | " + " | ".join(METHODS) + " |")
        lines.append("| --- | --- | --- | " + " | ".join("---" for _ in METHODS) + " |")
        for row in results:
            cells = " | ".join(f"{row['methods'][method][metric]:.3f}" for method in METHODS)
            lines.append(f"| {row['dataset']} | {row['records']:,} | {row['queries']:,} | {cells} |")
        if len(results) > 1:
            means = " | ".join(
                f"{sum(row['methods'][method][metric] for row in results) / len(results):.3f}" for method in METHODS
            )
            lines.append(f"| Mean | | | {means} |")
    return "\n".join(lines).lstrip("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ragsearch's search modes on public datasets.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), help="see the module docstring")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="a sentence-transformers model name")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / ".benchmarks" / "retrieval"), help="where datasets are kept")
    parser.add_argument("--json", dest="json_path", help="also write the results to this file as JSON")
    args = parser.parse_args(argv)

    results = run(args.datasets, args.model, Path(args.cache_dir))
    print(f"Model: {args.model}\n")
    print(format_table(results))
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
