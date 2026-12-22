"""
Offline checks for benchmarks/retrieval_benchmark.py (#169).

The benchmark itself downloads datasets and an embedding model, so it is not run here. Its ranking,
metric, dataset-variant and table code is, with a tiny fake embedding.
"""

import importlib.util
import math
from pathlib import Path

import pytest

from libs.ragsearch.lexical import BM25Index

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "benchmarks" / "retrieval_benchmark.py"

TEXTS = [
    "REC-1 | charged twice for the yearly plan",
    "REC-2 | customer cannot log in for two days",
    "REC-3 | parcel delivered to the wrong address",
    "REC-4 | camera offline when it rains",
    "REC-5 | router reboots under load",
    "REC-6 | night vision footage is black",
]


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("retrieval_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_first_hit_and_ndcg(bench):
    assert bench.first_hit([4, 7, 9], {7: 1}) == 2
    assert bench.first_hit([4, 7, 9], {1: 1}) == 0
    assert bench.first_hit([4], {4: 0}) == 0  # a grade of 0 is not relevant

    assert bench.ndcg([7, 4], {7: 1}) == pytest.approx(1.0)
    assert bench.ndcg([4, 7], {7: 1}) == pytest.approx(1 / math.log2(3))
    assert bench.ndcg([4, 7], {}) == 0.0
    # Graded: the better record first is the ideal order.
    assert bench.ndcg([1, 2], {1: 2, 2: 1}) == pytest.approx(1.0)
    assert bench.ndcg([2, 1], {1: 2, 2: 1}) < 1.0


def test_rank_uses_the_library_fusions(bench):
    index = BM25Index(TEXTS)
    query = "customer billed two times"
    # Record 0 answers in other words; record 1 shares 'customer' and 'two'.
    dense = [(0, 0.48), (2, 0.21), (3, 0.20), (1, 0.19), (4, 0.1), (5, 0.05)]
    lexical = index.search(query, 20)

    assert bench.rank("semantic", index, query, dense, lexical, 2) == [0, 2]
    assert bench.rank("keyword", index, query, dense, lexical, 2) == [1]
    # Embedding-free search is the same BM25 ranking, with no vector index behind it.
    assert bench.rank("embedding-free", index, query, dense, lexical, 2) == [1]
    assert bench.rank("rrf", index, query, dense, lexical, 1) == [1]  # the fusion used up to 0.3.0
    assert bench.rank("hybrid", index, query, dense, lexical, 1) == [0]
    with pytest.raises(ValueError, match="unknown method"):
        bench.rank("other", index, query, dense, lexical, 1)


def test_evaluate_skips_queries_without_a_relevant_record(bench):
    index = BM25Index(TEXTS)
    dense = [[(3, 0.9), (0, 0.1)], [(0, 0.9), (3, 0.1)]]
    lexical = [index.search("camera", 20), index.search("camera", 20)]

    summary = bench.evaluate("semantic", index, ["camera", "camera"], [{3: 1}, {}], dense, lexical)

    assert summary == {
        "queries": 1,
        "hit@1": 1.0,
        "hit@3": 1.0,
        "mrr@10": 1.0,
        "ndcg@10": pytest.approx(1.0),
        "hit@1_count": 1,
        "hit@3_count": 1,
    }
    assert bench.evaluate("semantic", index, ["x"], [{}], dense[:1], lexical[:1])["queries"] == 0


def test_identifier_variant_builds_records_and_questions(bench):
    texts = [f"text {number}" for number in range(12)]

    records, bare, relevant = bench.identifier_variant(texts, in_sentence=False)
    _, sentences, _ = bench.identifier_variant(texts, in_sentence=True)

    assert records[0] == "REC-10000 | text 0" and records[1].startswith("REC-10007 | ")
    assert bare[:2] == ["REC-10000", "REC-10007"]
    assert relevant[:2] == [{0: 1}, {1: 1}]
    assert sentences[0] == "What does REC-10000 say?" and "REC-10007" in sentences[1]
    assert len(set(records)) == len(records)


def test_cookbook_dataset_loads_from_the_repository(bench):
    texts, queries, relevant = bench.load_dataset("cookbook", Path("unused"))

    assert len(texts) == 24 and len(queries) == 10
    assert all(len(wanted) == 1 for wanted in relevant)
    assert texts[0].startswith("ticket_id: TCK-2001 | ")


def test_rankings_and_table_with_a_fake_embedding(bench):
    def encode(batch):
        # One dimension per topic word, plus a bias: enough to rank by shared topic.
        return [[0.1] + [float(word in text.lower()) for word in ("camera", "router", "night")] for text in batch]

    queries = ["camera", "REC-5"]
    index, dense, lexical = bench.rankings(TEXTS, queries, encode, bench.candidate_depth(10))

    assert dense[0][0][0] == 3 and len(dense[0]) == len(TEXTS)
    assert [doc for doc, _ in lexical[1]] == [4]
    results = [
        {
            "dataset": "tiny",
            "records": len(TEXTS),
            "queries": 2,
            "methods": {m: bench.evaluate(m, index, queries, [{3: 1}, {4: 1}], dense, lexical) for m in bench.METHODS},
        }
    ]
    assert results[0]["methods"]["hybrid"]["hit@1"] == 1.0
    assert results[0]["methods"]["semantic"]["hit@1"] == 0.5  # the identifier means nothing to the embedding

    table = bench.format_table(results)
    assert "| Dataset | Records | Queries | semantic | keyword | embedding-free | rrf | hybrid |" in table
    assert "| tiny | 6 | 2 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |" in table
    # Keyword and embedding-free agree everywhere, because they are one ranking.
    assert results[0]["methods"]["keyword"] == results[0]["methods"]["embedding-free"]
    assert results[0]["methods"]["hybrid"]["mrr@10"] == 1.0
    assert results[0]["methods"]["semantic"]["hit@1_count"] == 1
    assert "Mean" not in table  # one dataset: no mean row


def test_candidate_depth_follows_the_engine(bench):
    assert bench.candidate_depth(5) == 20
    assert bench.candidate_depth(10) == 40
