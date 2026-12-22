"""Regression tests for the performance pass (benchmarks/perf_benchmark.py).

Each test pins the behaviour a hotspot fix must preserve: identical ranking,
identical cache keys and manifest contents, and batch inserts that match
one-by-one inserts. No test asserts a duration; timings belong in the
benchmark, where they can be compared on one machine.
"""

import json

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.lexical import BM25Index, tokenize
from libs.ragsearch.vector_db import VectorDB


def test_tokenize_joined_and_plain_tokens_unchanged():
    assert tokenize("CLM-1003 water-damage a_b v0.2.0 plain") == [
        "clm-1003", "clm", "1003",
        "water-damage", "water", "damage",
        "a_b", "a", "b",
        "v0.2.0", "v0", "2", "0",
        "plain",
    ]


def test_bm25_top_k_selection_matches_full_sort_with_ties():
    # Many equal scores: the small-top_k selection path must keep the same
    # order a full sort gives, ties by document id.
    texts = ["claim payment report"] * 50 + ["claim payment report extra"] * 50
    index = BM25Index(texts)
    full = index.search("claim payment", top_k=100)
    assert index.search("claim payment", top_k=5) == full[:5]
    assert [doc_id for doc_id, _ in full[:5]] == sorted(doc_id for doc_id, _ in full[:5])


def test_bm25_scores_unchanged_by_precomputed_factors():
    index = BM25Index(
        ["water leak pipe", "water water leak", "fire smoke alarm"], max_df_ratio=None
    )
    ranked = index.search("water leak", top_k=3)
    assert [doc_id for doc_id, _ in ranked] == [1, 0]
    # Hand-computed Okapi BM25 (k1=1.5, b=0.75) for doc 0: both terms have
    # df=2 of 3, doc length equals the average length of 3.
    import math

    idf = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
    factor = 1 * 2.5 / (1 + 1.5 * 1.0)
    assert ranked[1][1] == pytest.approx(2 * idf * factor)


def test_query_evidence_and_matching_over_long_postings():
    # A term in many records, asked about a few candidates: the probing path
    # must agree with scanning.
    texts = [f"common topic{i % 7} record{i}" for i in range(200)]
    texts[3] = "common rareword record3"
    index = BM25Index(texts, max_df_ratio=None)
    wanted = [3, 4, 199]
    evidence = index.query_evidence("common rareword", wanted)
    assert evidence[3] == pytest.approx(1.0)
    assert 0.0 < evidence[4] < 1.0
    assert index.matching("rareword", wanted) == {3}
    assert index.matching("common", wanted) == {3, 4, 199}
    assert index.identifier_matches("record3", wanted) == {3}


def test_insert_many_matches_one_by_one():
    embeddings = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    metadatas = [{"id": i} for i in range(4)]
    batch = VectorDB(embedding_dim=2)
    batch.insert_many(embeddings, metadatas)
    single = VectorDB(embedding_dim=2)
    for embedding, metadata in zip(embeddings, metadatas):
        single.insert(embedding, metadata)
    assert batch.current_id == single.current_id == 4
    assert batch.metadata_store == single.metadata_store
    assert batch.search([1.0, 0.5], top_k=4) == single.search([1.0, 0.5], top_k=4)


def test_insert_many_rejects_bad_batch_without_inserting():
    db = VectorDB(embedding_dim=2)
    with pytest.raises(ValueError, match="zero vector"):
        db.insert_many([[1.0, 0.0], [0.0, 0.0]], [{"id": 0}, {"id": 1}])
    assert db.current_id == 0
    assert db.index.ntotal == 0
    with pytest.raises(ValueError, match="dimension"):
        db.insert_many([[1.0, 0.0, 0.0]], [{"id": 0}])
    with pytest.raises(ValueError, match="same length"):
        db.insert_many([[1.0, 0.0]], [])


def test_manifest_is_compact_and_old_indented_manifest_still_loads(tmp_path):
    manifest = {
        "version": 3,
        "embedding_model": "fake",
        "embedding_dim": 2,
        "chunking": "RowChunkingStrategy",
        "records": {"row::0::0": {"content_hash": "abc", "embedding": [0.5, 0.5]}},
    }
    path = tmp_path / "manifest.json"
    RagSearchEngine._save_embedding_manifest(path, manifest)
    text = path.read_text(encoding="utf-8")
    assert "\n" not in text
    assert json.loads(text) == manifest
    assert RagSearchEngine._load_embedding_manifest(path)["records"] == manifest["records"]

    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    assert RagSearchEngine._load_embedding_manifest(path)["records"] == manifest["records"]


def test_cache_keys_unchanged():
    row = pd.Series({"source_path": "a/b.txt", "parser_name": "fallback", "chunk_index": 2})
    row.name = 7
    assert RagSearchEngine._record_cache_key(row, source_ordinal=3) == "a/b.txt::fallback::3::2"
    table_row = pd.Series({"combined_text": "x"})
    table_row.name = 7
    assert RagSearchEngine._record_cache_key(table_row) == "row::7::0"


def test_index_build_preserves_rows_and_metadata_types():
    data = pd.DataFrame({
        "claim_id": ["CLM-1", "CLM-2"],
        "amount": [10, 20],
        "description": ["water leak", "fire smoke"],
    })
    engine = RagSearchEngine(
        data=data, embedding_model=None, llm_client=None, vector_db=None,
    )
    assert engine.index_data["claim_id"].tolist() == ["CLM-1", "CLM-2"]
    assert engine.index_data["amount"].tolist() == [10, 20]
    assert "CLM-1" in engine.index_data["combined_text"].iloc[0]
    results = engine.search("water leak", mode="keyword")
    assert results[0]["metadata"]["claim_id"] == "CLM-1"
    assert results[0]["metadata"]["amount"] == 10
