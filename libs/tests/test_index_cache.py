"""
Tests for the persistent index cache (ADR-0017): setup(..., cache_dir=...).

A cold setup() saves the built index; a warm setup() over unchanged sources
reloads it without parsing or embedding, and search results are identical.
Changed sources, changed indexing configuration and corrupt entries are
misses with named reasons that rebuild, never stale results and never errors.
Everything runs offline; the embedded tests use a counting fake model.
"""

import importlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch import mcp_server
from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.lexical import BM25Index
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import KeywordEmbeddingModel

ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

FERRY = "The harbour ferry is refunded when weather cancels the crossing. "
COFFEE = "Coffee filters and ceramic cups for the morning brew. "


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "contracts"
    folder.mkdir()
    (folder / "ferry.md").write_text("# Ferry\n\n" + FERRY * 20, encoding="utf-8")
    (folder / "coffee.md").write_text("# Coffee\n\n" + COFFEE * 20, encoding="utf-8")
    return folder


def _free(path, cache, **kwargs):
    kwargs.setdefault("llm_provider", None)
    kwargs.setdefault("embedding_provider", None)
    return setup(path, cache_dir=cache, **kwargs)


def _cache_diag(engine):
    return engine.ingestion_diagnostics["index_cache"]


def _result_keys(results):
    return [
        (
            result["citation"]["record_id"],
            result["citation"]["source_path"],
            result["citation"]["excerpt"],
            round(result.get("keyword_score", 0.0), 9),
            round(result.get("similarity", 0.0), 6),
            round(result.get("fusion_score", 0.0), 9),
        )
        for result in results
    ]


def _touch(path, seconds=10):
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + seconds * 1_000_000_000))


# --- Round trip ---------------------------------------------------------------------------------


def test_embedding_free_folder_round_trip(docs, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cold = _free(docs, cache)
    assert _cache_diag(cold)["hit"] is False
    assert _cache_diag(cold)["saved"] is True
    assert Path(_cache_diag(cold)["path"]).is_file()
    cold_results = _result_keys(cold.search("ferry refunded weather", top_k=4))
    cold_grep = cold.as_tools().call("grep", {"pattern": "harbour ferry"})

    # A warm setup must not parse anything: make parsing explode and it still works.
    def refuse(*args, **kwargs):
        raise AssertionError("a cache hit must not parse")

    monkeypatch.setattr(ragsearch_setup_module, "_load_document_collection", refuse)
    monkeypatch.setattr(ragsearch_setup_module, "_load_unstructured_data", refuse)

    warm = _free(docs, cache)
    assert _cache_diag(warm)["hit"] is True
    assert _cache_diag(warm)["reason"] == ""
    assert _cache_diag(warm)["records"] == len(cold.index_data)
    assert _result_keys(warm.search("ferry refunded weather", top_k=4)) == cold_results
    assert warm.as_tools().call("grep", {"pattern": "harbour ferry"}) == cold_grep
    assert warm.source_paths() == cold.source_paths()
    assert warm.ingestion_diagnostics["files"] == cold.ingestion_diagnostics["files"]
    assert warm.indexing_diagnostics["reused_records"] == len(cold.index_data)


def test_single_document_and_list_round_trip(docs, tmp_path):
    cache = tmp_path / "cache"
    one = _free(docs / "ferry.md", cache)
    assert _cache_diag(_free(docs / "ferry.md", cache))["hit"] is True
    listed = [docs / "ferry.md", docs / "coffee.md"]
    first = _free(listed, cache)
    second = _free(listed, cache)
    assert _cache_diag(second)["hit"] is True
    assert _result_keys(second.search("coffee filters", top_k=3)) == _result_keys(
        first.search("coffee filters", top_k=3)
    )
    # The single file, the list and the folder are separate entries in one cache directory.
    _free(docs, cache)
    entries = sorted(path.name for path in cache.glob("*.json"))
    assert len(entries) == 3, entries
    assert len(one.index_data) > 0


def test_structured_csv_round_trip_keeps_types_and_sql(tmp_path):
    claims = tmp_path / "claims.csv"
    claims.write_text(
        "claim_id,amount,status,description\n"
        "CLM-1001,1200.50,approved,Rear-end collision bumper damage\n"
        "CLM-1002,300.00,denied,Windshield cracked by road debris\n"
        "CLM-1003,,open,Burst pipe flooded the kitchen\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache"
    cold = _free(claims, cache)
    warm = _free(claims, cache)
    assert _cache_diag(warm)["hit"] is True
    assert list(warm.data.dtypes) == list(cold.data.dtypes)
    assert warm.data["amount"].tolist()[:2] == [1200.50, 300.00]
    assert pd.isna(warm.data["amount"].tolist()[2])
    assert _result_keys(warm.search("windshield cracked", top_k=2)) == _result_keys(
        cold.search("windshield cracked", top_k=2)
    )
    pytest.importorskip("duckdb", reason="the sql extra is not installed")
    toolkit = warm.as_tools(include_sql=True)
    result = toolkit.call(
        "query_table", {"sql": "SELECT status, count(*) AS n FROM data GROUP BY status ORDER BY status"}
    )
    assert "error" not in result, result


def test_cache_inside_the_indexed_folder(docs):
    cache = docs / ".ragsearch-cache"
    cold = _free(docs, cache)
    warm = _free(docs, cache)
    assert _cache_diag(warm)["hit"] is True
    # The cache files never enter the index or its diagnostics.
    assert warm.source_paths() == ["coffee.md", "ferry.md"]
    assert all(".ragsearch-cache" not in item["source_path"] for item in warm.ingestion_diagnostics["files"])
    assert len(warm.index_data) == len(cold.index_data)


def test_cache_dir_must_not_be_the_indexed_folder(docs):
    with pytest.raises(ValueError, match="must not be the folder being indexed"):
        _free(docs, docs)


def test_no_cache_dir_changes_nothing(docs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = setup(docs, llm_provider=None, embedding_provider=None)
    assert "index_cache" not in engine.ingestion_diagnostics
    assert engine.index_cache_diagnostics is None
    assert not (tmp_path / "embeddings").exists()


def test_serving_options_do_not_invalidate(docs, tmp_path):
    cache = tmp_path / "cache"
    _free(docs, cache)
    # search_mode and whole_document_context change serving, not the index.
    warm = _free(docs, cache, search_mode="keyword", whole_document_context=False)
    assert _cache_diag(warm)["hit"] is True


# --- Invalidation --------------------------------------------------------------------------------


def test_changed_source_file_rebuilds(docs, tmp_path):
    cache = tmp_path / "cache"
    _free(docs, cache)
    ferry = docs / "ferry.md"
    ferry.write_text("# Ferry\n\nThe lighthouse keeper rows to the island at dawn. " * 20, encoding="utf-8")
    _touch(ferry)
    rebuilt = _free(docs, cache)
    assert _cache_diag(rebuilt)["hit"] is False
    assert "source files changed" in _cache_diag(rebuilt)["reason"]
    assert rebuilt.search("lighthouse keeper", top_k=1)
    assert not rebuilt.search("refunded crossing", top_k=4)
    assert _cache_diag(_free(docs, cache))["hit"] is True


def test_added_and_removed_files_rebuild(docs, tmp_path):
    cache = tmp_path / "cache"
    _free(docs, cache)
    (docs / "extra.md").write_text("# Extra\n\nVinyl records and cassette tapes. " * 20, encoding="utf-8")
    added = _free(docs, cache)
    assert _cache_diag(added)["hit"] is False
    assert "extra.md" in added.source_paths()
    (docs / "extra.md").unlink()
    removed = _free(docs, cache)
    assert _cache_diag(removed)["hit"] is False
    assert "extra.md" not in removed.source_paths()


def test_touched_file_rebuilds_even_with_the_same_content(docs, tmp_path):
    # The fingerprint is size and modification time, so a touch is a rebuild.
    # That is the safe direction: it can rebuild needlessly, never serve stale.
    cache = tmp_path / "cache"
    _free(docs, cache)
    _touch(docs / "ferry.md")
    assert _cache_diag(_free(docs, cache))["hit"] is False


def test_an_edit_preserving_size_and_mtime_is_not_detected(docs, tmp_path):
    # The documented limit of a size and mtime fingerprint (ADR-0017): an edit
    # that preserves both is served from cache. Delete the entry to force a rebuild.
    cache = tmp_path / "cache"
    _free(docs, cache)
    ferry = docs / "ferry.md"
    stat = ferry.stat()
    text = ferry.read_text(encoding="utf-8")
    ferry.write_text(text.replace("harbour", "harbor!"), encoding="utf-8")
    assert ferry.stat().st_size == stat.st_size
    os.utime(ferry, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    warm = _free(docs, cache)
    assert _cache_diag(warm)["hit"] is True
    assert warm.search("harbour ferry", top_k=1)


def test_chunking_change_rebuilds(docs, tmp_path):
    cache = tmp_path / "cache"
    _free(docs, cache)
    rebuilt = _free(docs, cache, chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=40, overlap_words=5))
    assert _cache_diag(rebuilt)["hit"] is False
    assert "configuration changed" in _cache_diag(rebuilt)["reason"]


def test_include_change_rebuilds(docs, tmp_path):
    cache = tmp_path / "cache"
    _free(docs, cache)
    rebuilt = _free(docs, cache, include=["ferry.md"])
    assert _cache_diag(rebuilt)["hit"] is False
    assert "configuration changed" in _cache_diag(rebuilt)["reason"]
    assert rebuilt.source_paths() == ["ferry.md"]


# --- Corruption -----------------------------------------------------------------------------------


def _corrupt_and_rebuild(docs, cache, corrupt):
    _free(docs, cache)
    manifest = next(cache.glob("*.json"))
    corrupt(manifest)
    rebuilt = _free(docs, cache)
    assert _cache_diag(rebuilt)["hit"] is False
    assert "corrupt" in _cache_diag(rebuilt)["reason"] or "not supported" in _cache_diag(rebuilt)["reason"]
    assert rebuilt.search("ferry refunded", top_k=1)
    # The rebuild overwrote the entry, so the next setup hits again.
    assert _cache_diag(_free(docs, cache))["hit"] is True
    return rebuilt


def test_garbled_manifest_rebuilds(docs, tmp_path):
    _corrupt_and_rebuild(docs, tmp_path / "cache", lambda path: path.write_bytes(b"{not json"))


def test_truncated_manifest_rebuilds(docs, tmp_path):
    def truncate(path):
        path.write_bytes(path.read_bytes()[: len(path.read_bytes()) // 2])

    _corrupt_and_rebuild(docs, tmp_path / "cache", truncate)


def test_tampered_records_are_caught_by_the_checksum(docs, tmp_path):
    def tamper(path):
        header, payload_line = path.read_text(encoding="utf-8").split("\n", 1)
        payload = json.loads(payload_line)
        payload["index_data"]["rows"][0][0] = "tampered text that was never in the source"
        # The header checksum still covers the original payload, so this is caught.
        path.write_text(header + "\n" + json.dumps(payload), encoding="utf-8")

    _corrupt_and_rebuild(docs, tmp_path / "cache", tamper)


def test_unsupported_format_version_rebuilds(docs, tmp_path):
    def bump(path):
        header_line, payload_line = path.read_text(encoding="utf-8").split("\n", 1)
        header = json.loads(header_line)
        header["format_version"] = 999
        path.write_text(json.dumps(header) + "\n" + payload_line, encoding="utf-8")

    rebuilt = _corrupt_and_rebuild(docs, tmp_path / "cache", bump)
    assert "999" in _cache_diag(rebuilt)["reason"]


def test_unwritable_cache_dir_still_builds(docs, tmp_path):
    cache_file = tmp_path / "not-a-directory"
    cache_file.write_text("occupied", encoding="utf-8")
    engine = _free(docs, cache_file)
    assert engine.search("ferry refunded", top_k=1)
    assert _cache_diag(engine)["hit"] is False
    assert _cache_diag(engine)["saved"] is False
    assert _cache_diag(engine)["save_error"]


# --- Embedded engines ------------------------------------------------------------------------------


class CountingEmbeddingModel(KeywordEmbeddingModel):
    def __init__(self, keywords):
        super().__init__(keywords)
        self.embed_calls = 0
        self.embedded_texts = 0

    def embed(self, texts):
        self.embed_calls += 1
        self.embedded_texts += len(texts)
        return super().embed(texts)


@pytest.fixture
def counting_model(monkeypatch):
    model = CountingEmbeddingModel(["ferry", "coffee", "harbour"])
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", lambda **kwargs: model)
    return model


def _embedded(path, cache, **kwargs):
    kwargs.setdefault("llm_provider", None)
    kwargs.setdefault("embedding_provider", "ollama")
    return setup(path, cache_dir=cache, **kwargs)


def test_embedded_round_trip_embeds_nothing_on_a_hit(docs, tmp_path, counting_model):
    cache = tmp_path / "cache"
    cold = _embedded(docs, cache)
    assert _cache_diag(cold)["saved"] is True
    assert list(cache.glob("*.vectors.npy")), "embedded cache holds a vectors file"
    # The embedding manifest lives in the cache directory, not ./embeddings.
    assert list(cache.glob("*.embedding_manifest.json"))
    cold_semantic = _result_keys(cold.search("harbour ferry", top_k=4))
    cold_hybrid = _result_keys(cold.search("harbour ferry", top_k=4, mode="hybrid"))
    cold_keyword = _result_keys(cold.search("harbour ferry", top_k=4, mode="keyword"))

    counting_model.embed_calls = 0
    counting_model.embedded_texts = 0
    warm = _embedded(docs, cache)
    assert _cache_diag(warm)["hit"] is True
    # Not even the dimension probe: setup on a hit makes no embedding request.
    assert counting_model.embed_calls == 0
    assert warm.indexing_diagnostics["embedded_records"] == 0
    assert warm.indexing_diagnostics["reused_records"] == len(cold.index_data)
    assert _result_keys(warm.search("harbour ferry", top_k=4)) == cold_semantic
    assert _result_keys(warm.search("harbour ferry", top_k=4, mode="hybrid")) == cold_hybrid
    assert _result_keys(warm.search("harbour ferry", top_k=4, mode="keyword")) == cold_keyword


def test_embedding_model_change_rebuilds(docs, tmp_path, counting_model):
    cache = tmp_path / "cache"
    _embedded(docs, cache)
    rebuilt = _embedded(docs, cache, embedding_model_name="another-model")
    assert _cache_diag(rebuilt)["hit"] is False
    assert "configuration changed" in _cache_diag(rebuilt)["reason"]


def test_switching_between_embedding_free_and_embedded_rebuilds(docs, tmp_path, counting_model):
    cache = tmp_path / "cache"
    _free(docs, cache)
    embedded = _embedded(docs, cache)
    assert _cache_diag(embedded)["hit"] is False
    assert embedded.search("harbour ferry", top_k=1)[0].get("similarity") is not None
    free = _free(docs, cache)
    assert _cache_diag(free)["hit"] is False
    assert _cache_diag(_free(docs, cache))["hit"] is True


def test_corrupt_or_missing_vectors_rebuild(docs, tmp_path, counting_model):
    cache = tmp_path / "cache"
    _embedded(docs, cache)
    vectors = next(cache.glob("*.vectors.npy"))
    vectors.write_bytes(b"garbage, not a numpy file")
    rebuilt = _embedded(docs, cache)
    assert _cache_diag(rebuilt)["hit"] is False
    assert "corrupt" in _cache_diag(rebuilt)["reason"]
    assert _cache_diag(_embedded(docs, cache))["hit"] is True

    next(cache.glob("*.vectors.npy")).unlink()
    rebuilt = _embedded(docs, cache)
    assert _cache_diag(rebuilt)["hit"] is False
    assert rebuilt.search("harbour ferry", top_k=1)


def test_cache_dir_with_chromadb_is_rejected(docs, tmp_path):
    with pytest.raises(ValueError, match="cannot be combined with use_chromadb"):
        setup(
            docs,
            llm_provider=None,
            embedding_provider="ollama",
            use_chromadb=True,
            chromadb_sqlite_path=str(tmp_path / "chroma"),
            chromadb_collection_name="contracts",
            cache_dir=tmp_path / "cache",
        )


def test_max_embedding_tokens_guards_spend_not_a_hit(docs, tmp_path, counting_model):
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="max_embedding_tokens"):
        _embedded(docs, cache, max_embedding_tokens=1)
    _embedded(docs, cache)
    # A hit embeds nothing, so there is no spend for the limit to refuse.
    warm = _embedded(docs, cache, max_embedding_tokens=1)
    assert _cache_diag(warm)["hit"] is True


# --- MCP server ------------------------------------------------------------------------------------


def test_mcp_cache_dir_flag(docs, tmp_path):
    cache = tmp_path / "cache"
    args = mcp_server._build_parser().parse_args([str(docs), "--cache-dir", str(cache)])
    first = mcp_server.build_toolkit(args)
    assert first.engine.ingestion_diagnostics["index_cache"]["hit"] is False
    second = mcp_server.build_toolkit(args)
    assert second.engine.ingestion_diagnostics["index_cache"]["hit"] is True
    assert second.call("search", {"query": "ferry refunded"})["results"]


# --- Units ------------------------------------------------------------------------------------------


def test_bm25_state_round_trip_ranks_identically():
    texts = ["the harbour ferry crossing", "coffee filters and cups", "ferry ferry harbour"]
    index = BM25Index(texts)
    restored = BM25Index.from_state(json.loads(json.dumps(index.to_state())))
    assert restored.search("harbour ferry", top_k=3) == index.search("harbour ferry", top_k=3)
    assert restored.query_evidence("harbour ferry", [0, 1, 2]) == index.query_evidence(
        "harbour ferry", [0, 1, 2]
    )
    with pytest.raises(ValueError):
        BM25Index.from_state({"lengths": [1], "postings": {"x": [[5], [1]]}, "stopwords": []})
    with pytest.raises(ValueError):
        BM25Index.from_state("not a state")


def test_vector_db_insert_many_matches_insert():
    embeddings = [[1.0, 0.0], [0.5, 0.5], [0.0, 2.0]]
    metadatas = [{"n": index} for index in range(3)]
    one_by_one = VectorDB(embedding_dim=2)
    for embedding, metadata in zip(embeddings, metadatas):
        one_by_one.insert(embedding, metadata)
    batch = VectorDB(embedding_dim=2)
    batch.insert_many(embeddings, metadatas)
    assert batch.search([1.0, 0.1], top_k=3) == one_by_one.search([1.0, 0.1], top_k=3)
    assert batch.stored_vectors().tolist() == one_by_one.stored_vectors().tolist()
    with pytest.raises(ValueError, match="same length"):
        batch.insert_many([[1.0, 0.0]], [])
    with pytest.raises(ValueError, match="zero vector"):
        VectorDB(embedding_dim=2).insert_many([[0.0, 0.0]], [{}])
