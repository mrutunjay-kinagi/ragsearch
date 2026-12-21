"""
Unit tests for citation payload behavior in RagSearchEngine.search.
"""

import json
import logging

import pandas as pd

from libs.ragsearch.engine import EMBEDDING_MANIFEST_VERSION, RagSearchEngine
from libs.ragsearch.chunking import FixedWordChunkingStrategy, RowChunkingStrategy
from libs.ragsearch.reranking import NoOpReranker
from libs.ragsearch.vector_db import VectorDB


class DummyEmbeddingResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class DummyEmbeddingModel:
    """Deterministic embedding model used for citation MVP tests."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = str(text).lower()
            if "alpha" in lowered:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "beta" in lowered:
                vectors.append([0.0, 1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0, 0.0])
        return DummyEmbeddingResponse(vectors)


class DummyLLMClient:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return "grounded answer"


class CountingEmbeddingModel:
    def __init__(self):
        self.call_sizes = []

    def embed(self, texts):
        self.call_sizes.append(len(texts))
        vectors = []
        for text in texts:
            seed = float((sum(ord(ch) for ch in str(text)) % 10) + 1)
            vectors.append([seed, seed / 2.0, seed / 3.0, seed / 4.0])
        return DummyEmbeddingResponse(vectors)


class ReverseReranker:
    def rerank(self, query, results):
        return list(reversed(results))


def _make_engine():
    data = pd.DataFrame(
        [
            {
                "text": "Alpha document content",
                "source_path": "/docs/alpha.txt",
                "parser_name": "fallback/plain_text",
            },
            {
                "text": "Beta document content",
                "source_path": "/docs/beta.txt",
                "parser_name": "fallback/plain_text",
            },
        ]
    )
    return RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
    )


def test_search_returns_citation_fields():
    engine = _make_engine()

    results = engine.search("alpha", top_k=1)

    assert len(results) == 1
    assert "citation" in results[0]

    citation = results[0]["citation"]
    assert citation["record_id"] == 0
    assert citation["source_path"] == "/docs/alpha.txt"
    assert citation["parser_name"] == "fallback/plain_text"
    assert "Alpha document" in citation["excerpt"]


def test_search_result_includes_similarity_and_metadata():
    engine = _make_engine()

    result = engine.search("beta", top_k=1)[0]

    assert "metadata" in result
    assert "similarity" in result
    assert isinstance(result["similarity"], float)
    assert result["metadata"]["source_path"] == "/docs/beta.txt"


def test_search_excerpt_truncates_to_200_chars():
    long_text = "x" * 250
    data = pd.DataFrame(
        [
            {
                "text": long_text,
                "source_path": "/docs/long.txt",
                "parser_name": "fallback/plain_text",
            }
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
    )

    result = engine.search("alpha", top_k=1)[0]
    assert len(result["citation"]["excerpt"]) == 200


def test_search_handles_missing_text_fields():
    data = pd.DataFrame(
        [
            {
                "title": "metadata only",
                "source_path": None,
                "parser_name": None,
            }
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
    )

    # Force a payload where both excerpt source fields are absent.
    engine.data = pd.DataFrame(
        [
            {
                "text": None,
                "combined_text": None,
                "source_path": None,
                "parser_name": None,
            }
        ]
    )
    engine.index_data = engine.data.copy()

    result = engine.search("alpha", top_k=1)[0]
    assert result["citation"]["excerpt"] == ""
    assert result["citation"]["source_path"] == ""
    assert result["citation"]["parser_name"] == ""


def test_serialize_query_results_keeps_backward_compatibility():
    enriched = [
        {
            "metadata": {"text": "alpha", "source_path": "/docs/alpha.txt"},
            "citation": {
                "record_id": 0,
                "source_path": "/docs/alpha.txt",
                "parser_name": "fallback/plain_text",
                "excerpt": "alpha",
            },
            "similarity": 0.99,
        }
    ]

    legacy_payload = RagSearchEngine._serialize_query_results(enriched)
    assert legacy_payload == [{"text": "alpha", "source_path": "/docs/alpha.txt"}]

    detailed_payload = RagSearchEngine._serialize_query_results(enriched, include_details=True)
    assert detailed_payload == enriched


def test_search_raises_value_error_for_invalid_embedding_response(tmp_path):
    # Succeeds during indexing (init), returns bad response only for search queries.
    class BadOnSearchEmbeddingModel:
        def __init__(self):
            self._call_count = 0

        def embed(self, texts):
            self._call_count += 1
            if self._call_count == 1:
                # First call is the index-time probe/embed, return valid vectors.
                return DummyEmbeddingResponse([[1.0, 0.0, 0.0, 0.0]] * len(texts))
            # Subsequent calls (search) return a bad response.
            return object()

    data = pd.DataFrame(
        [
            {
                "text": "alpha",
                "source_path": "/docs/a.txt",
                "parser_name": "fallback/plain_text",
            }
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=BadOnSearchEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
    )

    try:
        engine.search("alpha", top_k=1)
        raise AssertionError("Expected ValueError for invalid embedding response")
    except ValueError as exc:
        assert "embeddings" in str(exc).lower()


def test_build_answer_context_formats_retrieved_sources():
    results = [
        {
            "metadata": {"text": "Alpha document content"},
            "citation": {"source_path": "/docs/alpha.txt", "parser_name": "fallback/plain_text", "excerpt": "Alpha document content"},
            "similarity": 0.93,
        }
    ]

    context = RagSearchEngine._build_answer_context(results)

    assert "[1] source_path: /docs/alpha.txt" in context
    assert "parser_name: fallback/plain_text" in context
    assert "similarity: 0.9300" in context
    assert "excerpt: Alpha document content" in context


def test_answer_returns_structured_output_with_preserved_citations():
    engine = _make_engine()

    payload = engine.answer("alpha", top_k=1)

    assert payload["question"] == "alpha"
    assert payload["answer"] == "grounded answer"
    assert len(payload["results"]) == 1
    assert payload["citations"] == [payload["results"][0]["citation"]]
    assert "Question: alpha" in engine.llm_client.prompts[0]
    assert "Sources:" in engine.llm_client.prompts[0]
    assert "[1] source_path: /docs/alpha.txt" in engine.llm_client.prompts[0]


def test_answer_prompt_contains_full_text_of_long_chunk(tmp_path):
    long_text = "Alpha " + " ".join(f"clause{i}" for i in range(80)) + " final-sentinel"
    assert len(long_text) > 200
    data = pd.DataFrame(
        [
            {"text": long_text, "source_path": "/docs/alpha.txt", "parser_name": "fallback/plain_text"},
            {"text": "Beta document content", "source_path": "/docs/beta.txt", "parser_name": "fallback/plain_text"},
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
    )

    payload = engine.answer("alpha", top_k=1)

    assert long_text in engine.llm_client.prompts[0]
    assert long_text in payload["context"]
    # The citation excerpt stays short for display.
    assert len(payload["citations"][0]["excerpt"]) <= 200


def test_answer_prompt_uses_chunk_text_not_whole_document_when_opted_out(tmp_path):
    document = "beta intro words here. alpha late-section-sentinel details"
    data = pd.DataFrame(
        [{"text": document, "source_path": "/docs/doc.txt", "parser_name": "fallback/plain_text"}]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=4),
    )

    # Whole-document context is the default since #120; opting out keeps chunk-only context.
    payload = engine.answer("alpha", top_k=1, whole_document_context=False)
    prompt = engine.llm_client.prompts[0]
    chunk = payload["results"][0]["metadata"]["combined_text"]

    assert "late-section-sentinel" in chunk
    assert chunk in prompt
    assert "beta intro words here." not in prompt
    assert payload["citations"][0]["excerpt"] == chunk


def test_result_text_handles_non_scalar_metadata():
    assert RagSearchEngine._result_text({"text": ["a", "b"]}) == "['a', 'b']"
    assert RagSearchEngine._result_text({"text": float("nan"), "combined_text": "row text"}) == "row text"


def test_build_answer_prompt_mentions_grounding_rules():
    prompt = RagSearchEngine._build_answer_prompt("What is alpha?", [])

    assert "Answer only from the provided sources." in prompt
    assert "If the sources are insufficient, say you do not know." in prompt
    assert "Question: What is alpha?" in prompt
    assert "(no sources retrieved)" in prompt


def test_incremental_indexing_first_run_marks_all_as_new(tmp_path):
    data = pd.DataFrame(
        [
            {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )
    model = CountingEmbeddingModel()

    engine = RagSearchEngine(
        data=data,
        embedding_model=model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="incremental.csv",
    )

    assert model.call_sizes == [2]
    assert engine.indexing_diagnostics["total_records"] == 2
    assert engine.indexing_diagnostics["embedded_records"] == 2
    assert engine.indexing_diagnostics["new_records"] == 2
    assert engine.indexing_diagnostics["changed_records"] == 0
    assert engine.indexing_diagnostics["reused_records"] == 0


def test_incremental_indexing_no_change_rerun_reuses_cached_embeddings(tmp_path):
    data = pd.DataFrame(
        [
            {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )

    first_model = CountingEmbeddingModel()
    RagSearchEngine(
        data=data.copy(),
        embedding_model=first_model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="incremental.csv",
    )

    second_model = CountingEmbeddingModel()
    second_engine = RagSearchEngine(
        data=data.copy(),
        embedding_model=second_model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="incremental.csv",
    )

    assert second_model.call_sizes == []
    assert second_engine.indexing_diagnostics["embedded_records"] == 0
    assert second_engine.indexing_diagnostics["new_records"] == 0
    assert second_engine.indexing_diagnostics["changed_records"] == 0
    assert second_engine.indexing_diagnostics["reused_records"] == 2


def test_incremental_indexing_reindexes_only_changed_records(tmp_path):
    baseline = pd.DataFrame(
        [
            {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )
    updated = pd.DataFrame(
        [
            {"text": "alpha updated", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )

    first_model = CountingEmbeddingModel()
    RagSearchEngine(
        data=baseline,
        embedding_model=first_model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="incremental.csv",
    )

    second_model = CountingEmbeddingModel()
    second_engine = RagSearchEngine(
        data=updated,
        embedding_model=second_model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="incremental.csv",
    )

    assert second_model.call_sizes == [1]
    assert second_engine.indexing_diagnostics["embedded_records"] == 1
    assert second_engine.indexing_diagnostics["new_records"] == 0
    assert second_engine.indexing_diagnostics["changed_records"] == 1
    assert second_engine.indexing_diagnostics["reused_records"] == 1


def test_default_hook_path_matches_explicit_defaults():
    data = pd.DataFrame(
        [
            {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )

    implicit_engine = RagSearchEngine(
        data=data.copy(),
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
    )
    explicit_engine = RagSearchEngine(
        data=data.copy(),
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
        chunking_strategy=RowChunkingStrategy(),
        reranker=NoOpReranker(),
    )

    implicit = implicit_engine.search("alpha", top_k=2)
    explicit = explicit_engine.search("alpha", top_k=2)
    assert implicit == explicit


def test_chunking_hook_splits_records_deterministically(tmp_path):
    data = pd.DataFrame(
        [
            {"text": "alpha beta gamma"},
        ]
    )
    model = CountingEmbeddingModel()

    engine = RagSearchEngine(
        data=data,
        embedding_model=model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="chunked.csv",
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=1),
    )

    assert model.call_sizes == [3]
    assert engine.indexing_diagnostics["total_records"] == 3


def test_search_applies_configured_reranker():
    data = pd.DataFrame(
        [
            {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
            {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
        ]
    )

    baseline_engine = RagSearchEngine(
        data=data.copy(),
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
    )
    reranked_engine = RagSearchEngine(
        data=data.copy(),
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
        reranker=ReverseReranker(),
    )

    baseline = baseline_engine.search("alpha", top_k=2)
    reranked = reranked_engine.search("alpha", top_k=2)

    assert len(baseline) == 2
    assert len(reranked) == 2
    assert reranked[0]["citation"]["record_id"] == baseline[1]["citation"]["record_id"]
    assert reranked[1]["citation"]["record_id"] == baseline[0]["citation"]["record_id"]


def test_search_emits_observability_metrics():
    engine = _make_engine()

    engine.search("alpha", top_k=1)

    retrieval_events = [item for item in engine.observability_events if item["stage"] == "retrieval"]
    assert len(retrieval_events) >= 1
    payload = retrieval_events[-1]["payload"]
    assert payload["query"] == "alpha"
    assert payload["top_k"] == 1
    assert payload["results_count"] == 1
    assert payload["latency_ms"] >= 0


def test_answer_emits_generation_observability_metrics():
    engine = _make_engine()

    payload = engine.answer("alpha", top_k=1)

    generation_events = [item for item in engine.observability_events if item["stage"] == "generation"]
    assert len(generation_events) >= 1
    metrics = generation_events[-1]["payload"]
    assert metrics["query"] == "alpha"
    assert metrics["top_k"] == 1
    assert metrics["results_count"] == 1
    assert metrics["citations_count"] == len(payload["citations"])
    assert metrics["latency_ms"] >= 0


def test_engine_emits_indexing_observability_event_on_init():
    engine = _make_engine()

    indexing_events = [item for item in engine.observability_events if item["stage"] == "indexing"]
    assert len(indexing_events) >= 1
    metrics = indexing_events[-1]["payload"]
    assert metrics["total_records"] >= 1
    assert metrics["embedded_records"] >= 0


def test_observability_event_retention_respects_max_events():
    data = pd.DataFrame(
        [
            {
                "text": "Alpha document content",
                "source_path": "/docs/alpha.txt",
                "parser_name": "fallback/plain_text",
            },
            {
                "text": "Beta document content",
                "source_path": "/docs/beta.txt",
                "parser_name": "fallback/plain_text",
            },
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir="embeddings/test_engine",
        observability_max_events=2,
    )

    engine.search("alpha", top_k=1)
    engine.answer("alpha", top_k=1)

    assert len(engine.observability_events) == 2
    assert engine.observability_events[-1]["stage"] == "generation"


class NamedEmbeddingModel:
    """Embedding model with a provider-style model name and a fixed dimension."""

    def __init__(self, model, dim):
        self.model = model
        self.dim = dim
        self.call_sizes = []

    def embed(self, texts):
        self.call_sizes.append(len(texts))
        return DummyEmbeddingResponse([[float(i + 1)] * self.dim for i, _ in enumerate(texts)])


def _cache_engine(model, dim, tmp_path, data):
    return RagSearchEngine(
        data=data.copy(),
        embedding_model=model,
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=dim),
        save_dir=str(tmp_path / "embeddings"),
        file_name="upgrade.csv",
    )


_CACHE_DATA = pd.DataFrame(
    [
        {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
        {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
    ]
)


def test_upgrade_from_legacy_old_model_cache_reembeds_with_warning(tmp_path, caplog):
    # Simulate a cache written by ragsearch <= 0.1.5 with Cohere's retired 'large' model:
    # v1 manifest, 4096-d vectors, no model or dimension metadata.
    _cache_engine(NamedEmbeddingModel("large", 4096), 4096, tmp_path, _CACHE_DATA)
    manifest_path = tmp_path / "embeddings" / "upgrade.csv.embedding_manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({"version": 1, "records": legacy["records"]}), encoding="utf-8")

    new_model = NamedEmbeddingModel("embed-v4.0", 1536)
    with caplog.at_level(logging.WARNING):
        engine = _cache_engine(new_model, 1536, tmp_path, _CACHE_DATA)

    assert new_model.call_sizes == [2]
    assert engine.indexing_diagnostics["embedded_records"] == 2
    assert engine.indexing_diagnostics["reused_records"] == 0
    assert "no embedding model metadata" in engine.indexing_diagnostics["cache_invalidated_reason"]
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("One-time re-embedding of 2 records" in message for message in warnings), warnings
    assert any("later runs reuse the rebuilt cache" in message for message in warnings), warnings
    assert engine.search("alpha", top_k=1)

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["version"] == EMBEDDING_MANIFEST_VERSION
    assert saved["embedding_model"] == "NamedEmbeddingModel:embed-v4.0"
    assert saved["embedding_dim"] == 1536


def test_cache_reembeds_when_model_changes_with_same_dimension(tmp_path, caplog):
    _cache_engine(NamedEmbeddingModel("embed-english-v3.0", 4), 4, tmp_path, _CACHE_DATA)

    new_model = NamedEmbeddingModel("embed-multilingual-v3.0", 4)
    with caplog.at_level(logging.WARNING):
        engine = _cache_engine(new_model, 4, tmp_path, _CACHE_DATA)

    assert new_model.call_sizes == [2]
    assert engine.indexing_diagnostics["reused_records"] == 0
    reason = engine.indexing_diagnostics["cache_invalidated_reason"]
    assert "embed-english-v3.0" in reason and "embed-multilingual-v3.0" in reason
    assert any(
        "One-time re-embedding of 2 records" in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    )


def test_cache_reembeds_when_dimension_changes(tmp_path):
    _cache_engine(NamedEmbeddingModel("embed-v4.0", 8), 8, tmp_path, _CACHE_DATA)

    new_model = NamedEmbeddingModel("embed-v4.0", 4)
    engine = _cache_engine(new_model, 4, tmp_path, _CACHE_DATA)

    assert new_model.call_sizes == [2]
    assert "dimension" in engine.indexing_diagnostics["cache_invalidated_reason"]


def test_cache_reused_when_model_and_dimension_unchanged(tmp_path, caplog):
    _cache_engine(NamedEmbeddingModel("embed-v4.0", 4), 4, tmp_path, _CACHE_DATA)

    new_model = NamedEmbeddingModel("embed-v4.0", 4)
    with caplog.at_level(logging.WARNING):
        engine = _cache_engine(new_model, 4, tmp_path, _CACHE_DATA)

    assert new_model.call_sizes == []
    assert engine.indexing_diagnostics["reused_records"] == 2
    assert engine.indexing_diagnostics["cache_invalidated_reason"] == ""
    assert not [record for record in caplog.records if "re-embedding" in record.getMessage()]


# --- text_columns (#119) -----------------------------------------------------------------


def _text_columns_engine(tmp_path, **kwargs):
    data = pd.DataFrame(
        [
            {"title": "alpha report", "body": "beta findings", "owner": "gamma team"},
            {"title": "beta memo", "body": "alpha notes", "owner": "delta team"},
        ]
    )
    return RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        **kwargs,
    )


def test_text_columns_selects_which_columns_are_indexed(tmp_path):
    default = _text_columns_engine(tmp_path / "a")
    chosen = _text_columns_engine(tmp_path / "b", text_columns=["body"])

    assert list(default.index_data["combined_text"]) == [
        "alpha report | beta findings | gamma team",
        "beta memo | alpha notes | delta team",
    ]
    assert list(chosen.index_data["combined_text"]) == ["beta findings", "alpha notes"]
    # Columns left out of the index are still returned with each result.
    assert chosen.search("alpha", top_k=1)[0]["metadata"]["title"] == "beta memo"


def test_text_columns_must_name_existing_columns(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="not found: summary"):
        _text_columns_engine(tmp_path / "a", text_columns=["body", "summary"])
    with pytest.raises(ValueError, match="at least one column"):
        _text_columns_engine(tmp_path / "b", text_columns=[])


def test_numeric_columns_included_in_combined_text(tmp_path):
    data = pd.DataFrame(
        [
            {"name": "Alice", "city": "NY", "age": 30, "salary": 50000},
            {"name": "Bob", "city": "LA", "age": 25, "salary": 60000},
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
    )
    combined = engine.index_data["combined_text"].tolist()
    assert combined[0] == "Alice | NY | age: 30 | salary: 50000"
    assert combined[1] == "Bob | LA | age: 25 | salary: 60000"


def test_purely_numeric_dataset_indexed(tmp_path):
    data = pd.DataFrame(
        [
            {"x": 1, "y": 10},
            {"x": 2, "y": 20},
        ]
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=DummyEmbeddingModel(),
        llm_client=DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
    )
    assert len(engine.index_data) == 2
    assert engine.index_data["combined_text"].iloc[0] == "x: 1 | y: 10"
    results = engine.search("x: 1", top_k=1)
    assert len(results) == 1


def test_numeric_column_change_triggers_reembed(tmp_path):
    model = NamedEmbeddingModel("embed-v4.0", 4)
    df1 = pd.DataFrame([{"name": "Alice", "amount": 100}])
    engine1 = _cache_engine(model, 4, tmp_path, df1)
    assert engine1.indexing_diagnostics["embedded_records"] == 1

    # Second run with different amount -> changed_records == 1, re-embedded
    model2 = NamedEmbeddingModel("embed-v4.0", 4)
    df2 = pd.DataFrame([{"name": "Alice", "amount": 150}])
    engine2 = _cache_engine(model2, 4, tmp_path, df2)
    assert engine2.indexing_diagnostics["embedded_records"] == 1
    assert engine2.indexing_diagnostics["changed_records"] == 1
    assert engine2.indexing_diagnostics["reused_records"] == 0
