"""
ChromaDB mode through the public setup()/search()/answer() path (#76).

ChromaDB is routed through the VectorBackend protocol (ChromaVectorDB), so
setup() indexes data_path into the named collection with the configured
embedding provider and every search surface works as it does with FAISS.
These tests are offline: a deterministic fake Cohere client stands in for
the provider, and the collection carries no ChromaDB embedding function,
so nothing is downloaded.
"""

import importlib
import os
from pathlib import Path

import pytest

# Keep the suite offline: chromadb's anonymized telemetry is on by default.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# chromadb is an optional extra (#125): without it there is no ChromaDB mode to test.
# CI runs these in a job with `poetry install --extras chromadb`.
pytest.importorskip("chromadb")

from libs.ragsearch.errors import NoDataFoundError  # noqa: E402
from libs.ragsearch.setup import setup  # noqa: E402
from libs.ragsearch.vector_db import ChromaVectorDB  # noqa: E402

# Patch the module object: ``libs.ragsearch.setup`` as an attribute path is the setup() function (#91).
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

RECIPES_CSV = (
    "name,description\n"
    "Roast chicken,Chicken roasted with lemon and thyme\n"
    "Green salad,Salad of lettuce and cucumber\n"
)


class DummyEmbeddingResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class DummyCohereClient:
    """Deterministic stand-in for the Cohere client used by the default providers."""

    def __init__(self, *args, **kwargs):
        self.embedded_texts = []
        self.prompts = []

    def embed(self, texts, **kwargs):
        self.embedded_texts.extend(texts)
        vectors = []
        for text in texts:
            lowered = str(text).lower()
            if "chicken" in lowered:
                vectors.append([1.0, 0.0, 0.0, 0.0])
            elif "salad" in lowered:
                vectors.append([0.0, 1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0, 0.0])
        return DummyEmbeddingResponse(vectors)

    def chat(self, message, **kwargs):
        self.prompts.append(message)

        class Response:
            text = "grounded answer [1]"

        return Response()


@pytest.fixture
def fake_cohere(monkeypatch):
    client = DummyCohereClient()
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", lambda *args, **kwargs: client)
    return client


def _chroma_setup(tmp_path, fake_cohere, csv_text=RECIPES_CSV, name="recipes.csv", **overrides):
    data_path = tmp_path / name
    data_path.write_text(csv_text, encoding="utf-8")
    kwargs = {
        "llm_api_key": "test-key",
        "use_chromadb": True,
        "chromadb_sqlite_path": str(tmp_path / "chroma"),
        "chromadb_collection_name": "recipes",
        "embeddings_dir": str(tmp_path / "embeddings"),
    }
    kwargs.update(overrides)
    return setup(Path(data_path), **kwargs)


@pytest.fixture
def chroma_engine(tmp_path, fake_cohere):
    return _chroma_setup(tmp_path, fake_cohere), fake_cohere


def test_chromadb_mode_answer_end_to_end(chroma_engine):
    engine, client = chroma_engine

    payload = engine.answer("chicken", top_k=1)

    assert payload["answer"] == "grounded answer [1]"
    assert len(payload["results"]) == 1
    assert "Roast chicken" in payload["context"]
    assert "Roast chicken" in client.prompts[0]


def test_chromadb_mode_indexes_with_configured_embedding_model(chroma_engine):
    _, client = chroma_engine

    assert any("Roast chicken" in text for text in client.embedded_texts)


def test_chromadb_mode_search_returns_cited_results(chroma_engine):
    engine, _ = chroma_engine

    results = engine.search("chicken", top_k=2)

    assert results[0]["metadata"]["name"] == "Roast chicken"
    assert results[0]["citation"]["record_id"] == 0
    # Cosine similarity, the same meaning as the FAISS backend.
    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[1]["metadata"]["name"] == "Green salad"
    assert results[1]["similarity"] == pytest.approx(0.0)


def test_chromadb_mode_supports_keyword_and_hybrid_modes(chroma_engine):
    engine, _ = chroma_engine

    keyword = engine.search("lemon", top_k=1, mode="keyword")
    assert keyword[0]["metadata"]["name"] == "Roast chicken"
    assert keyword[0]["matched_by"] == ["keyword"]

    hybrid = engine.search("chicken", top_k=1, mode="hybrid")
    assert hybrid[0]["metadata"]["name"] == "Roast chicken"


def test_chromadb_mode_supports_hybrid_as_setup_default(tmp_path, fake_cohere):
    engine = _chroma_setup(tmp_path, fake_cohere, search_mode="hybrid")

    assert engine.search_mode == "hybrid"
    assert engine.search("chicken", top_k=1)[0]["metadata"]["name"] == "Roast chicken"


def test_chromadb_mode_engine_works_as_agent_tools(chroma_engine):
    engine, _ = chroma_engine

    toolkit = engine.as_tools()
    result = toolkit.call("search", {"query": "chicken", "top_k": 1})

    assert "Roast chicken" in str(result)


def test_chromadb_search_returns_raw_collection_results(chroma_engine):
    engine, _ = chroma_engine

    raw = engine.chromadb_search("chicken", top_k=1)

    assert raw["ids"] == [["0"]]
    assert "Roast chicken" in raw["documents"][0][0]
    assert raw["distances"][0][0] == pytest.approx(0.0)


def test_chromadb_mode_replaces_the_collection_on_each_setup(tmp_path, fake_cohere):
    first = _chroma_setup(tmp_path, fake_cohere)
    assert first.vector_db.collection.count() == 2

    # A second setup() over different data replaces the collection: no stale
    # records from the first index survive into search results.
    second = _chroma_setup(
        tmp_path,
        fake_cohere,
        csv_text="name,description\nGreen salad,Salad of lettuce and cucumber\n",
        name="salads.csv",
        embeddings_dir=str(tmp_path / "embeddings-2"),
    )

    assert second.vector_db.collection.count() == 1
    results = second.search("salad", top_k=5)
    assert [result["metadata"]["name"] for result in results] == ["Green salad"]


def test_chromadb_mode_replaces_a_collection_created_outside_ragsearch(tmp_path, fake_cohere):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    foreign = client.create_collection(name="recipes", embedding_function=None)
    foreign.add(ids=["doc1"], embeddings=[[0.0, 0.0, 1.0, 0.0]], documents=["foreign record"])

    engine = _chroma_setup(tmp_path, fake_cohere)

    assert engine.vector_db.collection.count() == 2
    assert engine.search("chicken", top_k=1)[0]["metadata"]["name"] == "Roast chicken"


def test_chromadb_mode_indexes_documents(tmp_path, fake_cohere):
    # Parsed documents carry dict metadata, which ChromaDB cannot store as
    # is; indexing must sanitize it rather than fail.
    data_path = tmp_path / "notes.txt"
    data_path.write_text(
        "Roast chicken with lemon and thyme is a Sunday staple.\n\n"
        "Green salad with lettuce and cucumber is a light side.\n",
        encoding="utf-8",
    )
    engine = setup(
        data_path,
        llm_api_key="test-key",
        use_chromadb=True,
        chromadb_sqlite_path=str(tmp_path / "chroma"),
        chromadb_collection_name="notes",
        embeddings_dir=str(tmp_path / "embeddings"),
    )

    results = engine.search("chicken", top_k=1)
    assert "Roast chicken" in results[0]["citation"]["excerpt"]


def test_chromadb_mode_without_path_or_collection_fails_before_provider_calls(tmp_path, fake_cohere):
    data_path = tmp_path / "recipes.csv"
    data_path.write_text(RECIPES_CSV, encoding="utf-8")

    with pytest.raises(ValueError, match="ChromaDB path and collection name"):
        setup(
            data_path,
            llm_api_key="test-key",
            use_chromadb=True,
            embeddings_dir=str(tmp_path / "embeddings"),
        )

    assert fake_cohere.embedded_texts == []


class TestChromaVectorDB:
    def test_search_empty_collection_raises(self, tmp_path):
        db = ChromaVectorDB(str(tmp_path / "chroma"), "empty", embedding_dim=4)

        with pytest.raises(NoDataFoundError, match="empty"):
            db.search([1.0, 0.0, 0.0, 0.0])

    def test_insert_search_and_top_k_cap(self, tmp_path):
        db = ChromaVectorDB(str(tmp_path / "chroma"), "recipes", embedding_dim=4)
        db.insert([1.0, 0.0, 0.0, 0.0], {"label": "a", "combined_text": "chicken"})
        db.insert([0.0, 1.0, 0.0, 0.0], {"label": "b", "combined_text": "salad"})

        results = db.search([1.0, 0.0, 0.0, 0.0], top_k=10)

        assert [result["index"] for result in results] == [0, 1]
        assert results[0]["similarity"] == pytest.approx(1.0)
        assert results[0]["metadata"]["label"] == "a"

    def test_metadata_is_sanitized_to_chroma_scalars(self, tmp_path):
        db = ChromaVectorDB(str(tmp_path / "chroma"), "recipes", embedding_dim=4)
        db.insert(
            [1.0, 0.0, 0.0, 0.0],
            {
                "name": "a",
                "missing": None,
                "not_a_number": float("nan"),
                "nested": {"page": 1},
                "count": 3,
            },
        )

        metadata = db.search([1.0, 0.0, 0.0, 0.0], top_k=1)[0]["metadata"]

        assert metadata["name"] == "a"
        assert metadata["count"] == 3
        assert "missing" not in metadata
        assert "not_a_number" not in metadata
        assert metadata["nested"] == "{'page': 1}"

    def test_dimension_mismatch_and_zero_vector_are_rejected(self, tmp_path):
        db = ChromaVectorDB(str(tmp_path / "chroma"), "recipes", embedding_dim=4)

        with pytest.raises(ValueError, match="dimension"):
            db.insert([1.0, 0.0], {"label": "a"})
        with pytest.raises(ValueError, match="zero vector"):
            db.insert([0.0, 0.0, 0.0, 0.0], {"label": "a"})
        with pytest.raises(ValueError, match="dimension"):
            db.search([1.0, 0.0])
