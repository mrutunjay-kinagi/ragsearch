"""
ChromaDB mode is deprecated and removed in 0.4.0 (#76).

It never indexed the data, so search() and answer() fail in it. Until it is removed, using it warns and
names the replacement. These tests run without the chromadb extra installed.
"""

import importlib
import sys
import warnings

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.errors import MissingOptionalDependencyError
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import CHROMADB_DEPRECATION, VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

ragsearch_setup = importlib.import_module("libs.ragsearch.setup")


@pytest.fixture
def without_chromadb(monkeypatch):
    """Make ``import chromadb`` fail, as in a base install without the extra."""
    for name in [name for name in sys.modules if name == "chromadb" or name.startswith("chromadb.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "chromadb", None)


@pytest.fixture
def offline_providers(monkeypatch):
    monkeypatch.setattr(ragsearch_setup, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(["claim"]))


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text("claim_id,description\nC1,roof claim\nC2,water claim\n", encoding="utf-8")
    return path


def test_the_message_names_the_removal_and_the_replacement():
    assert "removed in ragsearch 0.4.0" in CHROMADB_DEPRECATION
    assert "FAISS" in CHROMADB_DEPRECATION and "#76" in CHROMADB_DEPRECATION


def test_setup_in_chromadb_mode_warns_before_anything_else(csv_path, tmp_path, without_chromadb, offline_providers):
    with pytest.warns(DeprecationWarning, match="removed in ragsearch 0.4.0") as caught:
        with pytest.raises(MissingOptionalDependencyError):
            setup(
                csv_path,
                llm_provider=None,
                use_chromadb=True,
                chromadb_sqlite_path=str(tmp_path / "chroma"),
                chromadb_collection_name="claims",
            )

    # Reported at the line that called setup(), so the user sees where to change their code.
    assert caught[0].filename == __file__


@pytest.mark.parametrize("option", ["chromadb_sqlite_path", "chromadb_collection_name"])
def test_a_chromadb_option_without_the_mode_also_warns(csv_path, tmp_path, offline_providers, option):
    with pytest.warns(DeprecationWarning, match="ChromaDB mode"):
        engine = setup(
            csv_path,
            llm_provider=None,
            embedding_provider="sentence_transformers",
            embeddings_dir=str(tmp_path / "embeddings"),
            **{option: "something"},
        )

    assert len(engine.search("roof claim", top_k=1)) == 1  # the FAISS engine is built as usual


def test_the_default_setup_does_not_warn(csv_path, tmp_path, offline_providers):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        engine = setup(
            csv_path,
            llm_provider=None,
            embedding_provider="sentence_transformers",
            embeddings_dir=str(tmp_path / "embeddings"),
            use_chromadb=False,
        )
        results = engine.search("roof claim", top_k=1)

    assert len(results) == 1


def _engine(tmp_path, **options):
    return RagSearchEngine(
        data=pd.DataFrame({"description": ["roof claim", "water claim"]}),
        embedding_model=KeywordEmbeddingModel(["claim"]),
        llm_client=CannedLLMClient("ok [1]"),
        vector_db=VectorDB(embedding_dim=2),
        save_dir=str(tmp_path / "embeddings"),
        file_name="claims.csv",
        **options,
    )


def test_chromadb_search_warns(tmp_path, without_chromadb):
    engine = _engine(tmp_path, chromadb_sqlite_path=str(tmp_path / "chroma"), chromadb_collection_name="claims")

    with pytest.warns(DeprecationWarning, match="removed in ragsearch 0.4.0") as caught:
        with pytest.raises(MissingOptionalDependencyError):
            engine.chromadb_search("roof", top_k=1)

    assert caught[0].filename == __file__


def test_chromadb_search_without_a_collection_warns_and_raises(tmp_path):
    with pytest.warns(DeprecationWarning, match="ChromaDB mode"):
        with pytest.raises(ValueError, match="ChromaDB path and collection name must be set"):
            _engine(tmp_path).chromadb_search("roof")


def test_an_engine_built_directly_does_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        engine = _engine(tmp_path)
        results = engine.search("roof claim", top_k=1)

    assert len(results) == 1
