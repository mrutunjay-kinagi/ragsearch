"""
ChromaDB mode is not deprecated (#76).

ADR-0015 proposed removing the mode, and a DeprecationWarning was added on develop after 0.3.0.
The mode was then fixed instead, before any release carried the warning, so ADR-0015 is superseded
and the warning is gone. These tests pin that: using ChromaDB mode, passing a ChromaDB option
without the mode, and calling chromadb_search() emit no DeprecationWarning. They replace
test_chromadb_deprecation.py and run without the chromadb extra installed; the backend itself is
covered by test_chromadb_backend.py.
"""

import importlib
import sys
import warnings

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.errors import MissingOptionalDependencyError
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import VectorDB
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


def test_setup_in_chromadb_mode_does_not_warn(csv_path, tmp_path, without_chromadb, offline_providers):
    # Without the extra the error is the missing-extra error, with no deprecation warning before it.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(MissingOptionalDependencyError):
            setup(
                csv_path,
                llm_provider=None,
                use_chromadb=True,
                chromadb_sqlite_path=str(tmp_path / "chroma"),
                chromadb_collection_name="claims",
            )


@pytest.mark.parametrize("option", ["chromadb_sqlite_path", "chromadb_collection_name"])
def test_a_chromadb_option_without_the_mode_does_not_warn(csv_path, tmp_path, offline_providers, option):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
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


def test_chromadb_search_does_not_warn(tmp_path, without_chromadb):
    engine = _engine(tmp_path, chromadb_sqlite_path=str(tmp_path / "chroma"), chromadb_collection_name="claims")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(MissingOptionalDependencyError):
            engine.chromadb_search("roof", top_k=1)


def test_chromadb_search_without_a_collection_raises_without_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(ValueError, match="ChromaDB path and collection name must be set"):
            _engine(tmp_path).chromadb_search("roof")


def test_an_engine_built_directly_does_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        engine = _engine(tmp_path)
        results = engine.search("roof claim", top_k=1)

    assert len(results) == 1
