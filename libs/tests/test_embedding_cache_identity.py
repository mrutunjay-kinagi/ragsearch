"""Tests for the embedding cache identity contract (#96, #97).

Cached embeddings are reused only while the identity recorded in the manifest
matches the current engine. The derived identity is the adapter class name plus
its model name; a custom provider with no string ``model_name``/``model``
attribute is identified by class name alone, so an explicit
``embedding_cache_id`` is the override that tells two such models apart.

The built-in identities pinned here are a compatibility contract with every
user's on-disk cache (#97): if one of these assertions fails, the change
invalidates existing caches and needs a CHANGELOG entry under "Changed"
saying a one-time re-embed will happen. Do not update a pin silently.
"""

import importlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from libs.ragsearch.embedding_models import (
    CohereEmbeddingAdapter,
    OllamaEmbeddingAdapter,
    OpenAIEmbeddingAdapter,
    SentenceTransformersEmbeddingAdapter,
    describe_embedding_model,
    resolve_embedding_identity,
    validate_embedding_cache_id,
)
from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import VectorDB

ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

DATA = pd.DataFrame(
    [
        {"text": "alpha", "source_path": "/docs/a.txt", "parser_name": "fallback/plain_text"},
        {"text": "beta", "source_path": "/docs/b.txt", "parser_name": "fallback/plain_text"},
    ]
)


class CustomEmbedder:
    """A custom provider with no model_name/model attribute, counting its calls.

    ``offset`` stands in for a different underlying model behind the same class
    with the same vector dimension: the case the derived identity cannot see.
    """

    def __init__(self, offset=0.0):
        self.offset = offset
        self.call_sizes = []

    def embed(self, texts):
        self.call_sizes.append(len(texts))
        return SimpleNamespace(
            embeddings=[[1.0 + self.offset, 0.0, 0.0, 0.0] for _ in texts]
        )


class _DummyLLMClient:
    def generate(self, prompt, **kwargs):
        return "grounded answer"


def _engine(model, tmp_path, **kwargs):
    return RagSearchEngine(
        data=DATA.copy(),
        embedding_model=model,
        llm_client=_DummyLLMClient(),
        vector_db=VectorDB(embedding_dim=4),
        save_dir=str(tmp_path / "embeddings"),
        file_name="identity.csv",
        **kwargs,
    )


def _manifest(tmp_path):
    path = tmp_path / "embeddings" / "identity.csv.embedding_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


# --- #96 acceptance: explicit identity, change re-embeds, same reuses ---------------------------


def test_custom_provider_without_model_name_uses_explicit_cache_identity(tmp_path):
    first = CustomEmbedder(offset=0.0)
    engine = _engine(first, tmp_path, embedding_cache_id="acme:embed-v1")
    assert engine.embedding_model_id == "acme:embed-v1"
    assert engine.embedding_cache_id == "acme:embed-v1"
    assert first.call_sizes == [2]
    assert _manifest(tmp_path)["embedding_model"] == "acme:embed-v1"

    # Same identity, a fresh instance of the same class: the cache is reused.
    same = CustomEmbedder(offset=0.0)
    reused = _engine(same, tmp_path, embedding_cache_id="acme:embed-v1")
    assert same.call_sizes == []
    assert reused.indexing_diagnostics["reused_records"] == 2
    assert reused.indexing_diagnostics["cache_invalidated_reason"] == ""

    # A different model behind the same class, same dimension, new identity:
    # nothing is shared, everything re-embeds once.
    switched = CustomEmbedder(offset=10.0)
    rebuilt = _engine(switched, tmp_path, embedding_cache_id="acme:embed-v2")
    assert switched.call_sizes == [2]
    assert rebuilt.indexing_diagnostics["embedded_records"] == 2
    assert rebuilt.indexing_diagnostics["reused_records"] == 0
    reason = rebuilt.indexing_diagnostics["cache_invalidated_reason"]
    assert "acme:embed-v1" in reason and "acme:embed-v2" in reason
    assert _manifest(tmp_path)["embedding_model"] == "acme:embed-v2"

    # And the new identity is now the one that reuses.
    again = CustomEmbedder(offset=10.0)
    _engine(again, tmp_path, embedding_cache_id="acme:embed-v2")
    assert again.call_sizes == []


def test_without_explicit_identity_default_behavior_is_unchanged(tmp_path):
    # The pre-#96 derivation, byte for byte: class name alone for a custom
    # provider with no model attribute. Existing caches keep matching.
    first = CustomEmbedder()
    engine = _engine(first, tmp_path)
    assert engine.embedding_model_id == "CustomEmbedder"
    assert engine.embedding_cache_id is None
    assert _manifest(tmp_path)["embedding_model"] == "CustomEmbedder"

    second = CustomEmbedder()
    reused = _engine(second, tmp_path)
    assert second.call_sizes == []
    assert reused.indexing_diagnostics["reused_records"] == 2


def test_explicit_identity_equal_to_the_old_one_keeps_the_cache(tmp_path):
    # Migration path: adopting embedding_cache_id need not cost a re-embed
    # when the vectors really are the same. Set it to the identity the cache
    # already records, then change it only when the model changes.
    _engine(CustomEmbedder(), tmp_path)
    model = CustomEmbedder()
    engine = _engine(model, tmp_path, embedding_cache_id="CustomEmbedder")
    assert model.call_sizes == []
    assert engine.indexing_diagnostics["reused_records"] == 2


def test_explicit_identity_overrides_a_named_model_too(tmp_path):
    class NamedEmbedder(CustomEmbedder):
        model_name = "shared-name"

    first = NamedEmbedder()
    engine = _engine(first, tmp_path, embedding_cache_id="endpoint-a:shared-name")
    assert engine.embedding_model_id == "endpoint-a:shared-name"

    # Same class and model name, different endpoint weights: told apart.
    other = NamedEmbedder(offset=10.0)
    rebuilt = _engine(other, tmp_path, embedding_cache_id="endpoint-b:shared-name")
    assert other.call_sizes == [2]
    assert rebuilt.indexing_diagnostics["reused_records"] == 0


# --- Validation ----------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", 123, 4.5, ["acme:v1"], True])
def test_embedding_cache_id_must_be_a_non_empty_string(bad):
    with pytest.raises(ValueError, match="embedding_cache_id must be a non-empty string"):
        validate_embedding_cache_id(bad)


def test_embedding_cache_id_none_is_reserved_and_whitespace_is_stripped():
    with pytest.raises(ValueError, match="reserved for an embedding-free engine"):
        validate_embedding_cache_id("none")
    assert validate_embedding_cache_id("  acme:embed-v1  ") == "acme:embed-v1"
    assert validate_embedding_cache_id(None) is None


def test_engine_rejects_cache_identity_without_an_embedding_model(tmp_path):
    with pytest.raises(ValueError, match="embedding-free engine"):
        RagSearchEngine(
            data=DATA.copy(),
            embedding_model=None,
            llm_client=None,
            vector_db=None,
            save_dir=str(tmp_path / "embeddings"),
            embedding_cache_id="acme:embed-v1",
        )


def test_setup_rejects_cache_identity_for_embedding_free_setup(tmp_path):
    doc = tmp_path / "note.txt"
    doc.write_text("The harbour ferry is refunded when weather cancels it.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="embedding_cache_id"):
        setup(
            doc,
            llm_provider=None,
            embedding_provider=None,
            embedding_cache_id="acme:embed-v1",
        )
    with pytest.raises(ValueError, match="embedding_cache_id must be a non-empty string"):
        setup(doc, llm_provider=None, embedding_provider="ollama", embedding_cache_id="  ")


# --- #97: the built-in identities are pinned -----------------------------------------------------


def test_builtin_adapter_identities_are_pinned():
    # Defaults first: a changed default model is a cache invalidation for
    # every user who never named a model, so it must fail here first.
    assert describe_embedding_model(CohereEmbeddingAdapter(client=object())) == (
        "CohereEmbeddingAdapter:embed-v4.0"
    )
    assert describe_embedding_model(OpenAIEmbeddingAdapter(client=object())) == (
        "OpenAIEmbeddingAdapter:text-embedding-3-small"
    )
    assert describe_embedding_model(OllamaEmbeddingAdapter(client=object())) == (
        "OllamaEmbeddingAdapter:nomic-embed-text"
    )
    assert describe_embedding_model(
        SentenceTransformersEmbeddingAdapter(model=object(), model_name="all-MiniLM-L6-v2")
    ) == "SentenceTransformersEmbeddingAdapter:all-MiniLM-L6-v2"
    # Named models, and the embedding-free identity.
    assert describe_embedding_model(
        CohereEmbeddingAdapter(client=object(), model="embed-english-v3.0")
    ) == "CohereEmbeddingAdapter:embed-english-v3.0"
    assert describe_embedding_model(None) == "none"
    assert resolve_embedding_identity(None) == "none"
    assert resolve_embedding_identity(CustomEmbedder()) == "CustomEmbedder"
    assert resolve_embedding_identity(CustomEmbedder(), "acme:embed-v1") == "acme:embed-v1"


def test_describe_embedding_model_attribute_precedence_is_pinned():
    class Both:
        model_name = "from-model-name"
        model = "from-model"

    class BlankName:
        model_name = "   "
        model = " fallback "

    assert describe_embedding_model(Both()) == "Both:from-model-name"
    assert describe_embedding_model(BlankName()) == "BlankName:fallback"


# --- setup() plumbing and the persistent index cache (ADR-0017) ---------------------------------


@pytest.fixture
def custom_provider(monkeypatch):
    """setup() building a custom provider with no model name, counting calls."""
    model = CustomEmbedder()
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", lambda **kwargs: model)
    return model


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text(
        "The harbour ferry is refunded when weather cancels the crossing.\n\n"
        "Coffee filters and ceramic cups for the morning brew.\n",
        encoding="utf-8",
    )
    return path


def _setup(doc, cache, **kwargs):
    kwargs.setdefault("llm_provider", None)
    kwargs.setdefault("embedding_provider", "ollama")
    return setup(doc, cache_dir=cache, **kwargs)


def test_setup_cache_identity_gates_the_persistent_index(doc, tmp_path, custom_provider):
    cache = tmp_path / "cache"
    cold = _setup(doc, cache, embedding_cache_id="acme:embed-v1")
    assert cold.embedding_model_id == "acme:embed-v1"
    assert cold.ingestion_diagnostics["index_cache"]["hit"] is False
    assert cold.ingestion_diagnostics["index_cache"]["saved"] is True
    embedded = cold.indexing_diagnostics["embedded_records"]
    assert embedded > 0
    calls_after_cold = list(custom_provider.call_sizes)

    # Same identity: persistent index hit, nothing embedded, not even a probe.
    warm = _setup(doc, cache, embedding_cache_id="acme:embed-v1")
    assert warm.ingestion_diagnostics["index_cache"]["hit"] is True
    assert custom_provider.call_sizes == calls_after_cold

    # Changed identity: the persistent index is not served and the embedding
    # manifest (in cache_dir) does not match either, so records re-embed.
    switched = _setup(doc, cache, embedding_cache_id="acme:embed-v2")
    diag = switched.ingestion_diagnostics["index_cache"]
    assert diag["hit"] is False
    assert "configuration" in diag["reason"]
    assert switched.indexing_diagnostics["embedded_records"] == embedded
    assert switched.indexing_diagnostics["reused_records"] == 0
    assert "acme:embed-v1" in switched.indexing_diagnostics["cache_invalidated_reason"]

    # The new identity hits again; dropping the identity does not fall back
    # to sharing the entry saved under an explicit identity.
    assert _setup(doc, cache, embedding_cache_id="acme:embed-v2").ingestion_diagnostics[
        "index_cache"
    ]["hit"] is True
    unnamed = _setup(doc, cache)
    assert unnamed.embedding_model_id == "CustomEmbedder"
    assert unnamed.ingestion_diagnostics["index_cache"]["hit"] is False
    assert unnamed.indexing_diagnostics["reused_records"] == 0


def test_index_cache_config_has_no_cache_id_key_when_unused(doc, tmp_path, custom_provider):
    # Backward compatibility: an entry saved without embedding_cache_id must
    # keep the exact fingerprint config shape entries had before the option
    # existed, or every existing persistent index would miss once on upgrade.
    cache = tmp_path / "cache"
    engine = _setup(doc, cache)
    entry = json.loads(
        (cache / f"{engine.ingestion_diagnostics['index_cache']['path'].split('/')[-1]}")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert entry["fingerprint"]["config"]["embedding"] == {
        "provider": "ollama",
        "model_name": None,
        "base_url": None,
    }
    # And it still hits on the next setup(), as it did before.
    assert _setup(doc, cache).ingestion_diagnostics["index_cache"]["hit"] is True
