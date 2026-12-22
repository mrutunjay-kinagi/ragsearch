"""
Tests for setup() without an LLM key (#79) and for retrieval-only engines (llm_provider=None).
"""

import importlib
from pathlib import Path

import pytest

from libs.ragsearch.errors import LLMNotConfiguredError, RagSearchError
from libs.ragsearch.setup import setup
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

# Patch the module objects: ``libs.ragsearch.setup`` as an attribute path is the setup() function (#91).
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")
ragsearch_engine_module = importlib.import_module("libs.ragsearch.engine")


@pytest.fixture
def providers(monkeypatch):
    """Record how setup() builds its providers, replacing them with offline fakes."""
    calls = {"llm": [], "embedding": [], "cohere_keys": []}

    def fake_cohere_client(api_key=None, **kwargs):
        calls["cohere_keys"].append(api_key)
        return object()

    def fake_create_llm_client(**kwargs):
        calls["llm"].append(kwargs)
        return CannedLLMClient("Canned answer [1].")

    def fake_create_embedding_model(**kwargs):
        calls["embedding"].append(kwargs)
        return KeywordEmbeddingModel(["harbour", "roof"])

    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", fake_cohere_client)
    monkeypatch.setattr(ragsearch_setup_module, "create_llm_client", fake_create_llm_client)
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", fake_create_embedding_model)
    return calls


@pytest.fixture
def data_path(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text("claim_id,description\nC1,harbour claim\nC2,roof claim\n", encoding="utf-8")
    return Path(path)


def _setup(data_path, tmp_path, *args, **kwargs):
    return setup(data_path, *args, embeddings_dir=str(tmp_path / "cache"), **kwargs)


# --- Retrieval-only engines ---------------------------------------------------------------------


@pytest.mark.parametrize("llm_provider", [None, "none", "None"])
def test_retrieval_only_setup_needs_no_llm_and_no_key(data_path, tmp_path, providers, llm_provider):
    engine = _setup(data_path, tmp_path, llm_provider=llm_provider, embedding_provider="sentence_transformers")

    assert engine.llm_client is None
    assert providers["llm"] == [] and providers["cohere_keys"] == []
    assert providers["embedding"][0]["api_key"] is None
    assert engine.search("harbour", top_k=1)[0]["metadata"]["claim_id"] == "C1"


def test_answer_on_a_retrieval_only_engine_raises_before_searching(data_path, tmp_path, providers):
    engine = _setup(data_path, tmp_path, llm_provider=None, embedding_provider="sentence_transformers")
    events_before = len(engine.observability_events)

    with pytest.raises(LLMNotConfiguredError, match="llm_provider=None") as error:
        engine.answer("harbour")

    assert isinstance(error.value, RagSearchError)
    assert "search() still works" in str(error.value)
    assert len(engine.observability_events) == events_before, "no search may run for an answer that cannot finish"


def test_retrieval_only_with_a_keyed_embedding_provider_uses_embedding_api_key(data_path, tmp_path, providers):
    engine = _setup(data_path, tmp_path, llm_provider=None, embedding_api_key="cohere-embed-key")

    assert engine.llm_client is None
    assert providers["cohere_keys"] == ["cohere-embed-key"]
    assert providers["embedding"][0]["api_key"] == "cohere-embed-key"


def test_retrieval_only_with_a_keyed_embedding_provider_and_no_key_is_rejected(data_path, tmp_path, providers):
    with pytest.raises(ValueError, match="embedding_provider 'cohere' needs an API key: pass embedding_api_key"):
        _setup(data_path, tmp_path, llm_provider=None)
    # A key passed as llm_api_key is not silently reused when there is no LLM.
    with pytest.raises(ValueError, match="pass embedding_api_key"):
        _setup(data_path, tmp_path, "some-key", llm_provider=None)
    assert providers["cohere_keys"] == [] and providers["embedding"] == []


def test_web_answer_route_reports_a_retrieval_only_engine(data_path, tmp_path, providers, monkeypatch):
    # engine.run() is the optional 'web' extra; without Flask this test skips, and
    # test_optional_web_cohere.py covers the missing-extra error.
    pytest.importorskip("flask", reason="the web extra is not installed")
    started = []

    class RecordingThread:
        def __init__(self, target=None, kwargs=None, **_):
            self.target = target

        def start(self):
            started.append(self)

    monkeypatch.setattr(ragsearch_engine_module.threading, "Thread", RecordingThread)
    engine = _setup(data_path, tmp_path, llm_provider=None, embedding_provider="sentence_transformers")
    engine.run()
    client = started[0].target.__self__.test_client()

    answer = client.post("/answer", json={"query": "harbour claim"})
    query = client.post("/query", json={"query": "harbour claim", "top_k": 1})

    assert answer.status_code == 501 and "llm_provider=None" in answer.get_json()["error"]
    assert query.status_code == 200 and query.get_json()["results"][0]["claim_id"] == "C1"


# --- llm_api_key is optional (#79) --------------------------------------------------------------


def test_fully_local_ollama_setup_needs_no_key(data_path, tmp_path, providers):
    engine = _setup(data_path, tmp_path, llm_provider="ollama", embedding_provider="ollama")

    assert providers["llm"][0]["provider"] == "ollama" and providers["llm"][0]["api_key"] is None
    assert providers["embedding"][0]["api_key"] is None
    assert engine.answer("harbour", top_k=1)["answer"] == "Canned answer [1]."


def test_ollama_llm_with_a_keyed_embedding_provider_and_no_key_is_rejected(data_path, tmp_path, providers):
    with pytest.raises(ValueError, match="embedding_provider 'cohere' needs an API key: pass embedding_api_key"):
        _setup(data_path, tmp_path, llm_provider="ollama")


@pytest.mark.parametrize("llm_provider", ["cohere", "openai"])
@pytest.mark.parametrize("key", [None, ""])
def test_a_keyed_llm_provider_without_a_key_is_rejected_with_the_retrieval_only_hint(
    data_path, tmp_path, providers, llm_provider, key
):
    with pytest.raises(ValueError) as error:
        _setup(data_path, tmp_path, key, llm_provider=llm_provider, embedding_provider="sentence_transformers")

    assert f"llm_api_key is required for llm_provider '{llm_provider}'" in str(error.value)
    assert "llm_provider=None" in str(error.value)
    assert providers["llm"] == []


def test_positional_key_calls_are_unchanged(data_path, tmp_path, providers):
    engine = _setup(data_path, tmp_path, "cohere-key")

    assert providers["cohere_keys"] == ["cohere-key"]
    assert providers["llm"][0]["api_key"] == "cohere-key"
    assert providers["embedding"][0]["api_key"] == "cohere-key"
    assert engine.answer("harbour", top_k=1)["answer"] == "Canned answer [1]."


def test_setup_accepts_the_path_as_text(data_path, tmp_path, providers):
    # setup("claims.csv") used to raise TypeError: data_path must be Path object, got str.
    engine = _setup(str(data_path), tmp_path, llm_provider=None, embedding_provider="sentence_transformers")

    assert engine.search("roof", top_k=1)[0]["metadata"]["claim_id"] == "C2"
    with pytest.raises(TypeError, match="str or pathlib.Path"):
        _setup(123, tmp_path, llm_provider=None, embedding_provider="sentence_transformers")
