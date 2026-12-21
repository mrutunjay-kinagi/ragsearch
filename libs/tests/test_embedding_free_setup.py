"""
Tests for embedding-free setup (#182): setup(..., embedding_provider=None).

Keyword (BM25) and grep search with no embedding model, no API key, no model download and no
vector index. Semantic and hybrid search fail with a clear error, never a silent keyword fallback.
Everything runs offline with no keys; the MCP tests here use build_toolkit(), which needs no
``mcp`` extra.
"""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch import mcp_server
from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.errors import EmbeddingsNotConfiguredError, LLMNotConfiguredError, RagSearchError
from libs.ragsearch.setup import setup
from libs.tests.fakes import CannedLLMClient

REPO_ROOT = Path(__file__).resolve().parents[2]
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

CLAIMS = (
    "claim_id,policy_type,status,description\n"
    'CLM-1001,auto,approved,"Rear-end collision; bumper and trunk damage."\n'
    'CLM-1002,home,under review,"Burst pipe flooded the kitchen ceiling."\n'
    'CLM-1003,auto,denied,"Windshield cracked by road debris; no glass coverage."\n'
)


@pytest.fixture
def claims_path(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text(CLAIMS, encoding="utf-8")
    return path


def _setup(path, **kwargs):
    kwargs.setdefault("llm_provider", None)
    kwargs.setdefault("embedding_provider", None)
    return setup(path, **kwargs)


# --- Setup ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("embedding_provider", [None, "none", "None", " NONE "])
def test_embedding_free_setup_needs_no_key_and_no_model(claims_path, tmp_path, monkeypatch, embedding_provider):
    def refuse(**kwargs):
        raise AssertionError("no embedding model may be built")

    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", refuse)
    monkeypatch.chdir(tmp_path)

    engine = _setup(claims_path, embedding_provider=embedding_provider)

    assert engine.embedding_free is True
    assert engine.embedding_model is None and engine.vector_db is None
    assert engine.embedding_model_id == "none"
    assert engine.llm_client is None
    assert engine.search_mode == "keyword"
    assert engine.indexing_diagnostics["total_records"] == 3
    assert engine.indexing_diagnostics["embedded_records"] == 0
    assert engine.indexing_diagnostics["embedding_free"] is True
    # Nothing is cached, so no embeddings directory is created.
    assert not (tmp_path / "embeddings").exists()


def test_embedding_free_setup_on_a_document(claims_path, tmp_path):
    handbook = tmp_path / "handbook.md"
    handbook.write_text(
        "# Handbook\n\nThe harbour office opens at dawn. "
        "Ferry tickets are refunded when the crossing is cancelled for weather.\n",
        encoding="utf-8",
    )

    engine = _setup(handbook)

    results = engine.search("ferry tickets refunded", top_k=2)
    assert results and "Ferry tickets" in results[0]["citation"]["excerpt"]
    assert results[0]["matched_by"] == ["keyword"]
    toolkit = engine.as_tools()
    assert toolkit.call("grep", {"pattern": "harbour office"})["total_matches"] == 1
    assert toolkit.call("describe_index")["kind"] == "document"


@pytest.mark.parametrize(
    "options",
    [
        {"use_chromadb": True, "chromadb_sqlite_path": "x", "chromadb_collection_name": "y"},
        {"embedding_model_name": "embed-v4.0"},
        {"embedding_api_key": "some-key"},
        {"embedding_base_url": "http://localhost:11434"},
    ],
)
def test_embedding_free_setup_rejects_options_that_need_embeddings(claims_path, options):
    with pytest.raises(ValueError, match="embedding-free"):
        _setup(claims_path, **options)


@pytest.mark.parametrize("search_mode", ["semantic", "hybrid"])
def test_embedding_free_setup_rejects_a_semantic_default(claims_path, search_mode):
    with pytest.raises(EmbeddingsNotConfiguredError, match="embedding_provider=None"):
        _setup(claims_path, search_mode=search_mode)


def test_embedding_free_setup_accepts_an_explicit_keyword_default(claims_path):
    assert _setup(claims_path, search_mode="keyword").search_mode == "keyword"


def test_an_unknown_embedding_provider_is_still_rejected(claims_path):
    with pytest.raises(RuntimeError, match="Unsupported embedding provider"):
        _setup(claims_path, embedding_provider="fuzzy")


# --- Search ---------------------------------------------------------------------------------------


def test_keyword_search_is_the_default_and_carries_citations(claims_path):
    engine = _setup(claims_path)

    results = engine.search("burst pipe kitchen", top_k=2)

    assert [result["metadata"]["claim_id"] for result in results] == ["CLM-1002"]
    assert results[0]["matched_by"] == ["keyword"]
    assert results[0]["keyword_score"] > 0
    assert "similarity" not in results[0]
    assert results[0]["citation"]["record_id"] == 1
    # Exact identifiers work the same way.
    assert engine.search("CLM-1003", top_k=1)[0]["metadata"]["claim_id"] == "CLM-1003"
    assert engine.search("burst pipe", top_k=1, mode="keyword")[0]["metadata"]["claim_id"] == "CLM-1002"


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_semantic_and_hybrid_fail_clearly_never_silently(claims_path, mode):
    engine = _setup(claims_path)

    with pytest.raises(EmbeddingsNotConfiguredError) as error:
        engine.search("water damage", mode=mode)

    assert isinstance(error.value, RagSearchError)
    message = str(error.value)
    assert f"mode={mode!r}" in message
    assert "embedding_provider=None" in message
    assert "mode='keyword'" in message
    assert "sentence_transformers" in message, "the error says how to enable embeddings"


def test_answer_without_an_llm_fails_clearly(claims_path):
    engine = _setup(claims_path)

    with pytest.raises(LLMNotConfiguredError, match="llm_provider=None"):
        engine.answer("Why was the windshield claim denied?")


def test_answer_with_an_llm_uses_keyword_retrieval(claims_path, monkeypatch):
    llm = CannedLLMClient("Denied for lack of glass coverage [1].")
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(ragsearch_setup_module, "create_llm_client", lambda **kwargs: llm)

    engine = setup(claims_path, "llm-key", embedding_provider=None)

    assert engine.embedding_free is True and engine.search_mode == "keyword"
    result = engine.answer("windshield cracked glass coverage", top_k=1)
    assert result["answer"] == "Denied for lack of glass coverage [1]."
    assert result["citations"][0]["record_id"] == 2
    assert "Windshield cracked" in llm.prompts[0]


def test_engine_built_directly_without_an_embedding_model(tmp_path):
    engine = RagSearchEngine(
        data=pd.DataFrame({"description": ["water damage", "roof leak"]}),
        embedding_model=None,
        llm_client=None,
        vector_db=None,
        save_dir=str(tmp_path / "embeddings"),
    )

    assert engine.embedding_free is True and engine.search_mode == "keyword"
    assert engine.search("roof", top_k=1)[0]["citation"]["record_id"] == 1
    assert not (tmp_path / "embeddings").exists()
    with pytest.raises(EmbeddingsNotConfiguredError):
        RagSearchEngine(
            data=pd.DataFrame({"description": ["water damage"]}),
            embedding_model=None,
            llm_client=None,
            vector_db=None,
            save_dir=str(tmp_path / "embeddings"),
            search_mode="hybrid",
        )


# --- Agent tools ----------------------------------------------------------------------------------


def test_agent_tools_work_embedding_free(claims_path):
    toolkit = _setup(claims_path).as_tools()

    assert toolkit.embedding_free is True
    assert toolkit.search_mode == "keyword"
    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep"]
    assert "keyword-only" in toolkit.specs[0].description
    assert toolkit.specs[0].input_schema["properties"]["mode"]["default"] == "keyword"

    search = toolkit.call("search", {"query": "burst pipe kitchen"})
    assert search["mode"] == "keyword"
    assert search["results"][0]["fields"]["claim_id"] == "CLM-1002"
    assert search["results"][0]["matched_by"] == ["keyword"]

    grep = toolkit.call("grep", {"pattern": "CLM-1003"})
    assert grep["matches"][0]["record_id"] == 2

    record = toolkit.call("get_record", {"record_id": 1})
    assert record["fields"]["claim_id"] == "CLM-1002"

    description = toolkit.call("describe_index")
    assert description["embedding_free"] is True
    assert description["embedding_model"] == "none"
    assert description["search_modes"] == ["keyword"]
    assert description["records"] == 3

    # No embedding request is counted, because none was made.
    assert toolkit.usage["embedding_requests"] == 0


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_agent_tool_semantic_and_hybrid_return_a_structured_error(claims_path, mode):
    toolkit = _setup(claims_path).as_tools()

    result = toolkit.call("search", {"query": "water damage", "mode": mode})

    assert result["error"]["type"] == "embeddings_not_configured"
    assert "embedding_provider=None" in result["error"]["message"]
    assert "mode='keyword'" in result["error"]["hint"]
    assert toolkit.usage["embedding_requests"] == 0


def test_agent_tool_rejects_a_semantic_default_embedding_free(claims_path):
    with pytest.raises(ValueError, match="embedding-free"):
        _setup(claims_path).as_tools(search_mode="hybrid")


def test_weak_keyword_hint_does_not_suggest_hybrid(claims_path):
    toolkit = _setup(claims_path).as_tools()

    result = toolkit.call("search", {"query": "zebra migration"})

    assert result["weak_results"] is True
    assert "hybrid" not in result["hint"]
    assert "grep" in result["hint"]


# --- MCP command ----------------------------------------------------------------------------------


def _parse(*argv):
    return mcp_server._build_parser().parse_args(list(argv))


def test_mcp_first_session_needs_no_key(claims_path, tmp_path, monkeypatch):
    for name in ("COHERE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    toolkit = mcp_server.build_toolkit(_parse(str(claims_path)))

    assert toolkit.embedding_free is True
    assert toolkit.search_mode == "keyword"
    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep"]
    assert toolkit.call("search", {"query": "burst pipe"})["results"][0]["fields"]["claim_id"] == "CLM-1002"
    assert toolkit.call("grep", {"pattern": "CLM-1003"})["total_matches"] == 1
    assert toolkit.call("describe_index")["embedding_free"] is True
    assert not (tmp_path / "embeddings").exists()


def test_mcp_explicit_none_provider(claims_path, monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "a-key-that-must-not-be-used")

    toolkit = mcp_server.build_toolkit(_parse(str(claims_path), "--embedding-provider", "none"))

    assert toolkit.embedding_free is True and toolkit.search_mode == "keyword"


def test_mcp_explicit_provider_without_its_key_still_fails(claims_path, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        mcp_server.build_toolkit(_parse(str(claims_path), "--embedding-provider", "cohere"))


def test_mcp_none_provider_rejects_embedding_options(claims_path):
    with pytest.raises(ValueError, match="embedding-free"):
        mcp_server.build_toolkit(
            _parse(str(claims_path), "--embedding-provider", "none", "--embedding-model", "embed-v4.0")
        )


def test_mcp_semantic_default_embedding_free_is_a_startup_error(claims_path, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="embedding-free"):
        mcp_server.build_toolkit(_parse(str(claims_path), "--search-mode", "semantic"))


# --- Import footprint -----------------------------------------------------------------------------


def test_embedding_free_path_imports_no_torch_faiss_or_provider_sdk(claims_path, tmp_path):
    """A fresh interpreter: setup + keyword search + tools, with the heavy modules absent."""
    code = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "from ragsearch import setup",
            f"engine = setup(Path({str(claims_path)!r}), llm_provider=None, embedding_provider=None)",
            "assert engine.search('burst pipe', top_k=1)[0]['metadata']['claim_id'] == 'CLM-1002'",
            "toolkit = engine.as_tools()",
            "assert toolkit.call('grep', {'pattern': 'CLM-1003'})['total_matches'] == 1",
            "heavy = [name for name in ('torch', 'faiss', 'sentence_transformers', 'cohere', 'flask')"
            " if name in sys.modules]",
            "assert not heavy, heavy",
            "print('ok')",
        ]
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "libs")}
    for name in ("COHERE_API_KEY", "OPENAI_API_KEY"):
        env.pop(name, None)

    completed = subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=str(tmp_path),
        capture_output=True, text=True, timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    assert not (tmp_path / "embeddings").exists()
