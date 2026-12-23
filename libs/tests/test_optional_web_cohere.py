"""
flask and cohere are optional extras: ``pip install 'ragsearch[web]'`` for the web
interface (``engine.run()``) and ``pip install 'ragsearch[cohere]'`` for the Cohere
provider.

The base install must import and work without either, and must say how to install
the extra when the feature is asked for. Cohere is still the default embedding and
LLM provider in ``setup()``, so a default ``setup()`` call without the extra is the
important error path: it must name the install command, not fail with a bare
``ModuleNotFoundError``.

Absence is simulated by putting ``None`` in ``sys.modules`` (the same trick as
test_optional_chromadb.py / test_optional_sql.py), because the development venv
has both packages installed. The subprocess test proves neither is imported
eagerly even when present.
"""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch._optional import import_cohere_client, import_flask
from libs.ragsearch.embedding_models import create_embedding_model
from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.errors import EmbeddingsNotConfiguredError, MissingOptionalDependencyError, RagSearchError
from libs.ragsearch.llm_clients import create_llm_client
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import KeywordEmbeddingModel

# Patch the module object: ``libs.ragsearch.setup`` as an attribute path is the setup() function (#91).
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
LOCK = (REPO_ROOT / "poetry.lock").read_text(encoding="utf-8")
WEB_HINT = "pip install 'ragsearch[web]'"
COHERE_HINT = "pip install 'ragsearch[cohere]'"


def _hide(monkeypatch, package):
    """Make ``import <package>`` fail, as in a base install without the extra."""
    for name in [name for name in sys.modules if name == package or name.startswith(package + ".")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, package, None)


@pytest.fixture
def without_flask(monkeypatch):
    _hide(monkeypatch, "flask")


@pytest.fixture
def without_cohere(monkeypatch):
    _hide(monkeypatch, "cohere")
    # The normal state: no injected fake client, so setup() must import the SDK itself.
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", None)


@pytest.fixture
def claims(tmp_path):
    data = pd.DataFrame({"claim_id": ["CLM-1", "CLM-2"], "description": ["water damage", "cracked windshield"]})
    return RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(["water", "windshield"]),
        llm_client=None,
        vector_db=VectorDB(embedding_dim=3),
        save_dir=str(tmp_path / "embeddings"),
        file_name="claims.csv",
    )


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text("claim_id,description\nC1,roof claim\n", encoding="utf-8")
    return path


def test_importing_ragsearch_imports_neither_flask_nor_cohere(tmp_path):
    code = (
        "import sys\n"
        "import ragsearch, ragsearch.setup, ragsearch.engine, ragsearch.embedding_models, "
        "ragsearch.llm_clients, ragsearch.mcp_server, ragsearch.tools\n"
        "from ragsearch import setup, RagSearchEngine\n"
        "assert 'flask' not in sys.modules, 'flask was imported eagerly'\n"
        "assert 'cohere' not in sys.modules, 'cohere was imported eagerly'\n"
    )
    env = {"PYTHONPATH": str(REPO_ROOT / "libs"), "PATH": "", "OPENBLAS_NUM_THREADS": "1"}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr


def test_engine_search_and_tools_work_without_flask_or_cohere(without_flask, without_cohere, claims):
    assert claims.search("water damage", top_k=1)[0]["metadata"]["claim_id"] == "CLM-1"
    toolkit = claims.as_tools()
    assert "CLM-2" in str(toolkit.call("grep", {"pattern": "CLM-2"})["matches"][0])


def test_run_without_the_web_extra_raises_a_clear_error(without_flask, claims):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(WEB_HINT)) as missing:
        claims.run()

    assert isinstance(missing.value, (RagSearchError, ImportError))
    # Argument validation still comes first: a bad port is a ValueError either way.
    with pytest.raises(ValueError, match="port must be"):
        claims.run(port=0)


def test_create_app_and_serve_without_the_web_extra_raise_a_clear_error(without_flask, claims):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(WEB_HINT)):
        claims.create_app()
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(WEB_HINT)):
        claims.serve()
    # Argument validation still comes first: a bad port is a ValueError either way.
    with pytest.raises(ValueError, match="port must be"):
        claims.serve(port=0)


def test_import_flask_without_the_extra_raises_a_clear_error(without_flask):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(WEB_HINT)):
        import_flask()


def test_default_setup_without_the_cohere_extra_raises_a_clear_error(without_cohere, csv_path, tmp_path):
    # Cohere is the default provider, so this is what a base-install user who follows
    # the old quickstart (pip install ragsearch, then setup(path, key)) now hits.
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(COHERE_HINT)) as missing:
        setup(csv_path, llm_api_key="test-key", embeddings_dir=str(tmp_path / "cache"))

    assert isinstance(missing.value, (RagSearchError, ImportError))
    assert "default" in str(missing.value)


def test_cohere_embedding_only_setup_without_the_extra_raises_a_clear_error(without_cohere, csv_path, tmp_path):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(COHERE_HINT)):
        setup(
            csv_path,
            llm_provider=None,
            embedding_provider="cohere",
            embedding_api_key="test-key",
            embeddings_dir=str(tmp_path / "cache"),
        )


def test_cohere_factories_without_the_extra_raise_a_clear_error(without_cohere):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(COHERE_HINT)):
        import_cohere_client()
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(COHERE_HINT)):
        create_embedding_model(provider="cohere", api_key="test-key")
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(COHERE_HINT)):
        create_llm_client(provider="cohere", api_key="test-key")


def test_web_and_cohere_extras_are_declared_and_optional():
    extras = PYPROJECT.split("[tool.poetry.extras]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^web = \["flask"\]$', extras, re.MULTILINE), extras
    assert re.search(r'^cohere = \["cohere"\]$', extras, re.MULTILINE), extras
    assert re.search(r'^flask = \{version = "[^"]+", optional = true\}$', PYPROJECT, re.MULTILINE)
    assert re.search(r'^cohere = \{version = "[^"]+", optional = true\}$', PYPROJECT, re.MULTILINE)


def test_lock_marks_flask_and_cohere_optional():
    for name in ("flask", "cohere"):
        blocks = [block for block in LOCK.split("[[package]]")[1:] if re.search(rf'^name = "{name}"$', block, re.MULTILINE)]
        assert len(blocks) == 1, name
        assert "optional = true" in blocks[0], name
    lock_extras = LOCK.split("[extras]", 1)[1]
    assert re.search(r'^web = \["flask"\]$', lock_extras, re.MULTILINE)
    assert re.search(r'^cohere = \["cohere"\]$', lock_extras, re.MULTILINE)


def test_embedding_free_setup_needs_neither_extra(without_flask, without_cohere, csv_path, tmp_path):
    # The slim base and the embedding-free mode (#182) compose: a base install with no
    # extras and no key still indexes and serves keyword search and grep.
    engine = setup(
        csv_path,
        llm_provider=None,
        embedding_provider=None,
        embeddings_dir=str(tmp_path / "cache"),
    )
    assert engine.search("roof claim", top_k=1)[0]["metadata"]["claim_id"] == "C1"
    with pytest.raises(EmbeddingsNotConfiguredError):
        engine.search("roof claim", mode="semantic")
