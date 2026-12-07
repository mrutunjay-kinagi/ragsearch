"""
duckdb is an optional extra (#148): ``pip install 'ragsearch[sql]'``.

These run with and without the extra: the base install must not import duckdb, must keep working
without it, and must say how to install it when the SQL tool is asked for.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch import sql as sql_module
from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.errors import MissingOptionalDependencyError, RagSearchError
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
LOCK = (REPO_ROOT / "poetry.lock").read_text(encoding="utf-8")
INSTALL_HINT = "pip install 'ragsearch[sql]'"


@pytest.fixture
def without_duckdb(monkeypatch):
    """Make ``import duckdb`` fail, as in a base install without the extra."""
    for name in [name for name in sys.modules if name == "duckdb" or name.startswith(("duckdb.", "_duckdb"))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "duckdb", None)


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


def test_missing_extra_raises_the_optional_dependency_error_with_the_install_hint(without_duckdb, claims):
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(INSTALL_HINT)) as missing:
        sql_module.import_duckdb()
    with pytest.raises(MissingOptionalDependencyError, match=re.escape(INSTALL_HINT)):
        sql_module.run_readonly_query(claims.data, "SELECT 1")

    assert isinstance(missing.value, (RagSearchError, ImportError))


def test_toolkit_refuses_include_sql_without_the_extra(without_duckdb, claims):
    with pytest.raises(ValueError, match=re.escape(INSTALL_HINT)) as refused:
        claims.as_tools(include_sql=True)

    assert "include_sql=True is not available" in str(refused.value)


def test_toolkit_without_sql_does_not_need_the_extra(without_duckdb, claims):
    toolkit = claims.as_tools()

    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep"]
    assert toolkit.call("search", {"query": "water"})["results"]
    assert toolkit.call("query_table", {"sql": "SELECT 1"})["error"]["type"] == "unknown_tool"


def test_importing_ragsearch_does_not_import_duckdb():
    code = (
        "import sys\n"
        "import ragsearch, ragsearch.setup, ragsearch.engine, ragsearch.tools, ragsearch.sql, ragsearch.mcp_server\n"
        "assert 'duckdb' not in sys.modules, 'duckdb was imported eagerly'\n"
    )
    env = {"PYTHONPATH": str(REPO_ROOT / "libs"), "PATH": "", "OPENBLAS_NUM_THREADS": "1"}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    completed = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)

    assert completed.returncode == 0, completed.stderr


def test_sql_extra_is_declared_and_optional():
    extras = PYPROJECT.split("[tool.poetry.extras]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^sql = \["duckdb"\]$', extras, re.MULTILINE), extras
    assert re.search(r"^duckdb = \{version = \"[^\"]+\", optional = true\}$", PYPROJECT, re.MULTILINE)


def test_lock_has_one_optional_duckdb_with_wheels_for_every_supported_python():
    blocks = [block for block in LOCK.split("[[package]]")[1:] if re.search(r'^name = "duckdb"$', block, re.MULTILINE)]

    assert len(blocks) == 1
    assert "optional = true" in blocks[0]
    assert {"310", "311", "312", "313", "314"} <= set(re.findall(r"-cp(3\d+)-", blocks[0]))
    assert re.search(r'^sql = \["duckdb"\]$', LOCK.split("[extras]", 1)[1], re.MULTILINE)
