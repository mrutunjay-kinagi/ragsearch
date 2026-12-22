"""
Offline checks for benchmarks/first_run_benchmark.py.

The benchmark itself spawns fresh processes against an installed ragsearch, so
it is not run here. Its counting, summarising and sample-folder code is, with
a tiny fake site-packages. The MCP timing is exercised only where the mcp
extra is installed, against the real server over a temporary folder.
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "benchmarks" / "first_run_benchmark.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("first_run_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_packages_stats_counts_distributions_and_bytes(bench, tmp_path):
    (tmp_path / "ragsearch-0.4.0.dist-info").mkdir()
    (tmp_path / "ragsearch-0.4.0.dist-info" / "METADATA").write_text("x" * 100, encoding="utf-8")
    (tmp_path / "numpy-2.0.0.dist-info").mkdir()
    (tmp_path / "numpy").mkdir()
    (tmp_path / "numpy" / "__init__.py").write_text("y" * 50, encoding="utf-8")

    stats = bench.site_packages_stats(tmp_path)

    assert stats["distributions"] == 2
    assert stats["distribution_names"] == ["numpy", "ragsearch"]
    assert stats["total_bytes"] == 150


def test_summarise_reports_every_run_and_the_median(bench):
    summary = bench.summarise([0.3, 0.1, 0.2])

    assert summary["runs_seconds"] == [0.3, 0.1, 0.2]
    assert summary["median_seconds"] == 0.2
    assert summary["min_seconds"] == 0.1 and summary["max_seconds"] == 0.3
    assert bench.summarise([])["median_seconds"] is None


def test_sample_folder_and_clean_env(bench, tmp_path, monkeypatch):
    folder = bench.write_sample_folder(tmp_path / "docs")

    assert sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.md")) == [
        "guides/claims.md",
        "policies/auto-cover.md",
        "policies/home-cover.md",
    ]
    monkeypatch.setenv("COHERE_API_KEY", "not-a-real-key")
    monkeypatch.setenv("SOME_OTHER_API_KEY", "not-a-real-key")
    env = bench._clean_env()
    assert "COHERE_API_KEY" not in env and "SOME_OTHER_API_KEY" not in env


def test_first_cited_result_embedding_free(bench, tmp_path):
    folder = bench.write_sample_folder(tmp_path / "docs")

    result = bench.time_first_cited(folder, repeats=1)

    assert result["top_result"]["source_path"] == "policies/home-cover.md"
    assert result["median_seconds"] > 0


def test_mcp_start_where_the_extra_is_installed(bench, tmp_path):
    pytest.importorskip("mcp")
    folder = bench.write_sample_folder(tmp_path / "docs")

    result = bench.time_mcp_start(folder, repeats=2)

    assert "search" in result["tools"]
    assert result["cold_initialize_seconds"] > 0
    assert result["warm_initialize"]["runs_seconds"]
    assert result["search_call"]["median_seconds"] > 0
