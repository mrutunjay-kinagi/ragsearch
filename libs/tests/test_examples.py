"""Smoke tests for examples/: each script runs offline, no API key.

The examples are adoption assets, so they are tested the way a new user
runs them: as subprocesses with the provider keys removed from the
environment, checking the output a reader is promised in examples/README.md.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"


def run_example(name, *args):
    env = {k: v for k, v in os.environ.items()
           if k not in {"COHERE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}}
    # Make the in-repo package importable the way an installed one would be.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "libs"), str(REPO), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / name), *args],
        capture_output=True, text=True, timeout=120, cwd=REPO, env=env,
    )
    assert result.returncode == 0, f"{name} failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


def test_folder_cited_search_example():
    out = run_example("folder_cited_search.py")
    assert "Indexed 3 files" in out
    assert "policies/home-cover.md" in out
    assert "Cited answer" in out
    assert "burst pipe" in out.lower()


def test_csv_agent_tools_example():
    out = run_example("csv_agent_tools.py")
    assert "['search', 'get_record', 'describe_index', 'grep']" in out
    assert "CLM-1002" in out
    assert "Final answer:" in out
    assert '"calls": 4' in out


def test_mcp_client_config_example(tmp_path):
    target = tmp_path / "claims.csv"
    out = run_example("mcp_client_config.py", str(target))
    assert "claude mcp add ragsearch" in out
    assert "ragsearch-mcp" in out
    # The printed Claude Desktop config is valid JSON with an absolute path.
    match = re.search(r"\{\s+\"mcpServers\".*?\n\}", out, re.DOTALL)
    assert match, out
    config = json.loads(match.group(0))
    server = config["mcpServers"]["ragsearch"]
    assert server["command"] == "ragsearch-mcp"
    assert server["args"][0] == str(target)
    assert "Verification steps:" in out
    assert "CLM-1002" in out


def test_langchain_tools_example():
    # Runs with or without langchain-core installed: with it, the
    # StructuredTool is invoked; without it, the script says so and
    # dispatches the same search through the toolkit. Either way the
    # offline result is the burst pipe claim and no key is needed.
    out = run_example("langchain_tools.py")
    assert "['search', 'get_record', 'describe_index', 'grep']" in out
    assert "CLM-1002" in out
    assert "Offline run complete" in out
    assert "--live" in out


def test_openai_agents_tools_example():
    # Same contract as the LangChain example, for the Agents SDK:
    # FunctionTool invocation when openai-agents is installed, a scripted
    # openai_tool_messages dispatch when it is not.
    out = run_example("openai_agents_tools.py")
    assert "['search', 'get_record', 'describe_index', 'grep']" in out
    assert "CLM-1002" in out
    assert "Offline run complete" in out
    assert "--live" in out


def test_finance_cookbook_example():
    # The finance cookbook needs multi-source setup([folder, table]).
    # On a build without it the script must say so plainly (exit 2), not
    # fake a combined index; that state is a skip here, with the reason,
    # until the multi-source workstream lands. With it, the full cited
    # search plus query_table aggregation must run offline. The
    # aggregation needs the sql extra, so jobs without duckdb skip here
    # and the sql jobs (which assert duckdb is importable) run it.
    pytest.importorskip("duckdb", reason="query_table needs ragsearch[sql]")
    env = {k: v for k, v in os.environ.items()
           if k not in {"COHERE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "libs"), str(REPO), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "finance_cookbook.py")],
        capture_output=True, text=True, timeout=120, cwd=REPO, env=env,
    )
    if result.returncode == 2 and "multi-source" in result.stdout:
        pytest.skip(
            "multi-source setup([folder, table]) not in this build yet; "
            f"finance cookbook said: {result.stdout.strip().splitlines()[-2]}"
        )
    assert result.returncode == 0, (
        f"finance_cookbook.py failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "Cited answer" in result.stdout
    assert "warranty provision" in result.stdout.lower()
    assert "avg_close" in result.stdout
    assert "AURL" in result.stdout


def test_examples_readme_lists_every_example():
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    scripts = sorted(p.name for p in EXAMPLES.glob("*.py"))
    assert scripts, "examples/ has no scripts"
    for name in scripts:
        assert name in readme, f"examples/README.md does not list {name}"


@pytest.mark.parametrize("name", ["folder_cited_search.py", "csv_agent_tools.py",
                                  "mcp_client_config.py", "langchain_tools.py",
                                  "openai_agents_tools.py", "finance_cookbook.py"])
def test_examples_default_to_no_key(name):
    source = (EXAMPLES / name).read_text(encoding="utf-8")
    assert "embedding_provider=None" in source
    assert "your-key" not in source or name == "mcp_client_config.py"
