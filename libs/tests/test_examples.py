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


def test_examples_readme_lists_every_example():
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    scripts = sorted(p.name for p in EXAMPLES.glob("*.py"))
    assert scripts, "examples/ has no scripts"
    for name in scripts:
        assert name in readme, f"examples/README.md does not list {name}"


@pytest.mark.parametrize("name", ["folder_cited_search.py", "csv_agent_tools.py",
                                  "mcp_client_config.py"])
def test_examples_default_to_no_key(name):
    source = (EXAMPLES / name).read_text(encoding="utf-8")
    assert "embedding_provider=None" in source
    assert "your-key" not in source or name == "mcp_client_config.py"
