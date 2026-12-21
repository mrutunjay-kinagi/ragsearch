"""
MCP Registry listing assets: server.json, the README ownership marker, and the
console scripts a registry install launches.

The official MCP Registry stores metadata only. It verifies that the publisher
owns the namespace in the server name and that the PyPI package claims the same
name, through an ``mcp-name:`` line in the README that becomes the PyPI
description. Clients then launch the package with uvx, running an executable
named after the package, so the ``ragsearch`` alias script must exist alongside
``ragsearch-mcp``. These tests keep the three files agreeing with each other;
they do not check that the version in server.json is on PyPI yet, because the
listing is prepared before the release and published after it (see
.github/maintainer-mcp-registry.md).
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_JSON = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_server_json_has_the_required_fields_within_the_schema_limits():
    # Schema: https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json
    assert SERVER_JSON["$schema"].endswith("/server.schema.json")
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", SERVER_JSON["name"])
    assert 1 <= len(SERVER_JSON["description"]) <= 100
    assert SERVER_JSON["version"]
    assert not re.search(r"[\^~>=<*]", SERVER_JSON["version"]), "version ranges are rejected"


def test_readme_carries_the_ownership_marker_for_the_server_name():
    # The marker value must equal the server name exactly, with a boundary after
    # it (whitespace, a newline or the closing HTML comment), not punctuation.
    assert re.search(rf"mcp-name: {re.escape(SERVER_JSON['name'])}(?=[\s]|-->)", README)


def test_package_entry_is_the_no_key_pypi_install_over_stdio():
    (package,) = SERVER_JSON["packages"]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == "ragsearch"
    assert package["registryBaseUrl"] == "https://pypi.org"
    assert package["transport"] == {"type": "stdio"}
    assert package["runtimeHint"] == "uvx"
    # The mcp extra alone: no Cohere SDK, so the registry install needs no key.
    (runtime_argument,) = package["runtimeArguments"]
    assert runtime_argument["name"] == "--from"
    assert runtime_argument["value"] == f"ragsearch[mcp]=={SERVER_JSON['version']}"
    assert package["version"] == SERVER_JSON["version"]
    (data_path,) = package["packageArguments"]
    assert data_path["type"] == "positional" and data_path["isRequired"] is True


def test_both_console_scripts_point_at_the_mcp_entry_point():
    scripts = PYPROJECT.split("[tool.poetry.scripts]", 1)[1].split("\n[tool.", 1)[0]
    assert 'ragsearch-mcp = "ragsearch.mcp_server:main"' in scripts
    # Named after the package, because that is the executable uvx looks for.
    assert re.search(r'^ragsearch = "ragsearch\.mcp_server:main"$', scripts, re.MULTILINE)
