"""MCP client configuration for ragsearch, plus how to verify it.

Run from the repository root after ``pip install 'ragsearch[mcp]'``:

    python examples/mcp_client_config.py
    python examples/mcp_client_config.py /absolute/path/to/claims.csv
    python examples/mcp_client_config.py /absolute/path/to/contracts

It prints ready-to-paste configuration for Claude Code and for Claude
Desktop (and other clients that read an ``mcpServers`` object), using an
absolute path, because a client starts the server in a working directory
of its own choosing. By default the printed config is embedding-free:
no API key, keyword and grep search only. Uncomment the env block in the
output, and install ``ragsearch[mcp,cohere]``, to search by meaning with
Cohere embeddings instead.

This script also verifies the server end of the config offline: it
builds the same toolkit the server serves, over a small sample CSV, and
calls describe_index and search through the dispatcher. That checks the
tools and result shapes without needing an MCP client. The full guide,
including every server option, is docs/mcp-server.md.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from ragsearch import setup

SAMPLE_CSV = (
    "claim_id,policy_type,status,description\n"
    'CLM-1001,auto,approved,"Rear-end collision; bumper and trunk damage."\n'
    'CLM-1002,home,under review,"Burst pipe flooded the kitchen ceiling."\n'
    'CLM-1003,auto,denied,"Windshield cracked by road debris; no glass coverage."\n'
)


def configs(data_path: Path) -> tuple[str, dict]:
    """Claude Code command and mcpServers JSON for one file or folder."""
    target = str(data_path)
    claude_code = (
        "# Claude Code (embedding-free: no key needed)\n"
        f"claude mcp add ragsearch -- ragsearch-mcp {target} "
        "--embedding-provider none\n"
        "# With Cohere embeddings instead:\n"
        "#   pip install 'ragsearch[mcp,cohere]'\n"
        "#   claude mcp add ragsearch --env COHERE_API_KEY=your-key -- "
        f"ragsearch-mcp {target}"
    )
    desktop = {
        "mcpServers": {
            "ragsearch": {
                "command": "ragsearch-mcp",
                "args": [target, "--embedding-provider", "none"],
                # For Cohere embeddings, drop the two args above, install
                # ragsearch[mcp,cohere], and add:
                # "env": {"COHERE_API_KEY": "your-key"},
            }
        }
    }
    return claude_code, desktop


def verify() -> None:
    """Exercise the tools the MCP server serves, offline, on sample data."""
    with tempfile.TemporaryDirectory(prefix="ragsearch-example-") as tmp:
        csv_path = Path(tmp) / "claims.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        engine = setup(csv_path, llm_provider=None, embedding_provider=None)
        toolkit = engine.as_tools()
        print("Tools the server offers:",
              [tool["name"] for tool in toolkit.anthropic_tools()])
        described = toolkit.call("describe_index", {})
        print("describe_index:", json.dumps(described, default=str)[:400])
        found = toolkit.call("search", {"query": "burst pipe kitchen", "top_k": 1})
        top = found["results"][0]
        print("search 'burst pipe kitchen' top hit:",
              top["fields"]["claim_id"], "|", top["fields"]["description"])


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        data_path = Path(argv[1]).expanduser().resolve()
    else:
        data_path = Path.cwd() / "claims.csv"
        print("No path given, so the config below points at "
              f"{data_path} as a placeholder.\n"
              "Pass your own file or folder: "
              "python examples/mcp_client_config.py /absolute/path/to/data\n")

    claude_code, desktop = configs(data_path)
    print(claude_code)
    print("\n# Claude Desktop and other mcpServers clients")
    print(json.dumps(desktop, indent=2))
    print("\nVerification steps:")
    print("1. pip install 'ragsearch[mcp]'  (add ,cohere for embeddings)")
    print("2. Paste the config above, restart the client, and check the")
    print("   ragsearch server is listed with search, get_record,")
    print("   describe_index and grep tools.")
    print("3. Ask the client: 'Use ragsearch to describe the index, then")
    print("   search for burst pipe.' A cited record should come back.")
    print("4. If startup fails, the server prints one line starting")
    print("   'ragsearch-mcp:' to stderr; clients show it in their MCP log.")
    print("\nOffline check of the same tools, on sample data:")
    verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
