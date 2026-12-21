# Examples

Three runnable examples. Each runs offline with no API key by default,
and each is smoke-tested in the test suite (`libs/tests/test_examples.py`),
so what is printed here is what the code does.

Install the core library first:

```bash
pip install ragsearch
```

| Example | What it shows | Run |
|---|---|---|
| [folder_cited_search.py](./folder_cited_search.py) | A folder of documents as one index, embedding-free: cited keyword search and grep, every result naming its file | `python examples/folder_cited_search.py` |
| [csv_agent_tools.py](./csv_agent_tools.py) | `engine.as_tools()` over a CSV: Anthropic and OpenAI tool definitions, the dispatcher, budgets and usage, driven by a scripted fake model | `python examples/csv_agent_tools.py` |
| [mcp_client_config.py](./mcp_client_config.py) | Ready-to-paste MCP configuration for Claude Code and Claude Desktop, verification steps, and an offline check of the tools the server serves. Needs `pip install 'ragsearch[mcp]'` for the server itself | `python examples/mcp_client_config.py /absolute/path/to/claims.csv` |

Each script also accepts your own file or folder as an argument; see the
docstring at the top of each one. With no argument they use small sample
data written to a temporary folder, so they leave nothing behind.

All three default to the embedding-free engine
(`embedding_provider=None`): keyword (BM25) search and grep only, no key,
no model download, nothing leaving your machine. Keyword search matches
whole words. To search by meaning, configure an embedding provider
(Cohere, OpenAI, Ollama or local sentence-transformers); to have an LLM
write cited answers, configure an LLM provider and call
`engine.answer(...)`. The [quickstart](../docs/quickstart.md),
[agent tools guide](../docs/agent-tools.md) and
[MCP server guide](../docs/mcp-server.md) cover those paths in full.
