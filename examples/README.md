# Examples

Six runnable examples. Each runs offline with no API key by default,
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
| [langchain_tools.py](./langchain_tools.py) | `engine.as_tools()` wrapped as LangChain `StructuredTool` objects from `toolkit.specs`, invoked offline; the live LangChain agent is opt-in with `--live` and needs a provider key. Without `langchain-core` installed it prints the definitions and dispatches through the toolkit instead | `python examples/langchain_tools.py` |
| [openai_agents_tools.py](./openai_agents_tools.py) | `toolkit.openai_tools()` wrapped as OpenAI Agents SDK `FunctionTool` objects, invoked offline; the live agent is opt-in with `--live` and needs `OPENAI_API_KEY`. Without `openai-agents` installed it dispatches a scripted tool call through the toolkit instead | `python examples/openai_agents_tools.py` |
| [finance_cookbook.py](./finance_cookbook.py) | Synthetic finance cookbook: a folder of fictional annual reports plus a prices table in one multi-source index, cited search plus `query_table` aggregation. Needs `pip install 'ragsearch[sql]'`; see [docs/cookbook-finance.md](../docs/cookbook-finance.md) | `python examples/finance_cookbook.py` |

Each script also accepts your own file or folder as an argument; see the
docstring at the top of each one. With no argument they use small sample
data written to a temporary folder, so they leave nothing behind.

All six default to the embedding-free engine
(`embedding_provider=None`): keyword (BM25) search and grep only, no key,
no model download, nothing leaving your machine. Keyword search matches
whole words. To search by meaning, configure an embedding provider
(Cohere, OpenAI, Ollama or local sentence-transformers); to have an LLM
write cited answers, configure an LLM provider and call
`engine.answer(...)`. The [quickstart](../docs/quickstart.md),
[agent tools guide](../docs/agent-tools.md) and
[MCP server guide](../docs/mcp-server.md) cover those paths in full.
