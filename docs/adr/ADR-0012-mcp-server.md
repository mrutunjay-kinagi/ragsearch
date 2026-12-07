# ADR-0012: MCP server over the agent toolkit

- Status: accepted (2026-12-07). Implemented in 0.3.0.
- Date: 2026-12-07
- Related issues: #145, #139, #79

## Context

The agent toolkit (ADR-0011) serves applications that call a model API themselves. Coding agents and desktop assistants instead load tools from Model Context Protocol servers. Without a server, their users cannot point them at a file and search it.

## Decision

1. **A thin translation layer.** `ragsearch.mcp_server` maps MCP `tools/list` to `toolkit.specs` and `tools/call` to `toolkit.call()`. Tool names, schemas, the per-call token cap and the error objects stay defined in one place, the toolkit.
2. **An optional extra.** `pip install 'ragsearch[mcp]'` installs the `mcp` package, version 2. The base install is unchanged. Without the extra, the command and `build_server()` fail with the install hint.
3. **The SDK's low-level `Server`, not its decorator API.** The toolkit already has JSON Schemas and a dispatcher; the low-level server accepts both as they are. The decorator API would derive schemas from Python signatures and duplicate the definitions.
4. **Stdio only.** It is what local clients launch. HTTP needs authentication and deployment decisions that are out of scope here.
5. **Retrieval-only by default.** The agent on the other side is the LLM. `--llm-provider` opts in to the `answer` tool. This depends on retrieval-only `setup()` (#79).
6. **Keys from the environment only.** Command-line arguments are visible in process listings and client configuration is often shared, so there is no option that takes a key value; `--*-api-key-env` names a variable.
7. **Errors keep their structure.** A toolkit error is returned as the tool result with `isError` set, not as a protocol error, so the model sees the type and hint.
8. **Calls run one at a time in a worker thread.** The toolkit is not thread-safe, and embedding requests block.
9. **`--engine-factory module.function`** serves an engine built in Python, so the command does not need an option for every `setup()` parameter.

## Alternatives considered

- **Supporting version 1 of the `mcp` package as well.** Version 2 changed the server API. Supporting both doubles the code and the test matrix for a new feature with no existing users.
- **Exposing documents as MCP resources.** Clients differ in how they surface resources to the model; tools work everywhere. Can be added later.
- **Session budgets as command options.** A server process outlives one conversation, so a call or token budget would run out at an arbitrary point. The per-call cap is kept.

## Consequences

- The lock file gains the `mcp` dependency tree. `starlette` and `pycparser` are locked at two versions (Python 3.10 and 3.11+), which the packaging test now allows.
- CI needs a job that installs the extra; the MCP tests skip without it.
- Tool behaviour changes go in the toolkit and reach MCP clients without further work.
