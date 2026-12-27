"""
MCP server: serve a ragsearch index to MCP clients over stdio (#145).

    pip install 'ragsearch[mcp,cohere]'
    ragsearch-mcp ./claims.csv

With no API key in the environment that first session is embedding-free (#182): keyword and grep
search only, no account, no key and no model download, and the cohere extra is not needed for it.
With COHERE_API_KEY set it uses Cohere embeddings as before; --embedding-provider picks a provider
explicitly (none, cohere, openai, ollama or sentence_transformers).

The path can also be a folder of documents, or several paths, which are
indexed as one engine (ADR-0016, ADR-0019): ``ragsearch-mcp ./contracts/``
or ``ragsearch-mcp ./contracts/ ./claims.csv ./regions.csv``, mixing
documents, a folder and tables. With several paths including a table,
``query_table`` is offered automatically when the sql extra is installed;
a single path behaves exactly as before, with ``--sql`` opting in.

The cohere extra is for the default Cohere embedding provider, whose SDK is not
in the base install; with another embedding provider, or embedding-free, 'ragsearch[mcp]' is enough.

The server exposes the tools of ``ragsearch.tools.RagSearchToolkit`` (search, get_record,
describe_index, grep, and answer when an LLM is configured). Tool schemas, the per-call token cap and the
structured errors are the toolkit's; this module only translates between MCP and ``toolkit.call()``.

It is built on version 2 of the ``mcp`` package, an optional extra.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

from .errors import MissingOptionalDependencyError, RagSearchError

logger = logging.getLogger(__name__)


def _package_version() -> str:
    """The installed ragsearch version, for the MCP handshake's serverInfo.

    Read from package metadata so it cannot drift from pyproject.toml; an
    uninstalled source tree reports an empty version rather than guessing.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ragsearch")
    except PackageNotFoundError:
        return ""

# Environment variables read for provider API keys when no --*-api-key-env option names another.
DEFAULT_KEY_ENV = {"cohere": "COHERE_API_KEY", "openai": "OPENAI_API_KEY"}


def import_mcp():
    """Import the optional ``mcp`` package (version 2 or newer), with a clear error if it is missing."""
    try:
        import mcp
        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "The MCP server needs the optional 'mcp' extra, which is not installed. "
            "Install it with: pip install 'ragsearch[mcp]'",
            cause=exc,
        ) from exc
    if "input_schema" not in getattr(types.Tool, "model_fields", {}):
        raise MissingOptionalDependencyError(
            "The MCP server needs version 2 or newer of the 'mcp' package; an older one is installed. "
            "Upgrade it with: pip install --upgrade 'ragsearch[mcp]'"
        )
    return mcp, types, Server, stdio_server


def build_server(toolkit, name: str = "ragsearch", instructions: Optional[str] = None):
    """Return an ``mcp`` low-level ``Server`` that serves ``toolkit``'s tools.

    Each MCP tool call runs ``toolkit.call()`` in a worker thread, one at a time (a toolkit is not
    thread-safe). The result is returned as one JSON text block; when it is a toolkit error,
    ``isError`` is set, so the client's model sees the error object and its hint.
    """
    _, types, Server, _ = import_mcp()
    import anyio

    from .tools import _dumps

    lock = threading.Lock()

    def run_tool(tool_name: str, arguments: Any):
        with lock:
            return toolkit.call(tool_name, arguments)

    # Every toolkit tool only reads the index (query_table is read-only SQL, answer
    # writes nothing), so say so: clients use the title and readOnlyHint to decide
    # what needs user approval, and connector directories require both.
    titles = {
        "search": "Search the index",
        "get_record": "Read a record",
        "describe_index": "Describe the index",
        "grep": "Find an exact string",
        "answer": "Answer with citations",
        "query_table": "Query the table (read-only SQL)",
    }

    def tool_title(spec_name: str) -> str:
        base = spec_name[len(toolkit.name_prefix) :] if toolkit.name_prefix else spec_name
        return titles.get(base, base.replace("_", " ").capitalize())

    async def on_list_tools(_context, _params):
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name,
                    title=tool_title(spec.name),
                    description=spec.description,
                    input_schema=spec.input_schema,
                    annotations=types.ToolAnnotations(
                        title=tool_title(spec.name), read_only_hint=True, destructive_hint=False
                    ),
                )
                for spec in toolkit.specs
            ]
        )

    async def on_call_tool(_context, params):
        result = await anyio.to_thread.run_sync(run_tool, params.name, params.arguments)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=_dumps(result))],
            is_error="error" in result,
        )

    if instructions is None:
        search_tool = toolkit.specs[0].name
        if getattr(toolkit, "embedding_free", False):
            instructions = (
                f"Search tools over {toolkit.corpus_description}. This index is keyword-only (no "
                f"embeddings): use {search_tool} with the exact words, name or identifier to find; "
                "results carry a record_id you can pass to the record tool to read a record in full."
            )
        else:
            instructions = (
                f"Search tools over {toolkit.corpus_description}. Use {search_tool} with a natural-language "
                "query; results carry a record_id you can pass to the record tool to read a record in full."
            )
        grep_tool = f"{toolkit.name_prefix}grep"
        if toolkit.has_tool(grep_tool):
            instructions += f" Use {grep_tool} to find an exact string such as an identifier or a phrase."
    return Server(
        name,
        version=_package_version(),
        title="ragsearch",
        website_url="https://github.com/mrutunjay-kinagi/ragsearch",
        instructions=instructions,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


def serve_stdio(toolkit, name: str = "ragsearch") -> None:
    """Serve ``toolkit`` over stdin/stdout until the client disconnects."""
    _, _, _, stdio_server = import_mcp()
    import anyio

    server = build_server(toolkit, name=name)

    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(run)


def _load_factory(path: str):
    if "." not in path:
        raise ValueError("--engine-factory must be a dotted path, e.g. mymodule.build_engine")
    module_name, attribute = path.rsplit(".", 1)
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise ValueError("--engine-factory must point to a callable that returns an engine")
    return factory


def _api_key(provider: Optional[str], env_name: Optional[str], role: str) -> Optional[str]:
    """Read a provider's API key from the environment. Keys are never taken from the command line.

    ``role`` is "embedding" or "llm"; it names the option in the error message.
    """
    if env_name:
        value = os.environ.get(env_name)
        if not value:
            raise ValueError(f"environment variable {env_name} is not set")
        return value
    provider_name = (provider or "").strip().lower()
    default = DEFAULT_KEY_ENV.get(provider_name)
    if default is None:
        return None
    value = os.environ.get(default)
    if not value:
        raise ValueError(
            f"the {provider_name} {role} provider needs an API key: set the {default} environment variable, "
            f"or name another variable with --{role}-api-key-env"
        )
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragsearch-mcp",
        description="Index a file, a folder of documents, or several paths (documents, a folder "
        "and tables mixed) with ragsearch and "
        "serve search tools to an MCP client over stdio. "
        "With no API key it serves keyword and grep search only (embedding-free); with COHERE_API_KEY "
        "set it uses Cohere embeddings. API keys are read from environment variables "
        "(COHERE_API_KEY, OPENAI_API_KEY by default).",
    )
    parser.add_argument(
        "data_path",
        nargs="*",
        help="File to index (CSV, JSON, Parquet, PDF, DOCX, HTML, Markdown or text), "
        "a folder of documents, or several paths indexed as one: documents, a folder "
        "and tables can mix, e.g. ragsearch-mcp ./contracts/ ./claims.csv",
    )
    parser.add_argument(
        "--include",
        action="append",
        metavar="GLOB",
        help="Folder entries only: index only files matching this glob (repeatable), e.g. --include '**/*.pdf'",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        metavar="GLOB",
        help="Folder entries only: skip files matching this glob (repeatable)",
    )
    parser.add_argument(
        "--max-embedding-tokens",
        type=int,
        help="Refuse to index when the estimated embedding tokens exceed this, before spending",
    )
    parser.add_argument(
        "--engine-factory",
        help="Instead of data_path: dotted path to a function that returns a ready engine, e.g. mymodule.build_engine",
    )
    parser.add_argument(
        "--embedding-provider",
        help="none (keyword and grep only, no key or model), cohere, openai, ollama or "
        "sentence_transformers. Default: cohere when COHERE_API_KEY is set, otherwise none, so a "
        "first session needs no account or key",
    )
    parser.add_argument("--embedding-model", help="Embedding model name (provider default if omitted)")
    parser.add_argument("--embedding-base-url", help="Base URL for an OpenAI-compatible or Ollama embedding server")
    parser.add_argument("--embedding-api-key-env", help="Environment variable holding the embedding API key")
    parser.add_argument("--embeddings-dir", help="Directory for the embedding cache (default: ./embeddings)")
    parser.add_argument(
        "--cache-dir",
        help="Persistent index cache directory: save the built index there and reload it on "
        "the next start over unchanged sources, skipping parsing and embedding (ADR-0017)",
    )
    parser.add_argument(
        "--llm-provider",
        default="none",
        help="none (default: search tools only), or cohere, openai, ollama to also offer the answer tool",
    )
    parser.add_argument("--llm-model", help="Chat model name (provider default if omitted)")
    parser.add_argument("--llm-base-url", help="Base URL for an OpenAI-compatible or Ollama chat server")
    parser.add_argument("--llm-api-key-env", help="Environment variable holding the LLM API key")
    parser.add_argument("--name-prefix", default="", help="Prefix for tool names, e.g. claims_")
    parser.add_argument("--description", help="One sentence on what the data is, shown to the model")
    parser.add_argument("--max-result-tokens", type=int, help="Cap on estimated tokens per tool result (default 2000)")
    parser.add_argument("--max-top-k", type=int, help="Largest top_k a search may use (default 20)")
    parser.add_argument(
        "--search-mode",
        choices=["semantic", "keyword", "hybrid"],
        help="Default mode of the search tool (default: hybrid, or keyword when embedding-free); "
        "the model can pass another per call",
    )
    parser.add_argument("--full-source-paths", action="store_true", help="Report full source paths, not file names")
    parser.add_argument("--no-grep", action="store_true", help="Do not offer the grep (exact-match) tool")
    parser.add_argument(
        "--sql",
        action="store_true",
        help="Also offer query_table, a read-only SQL tool over the table(s) "
        "(needs pip install 'ragsearch[sql]'). With several paths including a table it is "
        "offered automatically when the extra is installed; --sql makes it required, "
        "so a missing extra is a startup error instead of a warning",
    )
    parser.add_argument("--server-name", default="ragsearch", help="MCP server name (default: ragsearch)")
    parser.add_argument("--verbose", action="store_true", help="Log progress to stderr")
    return parser


def _resolve_embedding_provider(args: argparse.Namespace) -> str:
    """Which embedding provider the command uses, resolving the zero-config default (#182).

    An explicit --embedding-provider wins, including "none" for keyword and grep only. Without
    one, a named key variable or a set COHERE_API_KEY means Cohere, as before; with neither, the
    server is embedding-free, so ``ragsearch-mcp file.csv`` works with no account and no key.
    The fallback is logged to stderr, never silent, and an explicit provider without its key
    still fails in _api_key with the variable to set.
    """
    provider = (getattr(args, "embedding_provider", None) or "").strip().lower().replace("-", "_")
    if provider:
        if provider == "none" and (
            getattr(args, "embedding_api_key_env", None)
            or getattr(args, "embedding_model", None)
            or getattr(args, "embedding_base_url", None)
        ):
            raise ValueError(
                "--embedding-provider none is embedding-free (keyword and grep only), so "
                "--embedding-model, --embedding-base-url and --embedding-api-key-env cannot be used "
                "with it. Drop the option, or pick an embedding provider."
            )
        return provider
    if getattr(args, "embedding_api_key_env", None) or os.environ.get(DEFAULT_KEY_ENV["cohere"]):
        return "cohere"
    logger.warning(
        "No COHERE_API_KEY is set, so ragsearch-mcp is serving keyword and grep search only "
        "(embedding-free, no model download). Set COHERE_API_KEY, or pass --embedding-provider, "
        "to search by meaning."
    )
    return "none"


def build_toolkit(args: argparse.Namespace):
    """Build the engine and toolkit described by parsed command-line arguments."""
    retrieval_only = args.llm_provider.strip().lower() == "none"
    # Older callers pass one string; the command line now collects a list.
    data_paths = [args.data_path] if isinstance(args.data_path, str) else list(args.data_path or [])
    if args.engine_factory:
        if data_paths:
            raise ValueError("pass either data_path or --engine-factory, not both")
        engine = _load_factory(args.engine_factory)()
        include_answer = getattr(engine, "llm_client", None) is not None
    else:
        if not data_paths:
            raise ValueError("pass the file or folder to index, or --engine-factory")
        for data_path in data_paths:
            if not Path(data_path).exists():
                # Reported before the key checks: a wrong path is the more basic mistake.
                raise FileNotFoundError(f"Data path does not exist: {data_path}")
        from .setup import setup

        embedding_provider = _resolve_embedding_provider(args)
        embedding_free = embedding_provider == "none"
        engine = setup(
            Path(data_paths[0]) if len(data_paths) == 1 else [Path(path) for path in data_paths],
            None if retrieval_only else _api_key(args.llm_provider, args.llm_api_key_env, "llm"),
            embeddings_dir=args.embeddings_dir,
            cache_dir=getattr(args, "cache_dir", None),
            embedding_provider=None if embedding_free else embedding_provider,
            embedding_model_name=args.embedding_model,
            embedding_api_key=(
                None
                if embedding_free
                else _api_key(embedding_provider, args.embedding_api_key_env, "embedding")
            ),
            embedding_base_url=args.embedding_base_url,
            llm_provider=None if retrieval_only else args.llm_provider,
            llm_model_name=args.llm_model,
            llm_base_url=args.llm_base_url,
            include=getattr(args, "include", None),
            exclude=getattr(args, "exclude", None),
            max_embedding_tokens=getattr(args, "max_embedding_tokens", None),
        )
        include_answer = not retrieval_only

    options: dict[str, Any] = {
        "name_prefix": args.name_prefix,
        "corpus_description": args.description,
        "include_answer": include_answer,
        "full_source_paths": args.full_source_paths,
        "include_grep": not args.no_grep,
    }
    if args.max_result_tokens is not None:
        options["max_result_tokens"] = args.max_result_tokens
    if args.max_top_k is not None:
        options["max_top_k"] = args.max_top_k
    if getattr(args, "search_mode", None) is not None:
        options["search_mode"] = args.search_mode
    if args.sql:
        options["include_sql"] = True
        return engine.as_tools(**options)
    # Several paths naming a table (ADR-0019): query_table is part of what
    # the user asked for by naming tables beside documents, so offer it
    # without needing --sql, when the sql extra is installed. A single path
    # is unchanged: --sql still opts in there. A missing extra warns and
    # serves the search tools rather than failing the whole server.
    structured_suffixes = {".csv", ".json", ".parquet", ".pq"}
    data_paths = [args.data_path] if isinstance(args.data_path, str) else list(args.data_path or [])
    if (
        not args.engine_factory
        and len(data_paths) > 1
        and any(Path(path).suffix.lower() in structured_suffixes for path in data_paths)
    ):
        try:
            return engine.as_tools(**options, include_sql=True)
        except ValueError as error:
            # Missing extra, a named table that failed to load, or a table
            # DuckDB cannot read: the search tools still serve. --sql above
            # makes the same failures startup errors, as before.
            if not str(error).startswith("include_sql=True"):
                raise
            logger.warning(
                "query_table is not offered: %s The search tools are served without it.",
                error,
            )
    return engine.as_tools(**options)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of the ``ragsearch-mcp`` command."""
    args = _build_parser().parse_args(argv)
    # stdout carries the MCP protocol, so all logging goes to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO if args.verbose else logging.WARNING)
    try:
        import_mcp()
        # The client is already reading stdout, so anything printed while indexing must not reach it.
        with contextlib.redirect_stdout(sys.stderr):
            toolkit = build_toolkit(args)
    except (RagSearchError, ValueError, TypeError, FileNotFoundError, ImportError, RuntimeError) as error:
        print(f"ragsearch-mcp: {error}", file=sys.stderr)
        return 2
    logger.info("Serving %s over MCP stdio", ", ".join(spec.name for spec in toolkit.specs))
    try:
        serve_stdio(toolkit, name=args.server_name)
    except KeyboardInterrupt:
        pass
    logger.info("ragsearch-mcp usage: %s", toolkit.usage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
