"""
Tests for the MCP server (ragsearch.mcp_server, #145), run against the real ``mcp`` SDK:
in-process through ``mcp.Client(server)``, and over stdio with the command as a subprocess.

Skipped unless the optional extra is installed: poetry install --extras mcp
"""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp", reason="the mcp extra is not installed")
anyio = pytest.importorskip("anyio")

from ragsearch import mcp_server  # noqa: E402  (the same module objects the server subprocess uses)
from ragsearch.errors import MissingOptionalDependencyError  # noqa: E402

from libs.tests.fakes import KeywordEmbeddingModel  # noqa: E402
from libs.tests.mcp_engine_factory import build_engine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
ragsearch_setup_module = importlib.import_module("ragsearch.setup")


def _text(result):
    (block,) = result.content
    assert block.type == "text"
    return json.loads(block.text)


def _run(scenario):
    return anyio.run(scenario)


# --- In-process -----------------------------------------------------------------------------------


def test_client_lists_the_toolkit_tools_with_descriptions_and_schemas():
    toolkit = build_engine().as_tools()
    server = mcp_server.build_server(toolkit)

    async def scenario():
        async with mcp.Client(server) as client:
            return await client.list_tools(), client.server_info, client.instructions

    listed, info, instructions = _run(scenario)

    assert info.name == "ragsearch"
    # serverInfo carries the installed package version, not an empty string.
    from importlib.metadata import version as package_version

    assert info.version == package_version("ragsearch")
    for tool in listed.tools:
        assert tool.title
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
    assert "the table 'claims.csv'" in instructions
    assert [tool.name for tool in listed.tools] == ["search", "get_record", "describe_index", "grep"]
    for tool, spec in zip(listed.tools, toolkit.specs):
        assert tool.description == spec.description
        assert tool.input_schema == spec.input_schema


def test_client_can_search_and_read_a_record():
    toolkit = build_engine().as_tools(name_prefix="claims_")
    server = mcp_server.build_server(toolkit, name="claims")

    async def scenario():
        async with mcp.Client(server) as client:
            search = await client.call_tool("claims_search", {"query": "windshield glass", "top_k": 1})
            record = await client.call_tool("claims_get_record", {"record_id": 0})
            return search, record

    search, record = _run(scenario)

    assert search.is_error is False and record.is_error is False
    assert _text(search)["results"][0]["fields"]["claim_id"] == "CLM-2"
    assert _text(record)["fields"]["description"] == "Burst water pipe flooded the kitchen."
    assert toolkit.usage["calls"] == 2


def test_client_can_grep_for_an_exact_string_without_an_embedding_request():
    engine = build_engine()
    toolkit = engine.as_tools(name_prefix="claims_")
    server = mcp_server.build_server(toolkit)

    def refuse(texts):
        raise AssertionError("grep must not call the embedding provider")

    engine.embedding_model.embed = refuse

    async def scenario():
        async with mcp.Client(server) as client:
            listed = await client.list_tools()
            found = await client.call_tool("claims_grep", {"pattern": "clm-2"})
            bad = await client.call_tool("claims_grep", {"pattern": "(a+)+$", "regex": True})
            return listed, found, bad, client.instructions

    listed, found, bad, instructions = _run(scenario)

    grep_tool = {tool.name: tool for tool in listed.tools}["claims_grep"]
    assert grep_tool.input_schema["required"] == ["pattern"]
    assert "when claims_search is the wrong fit" in grep_tool.description
    assert found.is_error is False
    assert _text(found)["matches"] == [{"record_id": 1, "field": "claim_id", "snippet": "CLM-2", "offset": 0}]
    assert bad.is_error is True and _text(bad)["error"]["type"] == "invalid_arguments"
    assert "claims_grep to find an exact string" in instructions


def test_toolkit_errors_are_returned_with_is_error_and_the_error_object():
    server = mcp_server.build_server(build_engine().as_tools())

    async def scenario():
        async with mcp.Client(server) as client:
            return (
                await client.call_tool("get_record", {"record_id": 99}),
                await client.call_tool("search", {}),
                await client.call_tool("no_such_tool", {}),
            )

    not_found, invalid, unknown = _run(scenario)

    assert [result.is_error for result in (not_found, invalid, unknown)] == [True, True, True]
    assert _text(not_found)["error"]["type"] == "not_found"
    assert _text(invalid)["error"]["type"] == "invalid_arguments"
    assert _text(unknown)["error"]["type"] == "unknown_tool"


def test_results_respect_the_toolkit_token_cap():
    from ragsearch.engine import estimate_tokens

    engine = build_engine()
    engine.index_data.loc[0, "description"] = "water " * 5000
    server = mcp_server.build_server(engine.as_tools(max_result_tokens=300))

    async def scenario():
        async with mcp.Client(server) as client:
            return await client.call_tool("get_record", {"record_id": 0})

    result = _run(scenario)

    assert estimate_tokens(result.content[0].text) <= 300
    assert "description" in _text(result)["truncated"]


# --- Command line ---------------------------------------------------------------------------------


def _parse(*argv):
    return mcp_server._build_parser().parse_args(list(argv))


@pytest.fixture
def setup_calls(monkeypatch):
    """Record the arguments the command passes to setup(), with offline providers."""
    calls = []
    real_setup = ragsearch_setup_module.setup

    def recording_setup(*args, **kwargs):
        calls.append((args, kwargs))
        return real_setup(*args, **kwargs)

    monkeypatch.setattr(ragsearch_setup_module, "setup", recording_setup)
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        ragsearch_setup_module, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(["water"])
    )
    monkeypatch.setattr(
        ragsearch_setup_module,
        "create_llm_client",
        lambda **kwargs: type("LLM", (), {"generate": lambda self, prompt, **kw: "answer [1]"})(),
    )
    for name in ("COHERE_API_KEY", "OPENAI_API_KEY", "MY_EMBED_KEY"):
        monkeypatch.delenv(name, raising=False)
    return calls


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text("claim_id,description\nC1,water damage\n", encoding="utf-8")
    return path


def test_command_builds_a_retrieval_only_toolkit_with_the_key_from_the_environment(
    setup_calls, csv_path, tmp_path, monkeypatch
):
    monkeypatch.setenv("COHERE_API_KEY", "cohere-key-from-env")

    toolkit = mcp_server.build_toolkit(_parse(str(csv_path), "--embeddings-dir", str(tmp_path / "cache")))

    (args, kwargs), = setup_calls
    assert args == (csv_path, None)
    assert kwargs["llm_provider"] is None and kwargs["embedding_api_key"] == "cohere-key-from-env"
    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep"]
    assert toolkit.engine.llm_client is None


def test_command_options_reach_setup_and_the_toolkit(setup_calls, csv_path, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_EMBED_KEY", "embed-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    toolkit = mcp_server.build_toolkit(
        _parse(
            str(csv_path),
            "--embeddings-dir", str(tmp_path / "cache"),
            "--embedding-provider", "openai",
            "--embedding-model", "text-embedding-3-small",
            "--embedding-api-key-env", "MY_EMBED_KEY",
            "--llm-provider", "openai",
            "--llm-model", "gpt-4o-mini",
            "--name-prefix", "claims_",
            "--description", "insurance claims",
            "--max-result-tokens", "500",
            "--max-top-k", "7",
            "--full-source-paths",
        )
    )

    (args, kwargs), = setup_calls
    assert args == (csv_path, "openai-key")
    assert kwargs["embedding_provider"] == "openai" and kwargs["embedding_model_name"] == "text-embedding-3-small"
    assert kwargs["embedding_api_key"] == "embed-key"
    assert kwargs["llm_provider"] == "openai" and kwargs["llm_model_name"] == "gpt-4o-mini"
    assert [spec.name for spec in toolkit.specs] == [
        "claims_search", "claims_get_record", "claims_describe_index", "claims_grep", "claims_answer",
    ]
    assert "insurance claims" in toolkit.specs[0].description
    assert (toolkit.max_result_tokens, toolkit.max_top_k, toolkit.full_source_paths) == (500, 7, True)


def test_no_grep_option_removes_the_grep_tool(setup_calls):
    factory = ["--engine-factory", "libs.tests.mcp_engine_factory.build_engine"]

    without = mcp_server.build_toolkit(_parse(*factory, "--no-grep"))
    default = mcp_server.build_toolkit(_parse(*factory))

    assert [spec.name for spec in without.specs] == ["search", "get_record", "describe_index"]
    assert "grep" in [spec.name for spec in default.specs]
    assert "grep" not in mcp_server.build_server(without).instructions


def test_command_serves_an_engine_from_a_factory(setup_calls):
    toolkit = mcp_server.build_toolkit(_parse("--engine-factory", "libs.tests.mcp_engine_factory.build_engine"))

    assert setup_calls == []
    assert toolkit.call("describe_index")["source"] == "claims.csv"


@pytest.mark.parametrize(
    "argv, message",
    [
        ([], "pass the file or folder to index, or --engine-factory"),
        (["missing.csv"], "Data path does not exist"),
        (["x.csv", "--engine-factory", "a.b"], "either data_path or --engine-factory"),
        (["--engine-factory", "nodots"], "must be a dotted path"),
        (["--embedding-api-key-env", "UNSET_VARIABLE_FOR_TEST", "claims.csv"], "UNSET_VARIABLE_FOR_TEST is not set"),
    ],
)
def test_startup_failures_exit_2_with_one_line_on_stderr(setup_calls, tmp_path, monkeypatch, capsys, argv, message):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.csv").write_text("a\nwater\n", encoding="utf-8")
    (tmp_path / "claims.csv").write_text("a\nwater\n", encoding="utf-8")

    code = mcp_server.main(argv)

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err.startswith("ragsearch-mcp: ") and message in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_missing_cohere_key_is_reported_before_serving(setup_calls, csv_path, capsys):
    # An explicit provider without its key still fails. With no provider and no key the server is
    # embedding-free instead (#182); that path is covered in test_embedding_free_setup.py.
    code = mcp_server.main([str(csv_path), "--embedding-provider", "cohere"])

    assert code == 2
    error = capsys.readouterr().err
    assert "the cohere embedding provider needs an API key: set the COHERE_API_KEY environment variable" in error
    assert "--embedding-api-key-env" in error


def test_missing_llm_key_names_its_environment_variable(setup_calls, csv_path, monkeypatch, capsys):
    monkeypatch.setenv("COHERE_API_KEY", "cohere-key")

    code = mcp_server.main([str(csv_path), "--llm-provider", "openai"])

    assert code == 2
    assert "the openai llm provider needs an API key: set the OPENAI_API_KEY environment variable" in capsys.readouterr().err
    assert setup_calls == []


def test_missing_extra_is_reported_with_the_install_hint(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)  # makes "import mcp" raise ImportError

    with pytest.raises(MissingOptionalDependencyError, match=r"pip install 'ragsearch\[mcp\]'"):
        mcp_server.import_mcp()
    assert mcp_server.main(["--engine-factory", "libs.tests.mcp_engine_factory.build_engine"]) == 2
    assert "pip install 'ragsearch[mcp]'" in capsys.readouterr().err


# --- Over stdio -----------------------------------------------------------------------------------


def _server_parameters(*argv):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "libs"), str(REPO_ROOT)])}
    return mcp.StdioServerParameters(
        command=sys.executable, args=["-m", "ragsearch.mcp_server", *argv], env=env, cwd=str(REPO_ROOT)
    )


def test_stdio_round_trip_with_the_command_as_a_subprocess():
    parameters = _server_parameters(
        "--engine-factory", "libs.tests.mcp_engine_factory.build_engine", "--server-name", "claims-index", "--verbose"
    )

    async def scenario():
        async with mcp.Client(parameters, read_timeout_seconds=60) as client:
            listed = await client.list_tools()
            search = await client.call_tool("search", {"query": "burst water pipe", "top_k": 1})
            missing = await client.call_tool("get_record", {"record_id": 5})
            return client.server_info.name, listed, search, missing

    name, listed, search, missing = _run(scenario)

    assert name == "claims-index"
    assert [tool.name for tool in listed.tools] == ["search", "get_record", "describe_index", "grep"]
    assert _text(search)["results"][0]["fields"]["claim_id"] == "CLM-1"
    assert missing.is_error is True and _text(missing)["error"]["type"] == "not_found"


def test_command_exits_2_on_a_missing_file_without_writing_to_stdout():
    parameters = _server_parameters("no-such-file.csv")

    completed = subprocess.run(
        [parameters.command, *parameters.args],
        env=parameters.env,
        cwd=parameters.cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "ragsearch-mcp: Data path does not exist: no-such-file.csv" in completed.stderr
