"""
Tests for ``ragsearch-mcp --sql`` (#148): the read-only SQL tool served over MCP, through the real
``mcp`` SDK's in-process client.

Skipped unless both optional extras are installed: poetry install --extras mcp --extras sql
"""

import json
import sys

import pandas as pd
import pytest

mcp = pytest.importorskip("mcp", reason="the mcp extra is not installed")
anyio = pytest.importorskip("anyio")
pytest.importorskip("duckdb", reason="the sql extra is not installed")

from ragsearch import mcp_server  # noqa: E402  (the same module objects the server subprocess uses)

from libs.tests.fakes import KeywordEmbeddingModel  # noqa: E402
from libs.tests.mcp_engine_factory import build_engine  # noqa: E402

FACTORY = "libs.tests.mcp_engine_factory.build_engine"


def _text(result):
    (block,) = result.content
    assert block.type == "text"
    return json.loads(block.text)


def _parse(*argv):
    return mcp_server._build_parser().parse_args(list(argv))


def test_sql_flag_is_off_by_default_and_adds_the_tool_when_given():
    assert _parse("claims.csv").sql is False

    plain = mcp_server.build_toolkit(_parse("--engine-factory", FACTORY))
    with_sql = mcp_server.build_toolkit(_parse("--engine-factory", FACTORY, "--sql", "--name-prefix", "claims_"))

    assert [spec.name for spec in plain.specs] == ["search", "get_record", "describe_index", "grep"]
    assert [spec.name for spec in with_sql.specs] == [
        "claims_search", "claims_get_record", "claims_describe_index", "claims_grep", "claims_query_table",
    ]


def test_client_lists_and_calls_the_sql_tool():
    toolkit = mcp_server.build_toolkit(_parse("--engine-factory", FACTORY, "--sql"))
    server = mcp_server.build_server(toolkit)

    async def scenario():
        async with mcp.Client(server) as client:
            listed = await client.list_tools()
            count = await client.call_tool("query_table", {"sql": "SELECT count(*) AS n FROM data"})
            rows = await client.call_tool(
                "query_table", {"sql": "SELECT claim_id FROM data WHERE description ILIKE '%windshield%'"}
            )
            return listed, count, rows

    listed, count, rows = anyio.run(scenario)

    tool = listed.tools[-1]
    assert [item.name for item in listed.tools] == ["search", "get_record", "describe_index", "grep", "query_table"]
    assert "The table is named data" in tool.description
    assert "Columns: claim_id VARCHAR, description VARCHAR." in tool.description
    assert tool.input_schema == toolkit.specs[-1].input_schema
    assert count.is_error is False
    assert _text(count) == {"columns": ["n"], "rows": [[2]], "rows_returned": 1, "rows_total": 1, "truncated": False}
    assert _text(rows)["rows"] == [["CLM-2"]]
    assert toolkit.usage["by_tool"]["query_table"]["calls"] == 2


def test_refused_and_failing_sql_come_back_as_tool_errors():
    engine = build_engine()
    before = engine.data.copy(deep=True)
    server = mcp_server.build_server(engine.as_tools(include_sql=True))

    async def scenario():
        async with mcp.Client(server) as client:
            return [
                await client.call_tool("query_table", {"sql": query})
                for query in (
                    "DELETE FROM data",
                    "SELECT * FROM read_csv('/etc/hosts')",
                    "SELECT 1; DROP VIEW data",
                    "SELECT no_such_column FROM data",
                )
            ]

    results = anyio.run(scenario)

    assert [result.is_error for result in results] == [True] * 4
    assert [_text(result)["error"]["type"] for result in results] == ["invalid_arguments"] * 4
    assert "DELETE statements are not allowed" in _text(results[0])["error"]["message"]
    assert "read_csv" in _text(results[1])["error"]["message"]
    assert "2 statements" in _text(results[2])["error"]["message"]
    assert "no_such_column" in _text(results[3])["error"]["message"]
    pd.testing.assert_frame_equal(engine.data, before)


def test_sql_results_respect_the_token_cap_over_mcp():
    from ragsearch.engine import RagSearchEngine, estimate_tokens
    from ragsearch.vector_db import VectorDB

    import tempfile

    data = pd.DataFrame({"id": range(400), "note": ["water damage in the kitchen"] * 400})
    engine = RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(["water"]),
        llm_client=None,
        vector_db=VectorDB(embedding_dim=2),
        save_dir=tempfile.mkdtemp(),
        file_name="notes.csv",
    )
    server = mcp_server.build_server(engine.as_tools(include_sql=True, max_result_tokens=300))

    async def scenario():
        async with mcp.Client(server) as client:
            return await client.call_tool("query_table", {"sql": "SELECT * FROM data ORDER BY id"})

    result = anyio.run(scenario)

    assert estimate_tokens(result.content[0].text) <= 300
    payload = _text(result)
    assert 0 < payload["rows_returned"] < 400 and payload["rows_total"] == 400 and payload["truncated"] is True


def test_sql_flag_on_a_document_exits_2_with_one_line(monkeypatch, capsys, tmp_path):
    def document_engine():
        from ragsearch.engine import RagSearchEngine
        from ragsearch.vector_db import VectorDB

        data = pd.DataFrame(
            [{"text": "water damage", "metadata": {}, "source_path": "/docs/letter.txt", "parser_name": "fallback/plain_text"}]
        )
        return RagSearchEngine(
            data=data,
            embedding_model=KeywordEmbeddingModel(["water"]),
            llm_client=None,
            vector_db=VectorDB(embedding_dim=2),
            save_dir=str(tmp_path / "embeddings"),
            file_name="letter.txt",
        )

    monkeypatch.setattr(mcp_server, "_load_factory", lambda path: document_engine)

    code = mcp_server.main(["--engine-factory", "any.factory", "--sql"])

    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    assert captured.err.startswith("ragsearch-mcp: include_sql=True needs a table")
    assert len(captured.err.strip().splitlines()) == 1


def test_sql_flag_without_the_extra_exits_2_with_the_install_hint(monkeypatch, capsys):
    for name in [name for name in sys.modules if name == "duckdb" or name.startswith(("duckdb.", "_duckdb"))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "duckdb", None)  # makes "import duckdb" raise ImportError

    code = mcp_server.main(["--engine-factory", FACTORY, "--sql"])

    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    assert "pip install 'ragsearch[sql]'" in captured.err
