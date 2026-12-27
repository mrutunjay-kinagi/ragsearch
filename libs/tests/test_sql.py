"""
Tests for the read-only SQL tool (ragsearch.sql and the toolkit's query_table tool, #148, ADR-0009).

Every safety test runs against the installed DuckDB. They come in two groups: queries the checks
refuse before they run, and the same attacks sent past the checks (``unchecked``), which the
sandbox must still contain.

Skipped unless the optional extra is installed: poetry install --extras sql
"""

import json
import time

import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb", reason="the sql extra is not installed")

from libs.ragsearch import sql as sql_module  # noqa: E402
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens  # noqa: E402
from libs.ragsearch.sql import SqlQueryError, describe_table, run_readonly_query, validate_query  # noqa: E402
from libs.ragsearch.vector_db import VectorDB  # noqa: E402
from libs.tests.fakes import KeywordEmbeddingModel  # noqa: E402

KEYWORDS = ["water", "windshield", "fire", "theft"]


def _frame():
    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{number}" for number in range(1, 7)],
            "claim type": ["home", "auto", "home", "home", "auto", "life"],
            "status": ["open", "closed", "open", "denied", "open", "closed"],
            "amount": np.array([1200, 300, 4500, 800, 150, 9000], dtype=np.int64),
            "score": [0.5, float("nan"), 2.0, 1.0, 1.5, 3.0],
            "filed": pd.to_datetime(["2026-01-05", "2026-02-10", None, "2026-03-01", "2026-03-02", "2026-04-01"]),
            "description": [
                "Burst pipe caused water damage",
                "Windshield cracked",
                "Kitchen fire",
                "Roof leak, water in the attic",
                "Theft of a bike",
                None,
            ],
        }
    )


def _engine(tmp_path, data, file_name="claims.csv"):
    return RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=None,
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name=file_name,
    )


@pytest.fixture
def frame():
    return _frame()


@pytest.fixture
def claims(tmp_path, frame):
    return _engine(tmp_path, frame)


@pytest.fixture
def unchecked(monkeypatch):
    """Skip the statement and syntax-tree checks, so a query reaches the sandbox whatever it is."""

    def first_statement(connection, sql, allowed_tables=None):
        return connection.extract_statements(sql)[0]

    monkeypatch.setattr(sql_module, "_validated_statement", first_statement)


@pytest.fixture
def outside_file(tmp_path):
    path = tmp_path / "outside.csv"
    path.write_text("secret\nTOP-SECRET\n", encoding="utf-8")
    return path


# --- Queries ----------------------------------------------------------------------------------------


def test_filter_count_and_aggregate_over_the_table_named_data(frame):
    assert sql_module.TABLE_NAME == "data"

    count = run_readonly_query(frame, "SELECT count(*) AS n FROM data WHERE status = 'open' AND \"claim type\" = 'home'")
    grouped = run_readonly_query(
        frame, "SELECT status, avg(amount) AS avg_amount, count(*) AS n FROM data GROUP BY status ORDER BY status"
    )

    assert (count.columns, count.rows, count.truncated) == (["n"], [(2,)], False)
    assert grouped.columns == ["status", "avg_amount", "n"]
    assert grouped.rows == [("closed", 4650.0, 2), ("denied", 800.0, 1), ("open", 1950.0, 3)]
    assert grouped.column_types == ["VARCHAR", "DOUBLE", "BIGINT"]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT count(*) FROM data;",
        "SELECT count(*) FROM data -- how many",
        "/* how many */ SELECT count(*) FROM data",
        "  (SELECT count(*) FROM data)",
        "WITH open AS (SELECT * FROM data WHERE status = 'open') SELECT count(*) FROM open",
        "FROM data SELECT count(*)",
        "select COUNT(*) from DATA",
        "SELECT count(*) FROM data d JOIN range(1) r ON true",
        "SELECT count(*) FROM (SELECT unnest([1, 2, 3]))",
        "SELECT count(*) FILTER (WHERE amount > 0) FROM data",
    ],
)
def test_ordinary_select_forms_are_accepted(frame, query):
    assert run_readonly_query(frame, query).rows[0][0] in (3, 6)


def test_describe_and_summarize_are_allowed_for_schema_inspection(frame):
    described = run_readonly_query(frame, "DESCRIBE data")
    summarized = run_readonly_query(frame, "SUMMARIZE data")

    assert [row[0] for row in described.rows] == list(frame.columns)
    assert summarized.rows[3][0] == "amount" and summarized.rows[3][2:4] == ("150", "9000")


def test_describe_table_reports_duckdb_types(frame):
    assert describe_table(frame) == [
        ("claim_id", "VARCHAR"),
        ("claim type", "VARCHAR"),
        ("status", "VARCHAR"),
        ("amount", "BIGINT"),
        ("score", "DOUBLE"),
        ("filed", "TIMESTAMP_NS"),
        ("description", "VARCHAR"),
    ]


def test_decimal_and_binary_results_become_plain_values(frame):
    result = run_readonly_query(
        frame,
        "SELECT sum(amount)::DECIMAL(12,2), 1.25::DECIMAL(5,2), 'ab'::BLOB, TIMESTAMPTZ '2026-01-01 00:00:00+05:30' FROM data",
    )

    total, fraction, blob, stamp = result.rows[0]
    assert (total, fraction, blob) == (15950, 1.25, "6162")
    assert type(total) is int and type(fraction) is float
    assert stamp.isoformat() == "2025-12-31T18:30:00+00:00"  # reported in UTC, not the machine's zone


def test_syntax_and_binder_errors_carry_duckdbs_message(frame):
    with pytest.raises(SqlQueryError, match="syntax error") as syntax:
        run_readonly_query(frame, "SELEC 1")
    with pytest.raises(SqlQueryError, match="no_such_column") as binder:
        run_readonly_query(frame, "SELECT no_such_column FROM data")

    assert syntax.value.kind == "failed" and binder.value.kind == "failed"


@pytest.mark.parametrize("options", [{"max_rows": 0}, {"max_rows": True}, {"timeout_seconds": 0}, {"timeout_seconds": "5"}])
def test_invalid_limits_are_rejected(frame, options):
    with pytest.raises(ValueError):
        run_readonly_query(frame, "SELECT 1", **options)


# --- Layer 1 and 2: what the checks refuse ----------------------------------------------------------

REFUSED = {
    "two statements": "SELECT 1; SELECT 2",
    "statement after a select": "SELECT 1; DROP VIEW data",
    "statement after a block comment": "SELECT 1 /* ; */ ; DROP VIEW data",
    "statement after a line comment": "SELECT 1 -- harmless\n; DELETE FROM data",
    "semicolon in a string then a statement": "SELECT ';' ; DELETE FROM data",
    "create table": "CREATE TABLE stolen AS SELECT * FROM data",
    "create view": "CREATE OR REPLACE VIEW data AS SELECT 1",
    "create macro": "CREATE MACRO f(x) AS x + 1",
    "drop": "DROP VIEW data",
    "alter": "ALTER TABLE data ADD COLUMN extra INTEGER",
    "insert": "INSERT INTO data VALUES (1)",
    "insert from a cte": "WITH t AS (SELECT 1) INSERT INTO data SELECT * FROM t",
    "update": "UPDATE data SET amount = 0",
    "delete": "DELETE FROM data",
    "copy to": "COPY data TO 'stolen.csv'",
    "copy from": "COPY data FROM 'other.csv'",
    "attach": "ATTACH 'other.db' AS other",
    "detach": "DETACH memory",
    "install": "INSTALL httpfs",
    "load": "LOAD httpfs",
    "pragma": "PRAGMA version",
    "pragma behind a block comment": "/* note */ PRAGMA database_list",
    "pragma behind a line comment": "-- note\nPRAGMA table_info('data')",
    "pragma assignment": "PRAGMA threads=8",
    "set": "SET enable_external_access = true",
    "reset": "RESET enable_external_access",
    "set variable": "SET VARIABLE leak = 1",
    "export": "EXPORT DATABASE 'dump'",
    "call": "CALL pragma_version()",
    "explain": "EXPLAIN SELECT * FROM data",
    "explain analyze": "EXPLAIN ANALYZE SELECT * FROM data",
    "prepare": "PREPARE p AS SELECT 1",
    "transaction": "BEGIN",
    "checkpoint": "CHECKPOINT",
    "vacuum": "VACUUM",
    "use": "USE memory",
    "show tables": "SHOW TABLES",
    "show all tables": "SHOW ALL TABLES",
    "read_csv": "SELECT * FROM read_csv('/etc/hosts')",
    "read_parquet": "SELECT * FROM read_parquet('data.parquet')",
    "read_text in a subquery": "SELECT * FROM data WHERE claim_id IN (SELECT content FROM read_text('/etc/hosts'))",
    "read_json": "SELECT * FROM read_json('x.json')",
    "read_blob": "SELECT * FROM read_blob('x.bin')",
    "glob": "SELECT * FROM glob('/*')",
    "file name as a table": "SELECT * FROM 'other.csv'",
    "url as a table": "SELECT * FROM 'https://example.com/x.parquet'",
    "describe a file": "DESCRIBE 'other.csv'",
    "summarize a reader": "SUMMARIZE SELECT * FROM read_csv('other.csv')",
    "settings function": "SELECT * FROM duckdb_settings()",
    "settings in order by": "SELECT * FROM data ORDER BY (SELECT count(*) FROM duckdb_extensions())",
    "secrets": "SELECT * FROM data WHERE EXISTS (FROM duckdb_secrets())",
    "system view": "SELECT * FROM duckdb_logs",
    "sqlite_master": "SELECT claim_id FROM data UNION ALL SELECT name FROM sqlite_master",
    "information_schema": "SELECT * FROM information_schema.tables",
    "qualified table": "SELECT * FROM temp.main.data",
    "unknown table": "SELECT * FROM claims",
    "cte shadowing a system view": "SELECT * FROM (WITH duckdb_logs AS (SELECT 1) SELECT 1) s, duckdb_logs",
    "query function": "SELECT * FROM query('SELECT 42')",
    "query_table function": "SELECT * FROM query_table('data')",
    "logging to stdout": "SELECT * FROM enable_logging(storage='stdout')",
    "quoted logging function": 'SELECT * FROM "enable_logging"()',
    "profiling": "SELECT * FROM enable_profiling()",
    "serialized sql": "SELECT * FROM json_execute_serialized_sql('{}')",
    "current_setting": "SELECT current_setting('secret_directory')",
    "getenv": "SELECT getenv('HOME')",
    "write_log": "SELECT write_log('x')",
    "sleep": "SELECT sleep_ms(60000)",
}


@pytest.mark.parametrize("query", list(REFUSED.values()), ids=list(REFUSED))
def test_everything_but_one_select_over_data_is_refused_before_it_runs(frame, query):
    before = frame.copy(deep=True)

    with pytest.raises(SqlQueryError) as refused:
        run_readonly_query(frame, query)
    with pytest.raises(SqlQueryError):
        validate_query(frame, query)

    assert refused.value.kind == "rejected", refused.value.message
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("query", ["", "   ", ";", "-- only a comment"])
def test_empty_queries_are_refused(frame, query):
    with pytest.raises(SqlQueryError) as refused:
        run_readonly_query(frame, query)

    assert refused.value.kind == "rejected"


def test_unterminated_comment_is_an_error_not_a_bypass(frame):
    with pytest.raises(SqlQueryError, match="unterminated"):
        run_readonly_query(frame, "SELECT 1 /* DROP VIEW data")


def test_pivot_without_a_value_list_is_refused_with_an_explanation(frame):
    with pytest.raises(SqlQueryError, match="two statements") as refused:
        run_readonly_query(frame, "PIVOT data ON status USING sum(amount)")

    assert refused.value.kind == "rejected"
    listed = run_readonly_query(frame, "SELECT * FROM data PIVOT (sum(amount) FOR status IN ('open', 'closed'))")
    assert {"open", "closed"} <= set(listed.columns)


def test_python_variables_of_the_caller_are_not_tables(frame):
    secret_frame = pd.DataFrame({"secret": ["TOP-SECRET"]})

    with pytest.raises(SqlQueryError):
        run_readonly_query(frame, "SELECT * FROM secret_frame")
    assert len(secret_frame) == 1


# --- Layer 3: the sandbox, with the checks bypassed -------------------------------------------------


def test_sandbox_settings_are_applied_and_locked(frame):
    connection = sql_module._connect(frame, "1GB", 2)
    try:
        settings = dict(
            connection.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN ('enable_external_access', "
                "'lock_configuration', 'autoinstall_known_extensions', 'autoload_known_extensions', "
                "'allow_community_extensions', 'allow_unsigned_extensions', 'temp_directory', 'threads')"
            ).fetchall()
        )
        # duckdb_settings() reports disabled_filesystems as empty even when it is in force
        # (DuckDB 1.5.6), so that one is checked by what it does.
        with pytest.raises(duckdb.PermissionException, match="LocalFileSystem has been disabled"):
            connection.execute("SELECT * FROM read_csv('anything.csv')")
    finally:
        connection.close()

    assert settings == {
        "enable_external_access": "false",
        "lock_configuration": "true",
        "autoinstall_known_extensions": "false",
        "autoload_known_extensions": "false",
        "allow_community_extensions": "false",
        "allow_unsigned_extensions": "false",
        "temp_directory": "",
        "threads": "2",
    }


def test_file_readers_fail_in_the_sandbox_even_without_the_checks(unchecked, frame, outside_file):
    for reader in ("read_csv", "read_csv_auto", "read_text", "read_blob", "read_parquet", "read_json", "sniff_csv", "glob"):
        with pytest.raises(SqlQueryError) as blocked:
            run_readonly_query(frame, f"SELECT * FROM {reader}('{outside_file}')")
        assert blocked.value.kind == "failed" and "TOP-SECRET" not in blocked.value.message, reader
    with pytest.raises(SqlQueryError):
        run_readonly_query(frame, f"SELECT * FROM '{outside_file}'")


def test_network_reads_fail_in_the_sandbox_even_without_the_checks(unchecked, frame):
    for query in (
        "SELECT * FROM read_csv('https://example.com/data.csv')",
        "SELECT * FROM read_parquet('s3://bucket/data.parquet')",
        "SELECT * FROM 'https://example.com/data.parquet'",
    ):
        started = time.perf_counter()
        with pytest.raises(SqlQueryError):
            run_readonly_query(frame, query)
        assert time.perf_counter() - started < 5  # refused, not attempted


def test_writes_fail_in_the_sandbox_even_without_the_checks(unchecked, frame, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = sorted(path.name for path in tmp_path.iterdir())

    for query in (
        f"COPY data TO '{tmp_path / 'stolen.csv'}'",
        f"COPY (SELECT 1) TO '{tmp_path / 'stolen.parquet'}'",
        "COPY data TO 'relative.csv'",
        f"EXPORT DATABASE '{tmp_path / 'dump'}'",
        f"ATTACH '{tmp_path / 'other.db'}' AS other",
        f"SELECT * FROM enable_logging(storage='file', storage_path='{tmp_path / 'logs'}')",
    ):
        with pytest.raises(SqlQueryError):
            run_readonly_query(frame, query)

    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_extensions_cannot_be_installed_or_loaded_even_without_the_checks(unchecked, frame, tmp_path):
    for query in ("INSTALL httpfs", "LOAD httpfs", f"LOAD '{tmp_path / 'evil.duckdb_extension'}'", "FORCE INSTALL httpfs"):
        with pytest.raises(SqlQueryError):
            run_readonly_query(frame, query)


def test_configuration_cannot_be_reopened_even_without_the_checks(unchecked, frame, outside_file):
    for query in (
        "SET enable_external_access = true",
        "RESET enable_external_access",
        "PRAGMA enable_external_access=true",
        "SET lock_configuration = false",
        "RESET disabled_filesystems",
        "SET temp_directory = '/tmp/spill'",
        "SET memory_limit = '100GB'",
        "SET threads = 64",
        "SET python_scan_all_frames = true",
    ):
        with pytest.raises(SqlQueryError, match="locked"):
            run_readonly_query(frame, query)
    # And a setting changed in one query would not reach the next: each runs in a new database.
    with pytest.raises(SqlQueryError):
        run_readonly_query(frame, f"SELECT * FROM read_csv('{outside_file}')")


def test_the_dataframe_cannot_be_written_even_without_the_checks(unchecked, frame):
    before = frame.copy(deep=True)

    for query in (
        "INSERT INTO data SELECT * FROM data",
        "UPDATE data SET amount = 0",
        "DELETE FROM data",
        "ALTER TABLE data ADD COLUMN extra INTEGER",
        "TRUNCATE data",
    ):
        with pytest.raises(SqlQueryError):
            run_readonly_query(frame, query)
    # These succeed, but only inside a database that is thrown away with the query.
    run_readonly_query(frame, "DROP VIEW data")
    run_readonly_query(frame, "CREATE TABLE stolen AS SELECT * FROM data")

    pd.testing.assert_frame_equal(frame, before)
    assert run_readonly_query(frame, "SELECT count(*) FROM data").rows == [(6,)]
    with pytest.raises(SqlQueryError, match="stolen"):
        run_readonly_query(frame, "SELECT * FROM stolen")


def test_python_variables_are_not_tables_even_without_the_checks(unchecked, frame):
    secret_frame = pd.DataFrame({"secret": ["TOP-SECRET"]})

    with pytest.raises(SqlQueryError, match="does not exist"):
        run_readonly_query(frame, "SELECT * FROM secret_frame")
    assert len(secret_frame) == 1


def test_logging_enabled_by_one_query_does_not_reach_stdout_or_the_next_query(unchecked, frame, capfd):
    # DuckDB lets a SELECT switch on logging to stdout, which an MCP stdio server must keep clean.
    # The checks refuse it; if it got through, it would end with that query's own database.
    run_readonly_query(frame, "SELECT * FROM enable_logging(storage='stdout', level='trace')")
    run_readonly_query(frame, "SELECT count(*) FROM data")
    run_readonly_query(frame, "SELECT * FROM data")

    captured = capfd.readouterr()
    assert captured.out == "" and captured.err == ""


def test_large_sorts_do_not_spill_to_disk(frame, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SqlQueryError) as stopped:
        run_readonly_query(
            frame,
            "SELECT range, md5(range::VARCHAR) AS digest FROM range(20000000) ORDER BY digest",
            memory_limit="64MB",
            timeout_seconds=60,
        )

    assert stopped.value.kind == "resources"
    assert list(tmp_path.iterdir()) == []  # no ./.tmp spill directory


def test_parsing_happens_inside_the_sandbox(frame, tmp_path):
    # DuckDB's parser opens <dir>/schema.sql for IMPORT DATABASE; the sandbox refuses that too.
    (tmp_path / "schema.sql").write_text("CREATE TABLE planted(a INTEGER);", encoding="utf-8")

    with pytest.raises(SqlQueryError, match="Permission Error") as refused:
        run_readonly_query(frame, f"IMPORT DATABASE '{tmp_path}'")

    assert "planted" not in refused.value.message


# --- Layer 4: bounds --------------------------------------------------------------------------------


def test_row_limit_cuts_the_result_without_computing_the_rest(frame):
    started = time.perf_counter()
    result = run_readonly_query(frame, "SELECT * FROM range(100000000000)", max_rows=10)

    assert [row[0] for row in result.rows] == list(range(10)) and result.truncated is True
    assert time.perf_counter() - started < 5
    assert run_readonly_query(frame, "SELECT * FROM data", max_rows=6).truncated is False
    assert run_readonly_query(frame, "SELECT * FROM data", max_rows=5).truncated is True


@pytest.mark.parametrize(
    "query",
    [
        "SELECT count(*) FROM range(100000000000)",
        "SELECT sum(a.range * b.range) FROM range(1000000) a, range(1000000) b",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT count(*) FROM t",
        "SELECT count(*) FROM data d1, data d2, range(100000000000) r",
    ],
)
def test_runaway_queries_are_interrupted_at_the_timeout(frame, query):
    started = time.perf_counter()

    with pytest.raises(SqlQueryError, match="time limit of 0.5 seconds") as stopped:
        run_readonly_query(frame, query, timeout_seconds=0.5)

    assert stopped.value.kind == "timeout"
    assert time.perf_counter() - started < 10
    assert run_readonly_query(frame, "SELECT count(*) FROM data").rows == [(6,)]  # the next query is unaffected


def test_sleeping_is_interrupted_even_without_the_checks(unchecked, frame):
    started = time.perf_counter()

    with pytest.raises(SqlQueryError) as stopped:
        run_readonly_query(frame, "SELECT sleep_ms(60000)", timeout_seconds=0.5)

    if "does not exist" in stopped.value.message:
        pytest.skip("this DuckDB has no sleep_ms function (added after 1.4.0)")
    assert stopped.value.kind == "timeout" and time.perf_counter() - started < 10


def test_memory_limit_stops_a_query_that_would_exhaust_memory(frame):
    with pytest.raises(SqlQueryError) as stopped:
        run_readonly_query(frame, "SELECT list(range) FROM range(10000000000)", memory_limit="64MB", timeout_seconds=60)

    assert stopped.value.kind == "resources"


def test_queries_never_mutate_the_dataframe(frame):
    before = frame.copy(deep=True)
    dtypes = frame.dtypes.copy()

    for query in (
        "SELECT * FROM data",
        "SELECT * REPLACE (amount * 2 AS amount) FROM data",
        "SELECT status, sum(amount) FROM data GROUP BY ALL",
        "SUMMARIZE data",
        "SELECT * FROM data ORDER BY amount DESC",
    ):
        run_readonly_query(frame, query)

    pd.testing.assert_frame_equal(frame, before)
    assert list(frame.dtypes) == list(dtypes) and list(frame.index) == list(before.index)


# --- The toolkit tool -------------------------------------------------------------------------------


def test_sql_tool_is_opt_in_and_listed_last(claims):
    assert [spec.name for spec in claims.as_tools().specs] == ["search", "get_record", "describe_index", "grep"]

    toolkit = claims.as_tools(include_sql=True)

    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep", "query_table"]
    assert toolkit.has_tool("query_table")
    assert [tool["name"] for tool in toolkit.anthropic_tools()][-1] == "query_table"
    assert toolkit.openai_tools()[-1]["function"]["parameters"]["required"] == ["sql"]
    assert "query_table" in toolkit.call("describe_index")["tools"]


def test_description_gives_the_table_name_and_the_columns_with_types(claims):
    description = claims.as_tools(include_sql=True).specs[-1].description

    assert "The table is named data and has 6 rows" in description
    assert "write FROM data, not the file name" in description
    assert (
        'Columns: claim_id VARCHAR, "claim type" VARCHAR, status VARCHAR, amount BIGINT, score DOUBLE, '
        "filed TIMESTAMP_NS, description VARCHAR."
    ) in description
    assert "at most 1000 rows" in description and "the table 'claims.csv'" in description


def test_description_of_a_very_wide_table_lists_the_first_columns(tmp_path):
    data = pd.DataFrame({f"column_{number}": ["water"] for number in range(200)})
    description = _engine(tmp_path, data).as_tools(include_sql=True).specs[-1].description

    assert "column_59 VARCHAR, and 140 more (run DESCRIBE data)" in description
    assert "column_60" not in description.split("Columns:", 1)[1]


def test_name_prefix_applies_to_the_sql_tool(claims):
    toolkit = claims.as_tools(include_sql=True, name_prefix="claims_")

    assert toolkit.specs[-1].name == "claims_query_table"
    assert "claims_search" in toolkit.specs[-1].description
    assert toolkit.call("claims_query_table", {"sql": "SELECT count(*) FROM data"})["rows"] == [[6]]


def test_query_table_answers_counts_and_aggregates_with_json_safe_rows(claims):
    toolkit = claims.as_tools(include_sql=True)

    count = toolkit.call("query_table", {"sql": "SELECT count(*) AS n FROM data WHERE status = 'open'"})
    rows = toolkit.call("query_table", {"sql": "SELECT claim_id, amount, score, filed, description FROM data ORDER BY amount"})

    assert count == {"columns": ["n"], "rows": [[3]], "rows_returned": 1, "rows_total": 1, "truncated": False}
    assert rows["columns"] == ["claim_id", "amount", "score", "filed", "description"]
    assert rows["rows"][0] == ["CLM-5", 150, 1.5, "2026-03-02T00:00:00", "Theft of a bike"]
    assert rows["rows"][1] == ["CLM-2", 300, None, "2026-02-10T00:00:00", "Windshield cracked"]  # NaN -> null
    assert rows["rows"][-1] == ["CLM-6", 9000, 3.0, "2026-04-01T00:00:00", None]
    assert (rows["rows_returned"], rows["rows_total"], rows["truncated"]) == (6, 6, False)
    assert json.loads(json.dumps(rows)) == rows


def test_arguments_may_be_a_json_string_and_helpers_run_the_tool(claims):
    toolkit = claims.as_tools(include_sql=True)

    from_string = toolkit.call("query_table", '{"sql": "SELECT max(amount) FROM data"}')
    (block,) = toolkit.anthropic_tool_results(
        [{"type": "tool_use", "id": "toolu_1", "name": "query_table", "input": {"sql": "SELECT min(amount) FROM data"}}]
    )

    assert from_string["rows"] == [[9000]]
    assert block["is_error"] is False and json.loads(block["content"])["rows"] == [[150]]


def test_results_fit_the_token_cap_and_report_how_many_rows_fit(tmp_path):
    data = pd.DataFrame({"id": range(500), "note": ["water damage in the kitchen " * 3] * 500})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, max_result_tokens=400)

    result = toolkit.call("query_table", {"sql": "SELECT * FROM data ORDER BY id"})

    assert estimate_tokens(json.dumps(result, separators=(",", ":"))) <= 400
    assert 0 < result["rows_returned"] < 500 and result["rows_returned"] == len(result["rows"])
    assert result["rows_total"] == 500 and result["truncated"] is True
    assert [row[0] for row in result["rows"]] == list(range(result["rows_returned"]))
    assert f"{result['rows_returned']} of 500 fetched rows fit" in result["hint"] and "OFFSET" in result["hint"]


def test_row_limit_is_reported_with_an_unknown_total(tmp_path):
    data = pd.DataFrame({"id": range(50), "note": ["water"] * 50})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, sql_max_rows=10)

    result = toolkit.call("query_table", {"sql": "SELECT id FROM data ORDER BY id"})

    assert result["rows"] == [[number] for number in range(10)]
    assert (result["rows_returned"], result["rows_total"], result["truncated"]) == (10, None, True)
    assert "more than 10 rows" in result["hint"]


def test_a_single_oversized_row_has_its_long_text_cut(tmp_path):
    data = pd.DataFrame({"id": [1, 2], "note": ["water " * 5000, "short"]})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, max_result_tokens=300)

    result = toolkit.call("query_table", {"sql": "SELECT id, note FROM data ORDER BY id"})

    assert estimate_tokens(json.dumps(result, separators=(",", ":"))) <= 300
    assert result["rows_returned"] == 1 and result["rows"][0][0] == 1
    assert result["rows"][0][1].startswith("water water") and len(result["rows"][0][1]) < 1200
    assert result["truncated"] is True and "left(column, 200)" in result["hint"]


def test_a_row_that_cannot_be_shortened_returns_no_rows_within_the_cap(tmp_path):
    data = pd.DataFrame({"id": range(3000), "note": ["water"] * 3000})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, max_result_tokens=300)

    result = toolkit.call("query_table", {"sql": "SELECT list(id) AS ids FROM data"})

    assert estimate_tokens(json.dumps(result, separators=(",", ":"))) <= 300
    assert (result["rows"], result["rows_returned"], result["rows_total"], result["truncated"]) == ([], 0, 1, True)


def test_too_many_columns_for_the_cap_is_an_error_the_model_can_fix(tmp_path):
    data = pd.DataFrame({f"a_rather_long_column_name_{number}": ["water"] for number in range(200)})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, max_result_tokens=300)

    result = toolkit.call("query_table", {"sql": "SELECT * FROM data"})

    assert result["error"]["type"] == "invalid_arguments" and result["error"]["hint"] == "Select fewer columns."


@pytest.mark.parametrize(
    "query, fragment, hint",
    [
        ("SELEC 1", "syntax error", "columns: claim_id VARCHAR"),
        ("SELECT nope FROM data", "nope", "columns: claim_id VARCHAR"),
        ("SELECT amount / 'x' FROM data", "Conversion Error", "DuckDB dialect"),
        ("DROP VIEW data", "DROP statements are not allowed", "reads only the table data"),
        ("SELECT 1; SELECT 2", "holds 2 statements", "reads only the table data"),
        ("SELECT * FROM read_csv('/etc/hosts')", "table function 'read_csv' is not allowed", "reads only the table data"),
        ("PRAGMA version", "PRAGMA statements are not allowed", "reads only the table data"),
    ],
)
def test_sql_errors_come_back_as_invalid_arguments_with_a_hint(claims, query, fragment, hint):
    toolkit = claims.as_tools(include_sql=True)

    result = toolkit.call("query_table", {"sql": query})

    assert set(result) == {"error"} and result["error"]["type"] == "invalid_arguments"
    assert fragment in result["error"]["message"] and hint in result["error"]["hint"]
    assert toolkit.usage["errors"] == 1 and toolkit.call_log[-1]["error_type"] == "invalid_arguments"


@pytest.mark.parametrize("arguments", [{}, {"sql": ""}, {"sql": 5}, {"sql": "SELECT 1", "limit": 5}, "not json"])
def test_bad_arguments_are_invalid_arguments(claims, arguments):
    result = claims.as_tools(include_sql=True).call("query_table", arguments)

    assert result["error"]["type"] == "invalid_arguments"


def test_timeout_is_reported_to_the_model_not_raised(claims):
    toolkit = claims.as_tools(include_sql=True, sql_timeout_seconds=0.5)

    result = toolkit.call("query_table", {"sql": "SELECT count(*) FROM range(100000000000)"})

    assert result["error"]["type"] == "invalid_arguments"
    assert "time limit of 0.5 seconds" in result["error"]["message"]
    assert "cheaper" in result["error"]["hint"]


def test_session_budgets_apply_to_the_sql_tool(claims):
    toolkit = claims.as_tools(include_sql=True, max_calls=1)

    first = toolkit.call("query_table", {"sql": "SELECT count(*) FROM data"})
    second = toolkit.call("query_table", {"sql": "SELECT count(*) FROM data"})

    assert first["rows"] == [[6]]
    assert second["error"]["type"] == "budget_exhausted"
    assert toolkit.usage["rejected_calls"] == 1 and toolkit.usage["budget"]["calls_remaining"] == 0


def test_total_token_budget_shrinks_the_sql_result(tmp_path):
    data = pd.DataFrame({"id": range(500), "note": ["water damage in the kitchen"] * 500})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True, max_result_tokens=1000, max_total_result_tokens=1300)

    first = toolkit.call("query_table", {"sql": "SELECT * FROM data ORDER BY id"})
    second = toolkit.call("query_table", {"sql": "SELECT * FROM data ORDER BY id"})

    assert 0 < second["rows_returned"] < first["rows_returned"]
    assert toolkit.usage["result_tokens"] <= 1300
    assert toolkit.call("query_table", {"sql": "SELECT 1"})["error"]["type"] == "budget_exhausted"


def test_usage_call_log_and_observability_cover_the_sql_tool(claims):
    toolkit = claims.as_tools(include_sql=True)
    query = "SELECT status, count(*) FROM data GROUP BY status"

    result = toolkit.call("query_table", {"sql": query})
    toolkit.call("query_table", {"sql": "SELECT nope FROM data"})

    usage = toolkit.usage
    assert (usage["calls"], usage["errors"], usage["embedding_requests"], usage["llm_requests"]) == (2, 1, 0, 0)
    assert usage["by_tool"]["query_table"]["calls"] == 2 and usage["by_tool"]["query_table"]["errors"] == 1
    first, second = toolkit.call_log
    assert first["tool"] == "query_table" and first["arguments"] == {"sql": query} and first["ok"] is True
    assert first["result_tokens"] == estimate_tokens(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    assert first["latency_ms"] >= 0 and second["ok"] is False
    assert usage["result_tokens"] == first["result_tokens"] + second["result_tokens"]

    events = [event for event in claims.observability_events if event["stage"] == "tool"]
    assert [event["event"] for event in events] == ["tool_call_completed"] * 2
    assert events[0]["payload"]["tool"] == "query_table" and events[0]["payload"]["ok"] is True
    assert "arguments" not in events[0]["payload"] and query not in json.dumps(events[0]["payload"])


def test_the_toolkit_never_mutates_the_engines_dataframe(claims, frame):
    assert claims.data is frame
    before = frame.copy(deep=True)
    toolkit = claims.as_tools(include_sql=True)

    for query in ("SELECT * FROM data", "UPDATE data SET amount = 0", "DROP VIEW data", "SUMMARIZE data"):
        toolkit.call("query_table", {"sql": query})

    pd.testing.assert_frame_equal(claims.data, before)
    assert toolkit.call("query_table", {"sql": "SELECT sum(amount) FROM data"})["rows"] == [[15950]]


def test_agent_tools_guide_sql_example_runs_as_written(tmp_path, capsys):
    # The guide's SQL example is fenced as ```py, so the docs test that runs every ```python
    # block (which must work without duckdb) leaves it to this test.
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    guide = (repo_root / "docs" / "agent-tools.md").read_text(encoding="utf-8")
    blocks = [
        block
        for block in re.findall(r"^```py\n(.*?)^```", guide, re.DOTALL | re.MULTILINE)
        if "include_sql=True" in block
    ]
    assert len(blocks) == 1
    engine = _engine(tmp_path, pd.read_csv(repo_root / "samples" / "quickstart" / "insurance_claims.csv"))

    exec(compile(blocks[0], "docs/agent-tools.md", "exec"), {"__name__": "__main__", "rag_engine": engine})

    output = capsys.readouterr().out
    assert "['search', 'get_record', 'describe_index', 'grep', 'query_table']" in output
    assert "['status', 'claims'] [['approved', 4], ['denied', 2], ['under review', 2]]" in output
    assert "DELETE statements are not allowed. Only one read-only SELECT statement over the table 'data'" in output


def test_sql_tool_is_refused_for_a_document_engine(tmp_path):
    data = pd.DataFrame(
        [{"text": "water damage", "metadata": {}, "source_path": "/docs/letter.txt", "parser_name": "fallback/plain_text"}]
    )
    engine = _engine(tmp_path, data, file_name="letter.txt")

    with pytest.raises(ValueError, match="include_sql=True needs a table"):
        engine.as_tools(include_sql=True)
    assert [spec.name for spec in engine.as_tools().specs] == ["search", "get_record", "describe_index", "grep"]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"sql_max_rows": 0}, "sql_max_rows must be an integer >= 1"),
        ({"sql_timeout_seconds": 0}, "sql_timeout_seconds must be a number > 0"),
    ],
)
def test_invalid_sql_options_are_rejected(claims, options, message):
    with pytest.raises(ValueError, match=message):
        claims.as_tools(include_sql=True, **options)


# --- Review fixes ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "SELECT " + "(SELECT " * 32 + "1" + ")" * 32,  # planning time doubles per level; ran past 45 s
        "SELECT " + "EXISTS (SELECT 1 WHERE " * 30 + "true" + ")" * 30,
        "SELECT " + "list_transform([1], x -> " * 24 + "x" + ")" * 24,
        "SELECT levenshtein(repeat('a', 60000), repeat('b', 60000))",
        "SELECT damerau_levenshtein(claim_id, status) FROM data",
        "SELECT rpad('', 2000000000, 'x')",
        "SELECT REPEAT('x', 100000000) FROM range(1000)",
        "/*" * 8000 + "*/" * 8000 + "SELECT 1",  # the parser is quadratic on nested comments
        "SELECT 1 WHERE " + " OR ".join(["claim_id = 'x'"] * 2000),
    ],
)
def test_queries_that_outran_the_time_limit_in_review_are_refused_quickly(frame, query):
    started = time.perf_counter()
    with pytest.raises(SqlQueryError) as refused:
        run_readonly_query(frame, query, timeout_seconds=2)

    assert refused.value.kind == "rejected"
    assert time.perf_counter() - started < 2


def test_ordinary_nesting_is_still_allowed(frame):
    nested = "SELECT " + "(SELECT " * 6 + "count(*) FROM data" + ")" * 6
    derived = "SELECT * FROM " + "(SELECT * FROM " * 20 + "data" + ")" * 20 + " LIMIT 1"
    both = (
        "WITH open AS (SELECT * FROM data WHERE status = 'open') "
        "SELECT claim_id FROM open WHERE amount > (SELECT avg(amount) FROM data) "
        "AND EXISTS (SELECT 1 FROM data d WHERE d.status = 'closed')"
    )

    assert run_readonly_query(frame, nested).rows == [(6,)]
    assert len(run_readonly_query(frame, derived).rows) == 1
    assert run_readonly_query(frame, both).rows == [("CLM-3",)]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM " + "(SELECT * FROM " * 400 + "data" + ")" * 400,
        "SELECT " + "abs(" * 900 + "1" + ")" * 900,
        "SELECT " + "NOT " * 500 + "true",
        "SELECT " + "[" * 900 + "1" + "]" * 900,
        "SELECT '\ud83d'",  # half of a surrogate pair, which JSON can carry
    ],
)
def test_deeply_nested_or_malformed_queries_are_structured_errors(claims, query):
    toolkit = claims.as_tools(include_sql=True)

    result = toolkit.call("query_table", {"sql": query})

    assert result["error"]["type"] == "invalid_arguments", result
    assert len(json.dumps(result)) < 1500


@pytest.mark.parametrize("query", ['SELECT * FROM "' + "t" * 50_000 + '"', "SELECT * FROM " + "t" * 9_000 + "()"])
def test_a_refusal_does_not_echo_a_long_name(claims, query):
    toolkit = claims.as_tools(include_sql=True)

    result = toolkit.call("query_table", {"sql": query})

    assert result["error"]["type"] == "invalid_arguments"
    assert len(json.dumps(result)) < 1500


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), 0, 10**6])
def test_a_timeout_that_would_not_limit_is_rejected(claims, frame, timeout):
    with pytest.raises(ValueError):
        run_readonly_query(frame, "SELECT 1", timeout_seconds=timeout)
    with pytest.raises(ValueError):
        claims.as_tools(include_sql=True, sql_timeout_seconds=timeout)


def test_a_table_duckdb_cannot_read_is_reported_not_raised_raw(tmp_path):
    odd = pd.DataFrame({"when": pd.period_range("2026-01", periods=3, freq="M"), "note": ["a", "b", "c"]})

    with pytest.raises(SqlQueryError):
        describe_table(odd)
    with pytest.raises(SqlQueryError):
        run_readonly_query(odd, "SELECT count(*) FROM data")


def test_the_time_limit_covers_checking_the_query(frame, monkeypatch):
    real = sql_module._validated_statement

    def slow_check(connection, sql, allowed_tables=None):
        time.sleep(0.4)
        return real(connection, sql, allowed_tables or frozenset({sql_module.TABLE_NAME}))

    monkeypatch.setattr(sql_module, "_validated_statement", slow_check)

    with pytest.raises(SqlQueryError) as stopped:
        run_readonly_query(frame, "SELECT count(*) FROM data", timeout_seconds=0.1)

    assert stopped.value.kind == "timeout"


def test_columns_named_like_keywords_are_shown_quoted(tmp_path):
    data = pd.DataFrame({"select": [1, 2], "from": [3, 4], "amount": [5, 6]})
    toolkit = _engine(tmp_path, data).as_tools(include_sql=True)

    description = {spec.name: spec.description for spec in toolkit.specs}["query_table"]

    assert '"select" BIGINT, "from" BIGINT, amount BIGINT' in description
    assert toolkit.call("query_table", {"sql": 'SELECT sum("select") FROM data'})["rows"] == [[3]]


def test_settings_that_depend_on_each_other_are_applied_in_order_not_at_connect_time():
    # DuckDB applies connect-time settings in a platform-dependent order. With temp_directory and
    # enable_external_access both given at connect time, opening the database failed on Linux.
    statements = list(sql_module._LOCKDOWN_STATEMENTS)
    position = {statement.split()[1]: index for index, statement in enumerate(statements)}

    assert not {"temp_directory", "max_temp_directory_size", "enable_external_access"} & set(sql_module._CONNECT_CONFIG)
    assert position["temp_directory"] < position["enable_external_access"]
    assert position["max_temp_directory_size"] < position["enable_external_access"]
    assert statements[-1] == "SET lock_configuration = true"

    # The order the other way round is the failure itself.
    connection = duckdb.connect(":memory:", config={"enable_external_access": False})
    try:
        with pytest.raises(duckdb.Error):
            connection.execute("SET temp_directory = ''")
    finally:
        connection.close()
