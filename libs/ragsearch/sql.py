"""
Read-only SQL over an engine's table (#148, ADR-0009).

    pip install 'ragsearch[sql]'

    from ragsearch.sql import run_readonly_query
    result = run_readonly_query(engine.data, "SELECT status, count(*) FROM data GROUP BY status")
    result.columns, result.rows

The DataFrame is visible to the query as one table named ``data`` (``TABLE_NAME``). The query text
is treated as untrusted: it usually comes from a model, which can be wrong or steered by text in
the data. Every query runs in its own in-memory DuckDB database that is thrown away afterwards, and
is checked and contained in layers:

1. Statement check: exactly one statement, of DuckDB's statement type ``SELECT``, starting with
   ``SELECT``, ``WITH``, ``FROM``, ``VALUES``, ``DESCRIBE`` or ``SUMMARIZE``.
2. Syntax-tree check: the only table is ``data`` (plus the query's own CTEs), the only table
   functions are the ones in ``ALLOWED_TABLE_FUNCTIONS``, and a few scalar functions are refused.
3. Sandbox: external access is disabled, the local file system is disabled, there is no temporary
   directory, extensions cannot be installed or loaded, memory and threads are capped, and the
   configuration is locked. This holds even if checks 1 and 2 are bypassed.
4. Bounds: a row limit and a wall-clock timeout.

The DataFrame is registered as a scan, which DuckDB cannot write to, so it is never modified.
``duckdb`` is an optional extra; nothing here is imported by the base install.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from typing import Any, List, Optional, Tuple

from .errors import MissingOptionalDependencyError, RagSearchError

# The name under which the engine's DataFrame is visible to queries.
TABLE_NAME = "data"
DEFAULT_MAX_ROWS = 1000
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MEMORY_LIMIT = "1GB"
DEFAULT_THREADS = 2
# Longest DuckDB error message passed on to the caller.
MAX_ERROR_CHARS = 600

# Table functions a query may call. Everything else that DuckDB offers as a table function reads
# files, lists system state or changes the session (read_csv, glob, duckdb_settings, enable_logging,
# query, ...), so this is an allowlist.
ALLOWED_TABLE_FUNCTIONS = frozenset({"range", "generate_series", "unnest", "json_each", "json_tree"})
# Scalar functions refused by name: they read the process environment or DuckDB's settings (which
# hold local directory names), write to DuckDB's log, or only burn time.
DENIED_SCALAR_FUNCTIONS = frozenset({"getenv", "current_setting", "write_log", "sleep_ms"})
_ALLOWED_FIRST_KEYWORDS = frozenset({"select", "with", "from", "values", "describe", "summarize"})
_ALLOWED_SHOW_TYPES = frozenset({"DESCRIBE", "SUMMARY"})

_ONLY_SELECT = (
    f"Only one read-only SELECT statement over the table '{TABLE_NAME}' is allowed "
    "(SELECT, WITH ... SELECT, DESCRIBE data, SUMMARIZE data)."
)

# Applied when the database is created, before any query text is seen.
_CONNECT_CONFIG = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "allow_community_extensions": False,
    "allow_unsigned_extensions": False,
    # An in-memory database otherwise spills large sorts and joins to ./.tmp in the working directory.
    "temp_directory": "",
    "max_temp_directory_size": "0KB",
    "enable_external_access": False,
}


class SqlQueryError(RagSearchError):
    """A query that was refused or that failed. ``kind`` is ``rejected``, ``failed``, ``timeout`` or ``resources``."""

    def __init__(self, message: str, kind: str = "failed", cause: Optional[Exception] = None):
        super().__init__(message, cause=cause)
        self.kind = kind


@dataclass(frozen=True)
class SqlResult:
    """Rows of one query. ``truncated`` is True when the row limit cut the result short."""

    columns: List[str]
    column_types: List[str]
    rows: List[Tuple[Any, ...]]
    truncated: bool
    elapsed_ms: float


def import_duckdb():
    """Import the optional ``duckdb`` package, with a clear error if it is missing."""
    try:
        import duckdb
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "The SQL tool needs the optional 'sql' extra (duckdb), which is not installed. "
            "Install it with: pip install 'ragsearch[sql]'",
            cause=exc,
        ) from exc
    return duckdb


def _connect(data, memory_limit: str, threads: int):
    """Open a locked-down in-memory database with ``data`` registered as ``TABLE_NAME``."""
    duckdb = import_duckdb()
    connection = duckdb.connect(":memory:", config={**_CONNECT_CONFIG, "memory_limit": memory_limit, "threads": threads})
    try:
        # A scan over the caller's frame: DuckDB reads it and has no way to write to it.
        connection.register(TABLE_NAME, data)
        # Timestamps with a time zone are returned in UTC, not in the machine's zone.
        connection.execute("SET TimeZone = 'UTC'")
        connection.execute("SET disabled_filesystems = 'LocalFileSystem'")
        # Last: from here on no setting above can be changed, by the query or by anything else.
        connection.execute("SET lock_configuration = true")
    except Exception:
        connection.close()
        raise
    return connection


def _first_keyword(sql: str) -> str:
    """The first word of ``sql`` after leading whitespace, comments and opening parentheses."""
    position = 0
    while position < len(sql):
        if sql[position].isspace() or sql[position] in "(﻿":
            position += 1
        elif sql.startswith("--", position):
            end = sql.find("\n", position)
            position = len(sql) if end == -1 else end + 1
        elif sql.startswith("/*", position):
            depth, position = 1, position + 2
            while depth and position < len(sql):  # block comments nest
                if sql.startswith("/*", position):
                    depth, position = depth + 1, position + 2
                elif sql.startswith("*/", position):
                    depth, position = depth - 1, position + 2
                else:
                    position += 1
        else:
            break
    match = re.match(r"[A-Za-z_]+", sql[position:])
    return match.group(0).lower() if match else ""


def _message(error: Exception) -> str:
    text = str(error).strip()
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + " ..."


def _catalog_relations(connection) -> set:
    """Lower-cased names of every table and view the database already has (system views included)."""
    rows = connection.execute(
        "SELECT lower(view_name) FROM duckdb_views() UNION ALL SELECT lower(table_name) FROM duckdb_tables()"
    ).fetchall()
    return {row[0] for row in rows}


def _check_tree(node: Any, cte_names: set, problems: List[str]) -> None:
    """Walk DuckDB's serialized syntax tree and record every reference that is not allowed."""
    if isinstance(node, list):
        for item in node:
            _check_tree(item, cte_names, problems)
        return
    if not isinstance(node, dict):
        return
    node_type = node.get("type")
    if node_type == "BASE_TABLE":
        name = str(node.get("table_name") or "")
        qualified = node.get("catalog_name") or node.get("schema_name")
        if qualified or (name.lower() != TABLE_NAME and name.lower() not in cte_names):
            problems.append(f"table '{name}' cannot be queried")
    elif node_type == "TABLE_FUNCTION":
        function = node.get("function") if isinstance(node.get("function"), dict) else {}
        name = str(function.get("function_name") or "")
        if name.lower() not in ALLOWED_TABLE_FUNCTIONS or function.get("schema") or function.get("catalog"):
            problems.append(f"table function '{name or '?'}' is not allowed")
        # The function's arguments, filter and ordering are ordinary expressions.
        _check_tree({key: value for key, value in function.items() if key != "function_name"}, cte_names, problems)
        for key, value in node.items():
            if key != "function":
                _check_tree(value, cte_names, problems)
        return
    elif node_type == "SHOW_REF":
        if node.get("show_type") not in _ALLOWED_SHOW_TYPES or node.get("table_name") or node.get("schema_name"):
            problems.append(f"SHOW is not available; use DESCRIBE {TABLE_NAME}")
    elif node.get("class") == "FUNCTION" and str(node.get("function_name") or "").lower() in DENIED_SCALAR_FUNCTIONS:
        problems.append(f"function '{node['function_name']}' is not allowed")
    for value in node.values():
        _check_tree(value, cte_names, problems)


def _collect_cte_names(node: Any, names: set) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_cte_names(item, names)
    elif isinstance(node, dict):
        cte_map = node.get("cte_map")
        if isinstance(cte_map, dict):
            names.update(str(entry.get("key", "")).lower() for entry in cte_map.get("map") or [])
        for value in node.values():
            _collect_cte_names(value, names)


def _validated_statement(connection, sql: str):
    """Return the single SELECT statement in ``sql`` as a DuckDB statement object, or raise ``SqlQueryError``.

    Parsing happens on the locked-down connection, because DuckDB's parser itself opens files for
    some statements (``IMPORT DATABASE``).
    """
    duckdb = import_duckdb()
    if not isinstance(sql, str) or not sql.strip():
        raise SqlQueryError("The query is empty. " + _ONLY_SELECT, kind="rejected")
    try:
        statements = connection.extract_statements(sql)
    except duckdb.Error as error:
        raise SqlQueryError(_message(error), kind="failed", cause=error) from error
    if len(statements) != 1:
        pivot = (
            " DuckDB runs PIVOT without an IN (...) list as two statements; list the values with IN, "
            "or use conditional aggregates such as sum(x) FILTER (WHERE y = 'a')."
            if re.search(r"\bpivot\b", sql, re.IGNORECASE)
            else ""
        )
        raise SqlQueryError(
            f"The query holds {len(statements)} statements. " + _ONLY_SELECT + pivot, kind="rejected"
        )
    statement = statements[0]
    statement_type = str(statement.type).rsplit(".", 1)[-1]
    keyword = _first_keyword(sql)
    if statement_type != "SELECT" or keyword not in _ALLOWED_FIRST_KEYWORDS:
        raise SqlQueryError(
            f"{keyword.upper() or statement_type} statements are not allowed. " + _ONLY_SELECT, kind="rejected"
        )

    try:
        serialized = connection.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
        tree = json.loads(serialized)
    except (duckdb.Error, ValueError, TypeError) as error:
        raise SqlQueryError("The query could not be analysed. " + _ONLY_SELECT, kind="rejected", cause=error) from error
    if not isinstance(tree, dict) or tree.get("error") or len(tree.get("statements") or []) != 1:
        detail = str(tree.get("error_message") or "") if isinstance(tree, dict) else ""
        raise SqlQueryError(
            ("This form of query is not supported" + (f" ({detail})" if detail else "") + ". ") + _ONLY_SELECT,
            kind="rejected",
        )
    cte_names: set = set()
    _collect_cte_names(tree, cte_names)
    # A CTE may not take the name of a system view: outside the CTE's scope that name would
    # still reach the system view.
    shadowing = sorted((cte_names & _catalog_relations(connection)) - {TABLE_NAME})
    problems: List[str] = [f"a CTE cannot be named '{name}'" for name in shadowing]
    _check_tree(tree, cte_names, problems)
    if problems:
        unique = list(dict.fromkeys(problems))
        raise SqlQueryError(
            "Not allowed: " + "; ".join(unique[:5]) + f". Only the table '{TABLE_NAME}' can be queried.",
            kind="rejected",
        )
    return statement


def _plain(value: Any) -> Any:
    """Turn DuckDB's Decimal results into int or float; other values pass through."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def check_limits(max_rows: int, timeout_seconds: float) -> None:
    """Raise ``ValueError`` unless ``max_rows`` and ``timeout_seconds`` are usable limits."""
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be an integer >= 1")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be a number > 0")


def describe_table(data, *, memory_limit: str = DEFAULT_MEMORY_LIMIT, threads: int = DEFAULT_THREADS) -> List[Tuple[str, str]]:
    """The ``(column name, DuckDB type)`` pairs of ``data`` as queries see them."""
    connection = _connect(data, memory_limit, threads)
    try:
        return [(str(row[0]), str(row[1])) for row in connection.execute(f"DESCRIBE {TABLE_NAME}").fetchall()]
    finally:
        connection.close()


def validate_query(data, sql: str, *, memory_limit: str = DEFAULT_MEMORY_LIMIT, threads: int = DEFAULT_THREADS) -> None:
    """Raise ``SqlQueryError`` if ``sql`` is not a single allowed SELECT over ``data``. Does not run it."""
    connection = _connect(data, memory_limit, threads)
    try:
        _validated_statement(connection, sql)
    finally:
        connection.close()


def run_readonly_query(
    data,
    sql: str,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
) -> SqlResult:
    """Run one read-only SELECT against the DataFrame ``data``, visible as the table ``data``.

    Returns at most ``max_rows`` rows; ``truncated`` tells whether there were more. The query is
    interrupted after ``timeout_seconds``. Raises ``SqlQueryError`` when the query is refused
    (``kind="rejected"``), fails in DuckDB (``"failed"``), runs out of time (``"timeout"``) or of
    memory (``"resources"``), and ``MissingOptionalDependencyError`` when duckdb is not installed.
    """
    check_limits(max_rows, timeout_seconds)
    duckdb = import_duckdb()
    started = perf_counter()
    connection = _connect(data, memory_limit, threads)
    timed_out = threading.Event()

    def interrupt() -> None:
        timed_out.set()
        try:
            connection.interrupt()
        except Exception:  # the query finished and the connection closed in the meantime
            pass

    timer = threading.Timer(timeout_seconds, interrupt)
    timer.daemon = True
    try:
        statement = _validated_statement(connection, sql)
        timer.start()
        try:
            # Results are streamed, so fetching max_rows + 1 rows does not compute the rest.
            cursor = connection.execute(statement)
            description = cursor.description or []
            fetched = cursor.fetchmany(max_rows + 1)
        except duckdb.Error as error:
            if timed_out.is_set() or isinstance(error, duckdb.InterruptException):
                raise SqlQueryError(
                    f"The query was stopped after the time limit of {timeout_seconds:g} seconds.",
                    kind="timeout",
                    cause=error,
                ) from error
            kind = "resources" if isinstance(error, duckdb.OutOfMemoryException) else "failed"
            raise SqlQueryError(_message(error), kind=kind, cause=error) from error
    finally:
        timer.cancel()
        connection.close()

    return SqlResult(
        columns=[str(column[0]) for column in description],
        column_types=[str(column[1]) for column in description],
        rows=[tuple(_plain(value) for value in row) for row in fetched[:max_rows]],
        truncated=len(fetched) > max_rows,
        elapsed_ms=round((perf_counter() - started) * 1000.0, 3),
    )
