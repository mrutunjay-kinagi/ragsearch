"""
Read-only SQL over an engine's table (#148, ADR-0009).

    pip install 'ragsearch[sql]'

    from ragsearch.sql import run_readonly_query
    result = run_readonly_query(engine.data, "SELECT status, count(*) FROM data GROUP BY status")
    result.columns, result.rows

A single DataFrame is visible to the query as one table named ``data`` (``TABLE_NAME``); a mapping
of name to DataFrame registers each frame under its name, so one query can join several tables
(ADR-0019). The query text
is treated as untrusted: it usually comes from a model, which can be wrong or steered by text in
the data. Every query runs in its own in-memory DuckDB database that is thrown away afterwards, and
is checked and contained in layers:

1. Statement check: exactly one statement, of DuckDB's statement type ``SELECT``, starting with
   ``SELECT``, ``WITH``, ``FROM``, ``VALUES``, ``DESCRIBE`` or ``SUMMARIZE``.
2. Syntax-tree check: the only tables are the registered ones (plus the query's own CTEs), the only table
   functions are the ones in ``ALLOWED_TABLE_FUNCTIONS``, and a few scalar functions are refused.
3. Sandbox: external access is disabled, the local file system is disabled, there is no temporary
   directory, extensions cannot be installed or loaded, memory and threads are capped, and the
   configuration is locked. For files, network, extensions and settings this holds even if checks
   1 and 2 are bypassed; keeping DuckDB's own logging off stdout relies on checks 1 and 2.
4. Bounds: a row limit, a wall-clock timeout, a limit on the length of the query text and on how
   deeply subqueries and lambdas nest, and no functions whose cost grows without bound in one
   call (``repeat``, the edit-distance functions).

The timeout interrupts a running query, but DuckDB cannot be interrupted while it plans a query or
inside one function call on one value. The length, nesting and function limits exist to keep those
phases short; they make a long stall unlikely, not impossible (sorting a very large generated
list is one remaining way to run several seconds past the limit). A caller that needs a hard
bound should run the tool in a process it can kill. The memory limit covers DuckDB; converting a
very large value to JSON afterwards can use about as much again.

The DataFrame is registered as a scan, which DuckDB cannot write to, so it is never modified.
``duckdb`` is an optional extra; nothing here is imported by the base install.
"""

from __future__ import annotations

import json
import math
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
# Longest error message passed on to the caller, and the longest name quoted inside one.
MAX_ERROR_CHARS = 600
_MAX_NAME_CHARS = 60
# Longest query text. DuckDB's parser is slower than linear on some inputs (nested comments), and
# parsing cannot be interrupted.
MAX_SQL_CHARS = 10_000
# Deepest nesting of subqueries in expressions (scalar, EXISTS, IN) and of lambdas. DuckDB's planning
# time doubles with each level and cannot be interrupted; at this depth it is a few milliseconds.
MAX_SUBQUERY_DEPTH = 8
# Deepest nesting of anything in the syntax tree (function calls, parentheses, list literals).
MAX_TREE_DEPTH = 400
MAX_TIMEOUT_SECONDS = 3600.0

# Table functions a query may call. Everything else that DuckDB offers as a table function reads
# files, lists system state or changes the session (read_csv, glob, duckdb_settings, enable_logging,
# query, ...), so this is an allowlist.
ALLOWED_TABLE_FUNCTIONS = frozenset({"range", "generate_series", "unnest", "json_each", "json_tree"})
# Scalar functions refused by name: they read the process environment or DuckDB's settings (which
# hold local directory names), write to DuckDB's log, or only burn time. The second group can run
# for minutes inside one call, where the timeout cannot interrupt: text built to any length, and
# edit distances, whose cost is the product of both lengths.
DENIED_SCALAR_FUNCTIONS = frozenset(
    {"getenv", "current_setting", "write_log", "sleep_ms"}
    | {"repeat", "rpad", "lpad"}
    | {"levenshtein", "editdist3", "damerau_levenshtein", "jaro_similarity", "jaro_winkler_similarity"}
)
_ALLOWED_FIRST_KEYWORDS = frozenset({"select", "with", "from", "values", "describe", "summarize"})
_ALLOWED_SHOW_TYPES = frozenset({"DESCRIBE", "SUMMARY"})

def _only_select(allowed_tables) -> str:
    names = sorted(allowed_tables)
    if names == [TABLE_NAME]:
        return (
            f"Only one read-only SELECT statement over the table '{TABLE_NAME}' is allowed "
            "(SELECT, WITH ... SELECT, DESCRIBE data, SUMMARIZE data)."
        )
    shown = ", ".join(f"'{name}'" for name in names)
    return (
        f"Only one read-only SELECT statement over the tables {shown} is allowed "
        "(SELECT, WITH ... SELECT, DESCRIBE <table>, SUMMARIZE <table>)."
    )


_ONLY_SELECT = _only_select({TABLE_NAME})

# Applied when the database is created, before any query text is seen. Only settings that do not
# depend on each other belong here: DuckDB applies them in an order that differs between platforms.
_CONNECT_CONFIG = {
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "allow_community_extensions": False,
    "allow_unsigned_extensions": False,
}
# Applied next, in this order. The temporary directory must be set before external access is
# switched off, because DuckDB refuses to change it afterwards. (Given together at connect time,
# this worked on macOS and failed on Linux with "Modifying the temp_directory has been disabled".)
_LOCKDOWN_STATEMENTS = (
    # An in-memory database otherwise spills large sorts and joins to ./.tmp in the working directory.
    "SET temp_directory = ''",
    "SET max_temp_directory_size = '0KB'",
    "SET enable_external_access = false",
    # Timestamps with a time zone are returned in UTC, not in the machine's zone.
    "SET TimeZone = 'UTC'",
    "SET disabled_filesystems = 'LocalFileSystem'",
    # Last: from here on no setting above can be changed, by the query or by anything else.
    "SET lock_configuration = true",
)


class SqlQueryError(RagSearchError):
    """A query that was refused or that failed. ``kind`` is ``rejected``, ``failed``, ``timeout`` or ``resources``."""

    def __init__(self, message: str, kind: str = "failed", cause: Optional[Exception] = None):
        if len(message) > MAX_ERROR_CHARS:
            message = message[:MAX_ERROR_CHARS] + " ..."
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


def _as_tables(data) -> dict:
    """``data`` as a ``{table name: DataFrame}`` mapping.

    A plain DataFrame is the historical single table, named ``data``. A
    mapping registers each frame under its key (ADR-0019); names must be
    plain SQL identifiers, lower-cased here so the syntax-tree check and
    DuckDB agree on them whatever case the query uses.
    """
    if isinstance(data, dict):
        if not data:
            raise SqlQueryError("No tables were given to query.", kind="rejected")
        tables = {}
        for name, frame in data.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise SqlQueryError(
                    f"Table name {name!r} is not a plain SQL identifier.", kind="rejected"
                )
            if name.lower() in tables:
                raise SqlQueryError(f"Table name {name!r} is given twice.", kind="rejected")
            tables[name.lower()] = frame
        return tables
    return {TABLE_NAME: data}


def _connect(data, memory_limit: str, threads: int):
    """Open a locked-down in-memory database with the table(s) registered."""
    duckdb = import_duckdb()
    tables = _as_tables(data)
    connection = duckdb.connect(":memory:", config={**_CONNECT_CONFIG, "memory_limit": memory_limit, "threads": threads})
    try:
        for name, frame in tables.items():
            try:
                # A scan over the caller's frame: DuckDB reads it and has no way to write to it.
                connection.register(name, frame)
            except duckdb.Error as error:
                raise SqlQueryError(
                    f"The table '{name}' cannot be queried with SQL: {_message(error)}",
                    kind="failed",
                    cause=error,
                ) from error
        for statement in _LOCKDOWN_STATEMENTS:
            connection.execute(statement)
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


def _short(name: str) -> str:
    return name if len(name) <= _MAX_NAME_CHARS else name[:_MAX_NAME_CHARS] + "..."


def _check_tree(tree: Any, problems: List[str], allowed_tables=frozenset({TABLE_NAME})) -> set:
    """Walk DuckDB's serialized syntax tree, record every reference that is not allowed, and return
    the lower-cased names of the query's CTEs.

    The walk uses its own stack: a query can nest deeper than Python's recursion limit. Raises
    ``SqlQueryError`` when the query nests too deeply.
    """
    cte_names: set = set()
    tables: List[str] = []
    # Entries: (node, depth in the tree, depth of expression subqueries and lambdas).
    stack: List[Tuple[Any, int, int]] = [(tree, 0, 0)]
    while stack:
        node, depth, nested = stack.pop()
        if depth > MAX_TREE_DEPTH:
            raise SqlQueryError("The query is nested too deeply. Simplify it.", kind="rejected")
        if isinstance(node, list):
            stack.extend((item, depth + 1, nested) for item in node)
            continue
        if not isinstance(node, dict):
            continue
        if node.get("class") in ("SUBQUERY", "LAMBDA"):
            nested += 1
            if nested > MAX_SUBQUERY_DEPTH:
                raise SqlQueryError(
                    f"Subqueries and lambdas may nest at most {MAX_SUBQUERY_DEPTH} levels deep. Use joins "
                    "or WITH (common table expressions) instead of nesting.",
                    kind="rejected",
                )
        cte_map = node.get("cte_map")
        if isinstance(cte_map, dict):
            for entry in cte_map.get("map") or []:
                if isinstance(entry, dict):
                    cte_names.add(str(entry.get("key", "")).lower())
        node_type = node.get("type")
        if node_type == "BASE_TABLE":
            name = str(node.get("table_name") or "")
            if node.get("catalog_name") or node.get("schema_name"):
                problems.append(f"table '{_short(name)}' cannot be queried")
            else:
                tables.append(name)
        elif node_type == "TABLE_FUNCTION":
            function = node.get("function") if isinstance(node.get("function"), dict) else {}
            name = str(function.get("function_name") or "")
            if name.lower() not in ALLOWED_TABLE_FUNCTIONS or function.get("schema") or function.get("catalog"):
                problems.append(f"table function '{_short(name) or '?'}' is not allowed")
            # The function's arguments, filter and ordering are ordinary expressions.
            stack.append(({key: value for key, value in function.items() if key != "function_name"}, depth + 1, nested))
            stack.extend((value, depth + 1, nested) for key, value in node.items() if key != "function")
            continue
        elif node_type == "SHOW_REF":
            if node.get("show_type") not in _ALLOWED_SHOW_TYPES or node.get("table_name") or node.get("schema_name"):
                target = TABLE_NAME if set(allowed_tables) == {TABLE_NAME} else "<table>"
                problems.append(f"SHOW is not available; use DESCRIBE {target}")
        elif node.get("class") == "FUNCTION" and str(node.get("function_name") or "").lower() in DENIED_SCALAR_FUNCTIONS:
            problems.append(f"function '{node['function_name']}' is not allowed")
        stack.extend((value, depth + 1, nested) for value in node.values())
    # Tables are judged once every CTE name is known, wherever in the query the CTE is defined.
    for name in reversed(tables):
        if name.lower() not in allowed_tables and name.lower() not in cte_names:
            problems.append(f"table '{_short(name)}' cannot be queried")
    return cte_names


def _validated_statement(connection, sql: str, allowed_tables=frozenset({TABLE_NAME})):
    """Return the single SELECT statement in ``sql`` as a DuckDB statement object, or raise ``SqlQueryError``.

    Parsing happens on the locked-down connection, because DuckDB's parser itself opens files for
    some statements (``IMPORT DATABASE``).
    """
    duckdb = import_duckdb()
    if not isinstance(sql, str) or not sql.strip():
        raise SqlQueryError("The query is empty. " + _only_select(allowed_tables), kind="rejected")
    if len(sql) > MAX_SQL_CHARS:
        raise SqlQueryError(
            f"The query is {len(sql)} characters long; the limit is {MAX_SQL_CHARS}. Write a shorter query.",
            kind="rejected",
        )
    try:
        sql.encode("utf-8")
    except UnicodeEncodeError as error:
        raise SqlQueryError(
            "The query holds a character that is not valid text (half of a surrogate pair). Remove it.",
            kind="rejected",
            cause=error,
        ) from error
    try:
        statements = connection.extract_statements(sql)
    except duckdb.Error as error:
        raise SqlQueryError(_message(error), kind="failed", cause=error) from error
    except (TypeError, ValueError, RecursionError) as error:
        raise SqlQueryError("The query could not be read. " + _only_select(allowed_tables), kind="rejected", cause=error) from error
    if len(statements) != 1:
        pivot = (
            " DuckDB runs PIVOT without an IN (...) list as two statements; list the values with IN, "
            "or use conditional aggregates such as sum(x) FILTER (WHERE y = 'a')."
            if re.search(r"\bpivot\b", sql, re.IGNORECASE)
            else ""
        )
        raise SqlQueryError(
            f"The query holds {len(statements)} statements. " + _only_select(allowed_tables) + pivot, kind="rejected"
        )
    statement = statements[0]
    statement_type = str(statement.type).rsplit(".", 1)[-1]
    keyword = _first_keyword(sql)
    if statement_type != "SELECT" or keyword not in _ALLOWED_FIRST_KEYWORDS:
        raise SqlQueryError(
            f"{keyword.upper() or statement_type} statements are not allowed. " + _only_select(allowed_tables), kind="rejected"
        )

    try:
        serialized = connection.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
        tree = json.loads(serialized)
    except (duckdb.Error, ValueError, TypeError, RecursionError) as error:
        raise SqlQueryError(
            "The query could not be analysed (it may be nested too deeply). " + _only_select(allowed_tables),
            kind="rejected",
            cause=error,
        ) from error
    if not isinstance(tree, dict) or tree.get("error") or len(tree.get("statements") or []) != 1:
        detail = str(tree.get("error_message") or "") if isinstance(tree, dict) else ""
        raise SqlQueryError(
            ("This form of query is not supported" + (f" ({detail})" if detail else "") + ". ") + _only_select(allowed_tables),
            kind="rejected",
        )
    problems: List[str] = []
    cte_names = _check_tree(tree, problems, allowed_tables)
    # A CTE may not take the name of a system view: outside the CTE's scope that name would
    # still reach the system view.
    shadowing = sorted((cte_names & _catalog_relations(connection)) - set(allowed_tables))
    problems = [f"a CTE cannot be named '{_short(name)}'" for name in shadowing] + problems
    if problems:
        unique = list(dict.fromkeys(problems))
        names = ", ".join(f"'{name}'" for name in sorted(allowed_tables))
        only = f"Only the table {names} can be queried." if len(allowed_tables) == 1 else (
            f"Only the tables {names} can be queried."
        )
        raise SqlQueryError(
            "Not allowed: " + "; ".join(unique[:5]) + ". " + only,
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
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS
    ):
        raise ValueError(f"timeout_seconds must be a number > 0 and at most {MAX_TIMEOUT_SECONDS:g}")


def describe_table(data, *, memory_limit: str = DEFAULT_MEMORY_LIMIT, threads: int = DEFAULT_THREADS) -> List[Tuple[str, str]]:
    """The ``(column name, DuckDB type)`` pairs of ``data`` as queries see them.

    ``data`` is one DataFrame (the table ``data``). For several tables use
    ``describe_tables``. Raises ``SqlQueryError`` when DuckDB cannot read the
    frame (no columns, or a column type it does not support).
    """
    return describe_tables(data, memory_limit=memory_limit, threads=threads)[TABLE_NAME]


def describe_tables(data, *, memory_limit: str = DEFAULT_MEMORY_LIMIT, threads: int = DEFAULT_THREADS) -> dict:
    """``{table name: [(column name, DuckDB type), ...]}`` for one frame or a name-to-frame mapping."""
    duckdb = import_duckdb()
    tables = _as_tables(data)
    connection = _connect(tables, memory_limit, threads)
    try:
        described = {}
        for name in tables:
            try:
                described[name] = [
                    (str(row[0]), str(row[1]))
                    for row in connection.execute(f'DESCRIBE "{name}"').fetchall()
                ]
            except duckdb.Error as error:
                raise SqlQueryError(
                    f"The table '{name}' cannot be queried with SQL: {_message(error)}",
                    kind="failed",
                    cause=error,
                ) from error
        return described
    finally:
        connection.close()


_RESERVED_WORDS: Optional[frozenset] = None


def reserved_words() -> frozenset:
    """DuckDB's reserved words, lower-cased: a column with one of these names must be quoted."""
    global _RESERVED_WORDS
    if _RESERVED_WORDS is None:
        connection = import_duckdb().connect(":memory:")
        try:
            rows = connection.execute(
                "SELECT lower(keyword_name) FROM duckdb_keywords() WHERE keyword_category = 'reserved'"
            ).fetchall()
        finally:
            connection.close()
        _RESERVED_WORDS = frozenset(row[0] for row in rows)
    return _RESERVED_WORDS


def validate_query(data, sql: str, *, memory_limit: str = DEFAULT_MEMORY_LIMIT, threads: int = DEFAULT_THREADS) -> None:
    """Raise ``SqlQueryError`` if ``sql`` is not a single allowed SELECT over ``data``. Does not run it.

    ``data`` is one DataFrame (the table ``data``) or a name-to-frame mapping.
    """
    tables = _as_tables(data)
    connection = _connect(tables, memory_limit, threads)
    try:
        _validated_statement(connection, sql, frozenset(tables))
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
    """Run one read-only SELECT against ``data``: one DataFrame as the table ``data``, or a
    name-to-frame mapping registered under those names, so one query can join several tables.

    Returns at most ``max_rows`` rows; ``truncated`` tells whether there were more. The query is
    interrupted after ``timeout_seconds``. Raises ``SqlQueryError`` when the query is refused
    (``kind="rejected"``), fails in DuckDB (``"failed"``), runs out of time (``"timeout"``) or of
    memory (``"resources"``), and ``MissingOptionalDependencyError`` when duckdb is not installed.
    """
    check_limits(max_rows, timeout_seconds)
    duckdb = import_duckdb()
    started = perf_counter()
    tables = _as_tables(data)
    connection = _connect(tables, memory_limit, threads)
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
        timer.start()  # the limit covers checking the query as well as running it
        statement = _validated_statement(connection, sql, frozenset(tables))
        if timed_out.is_set():
            raise SqlQueryError(
                f"The query was stopped after the time limit of {timeout_seconds:g} seconds.", kind="timeout"
            )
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
