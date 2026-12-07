# ADR-0009: Structured-data aggregation via read-only SQL

- Status: accepted (2026-09-30). Implemented for the agent toolkit as the opt-in `query_table` tool (2026-12-07, #148), with the changes listed under "Implementation for the agent toolkit" below. The `aggregate` strategy inside `answer()`, where ragsearch's own LLM writes the SQL, is not implemented.
- Date: 2026-09-24
- Related issues: #81, #148

## Context

Classic top-k retrieval cannot answer aggregate questions over structured data
("average claim amount by region", "how many claims were denied in 2024").
The roadmap adds an `aggregate` query strategy that turns a question into a
query over the user's tabular data.

The query text comes from model output. Model output is untrusted: it can be
wrong, and it can be steered by prompt injection hidden in the documents or the
question. The obvious shortcut, asking the model for pandas/Python code and
running it, gives that untrusted output arbitrary code execution in the user's
process (file system, network, credentials in the environment).

## Decision

Aggregation runs only as **read-only SQL in an embedded DuckDB engine**.
ragsearch never executes model-generated Python, pandas expressions, or shell
commands.

Guardrails, all enforced in library code rather than in the prompt:

1. **Trusted load, untrusted query.** Ingestion (trusted code, no model input)
   loads CSV/Parquet/JSON (and Excel via pandas, see Consequences) into a
   DuckDB database file in the index directory, then closes its read-write
   connection. Generated SQL runs on a separate connection opened with
   `read_only=True`; DuckDB refuses to open the same file read-only while a
   read-write connection to it is still open in the same process.
2. **No external access.** The query connection applies its settings in this
   order: disable extension auto-install/auto-load, set
   `enable_external_access = false`, set `memory_limit` and `threads`
   (guardrail 5), and last set `lock_configuration = true` so the query cannot
   change any of them.
   This blocks `read_csv('/etc/...')`, `COPY ... TO`, `ATTACH`, and HTTP/S3 reads.
3. **Single SELECT only.** Parse with `connection.extract_statements(sql)`;
   reject anything that is not exactly one statement of type `SELECT`
   (rejects `SET`, `ATTACH`, `COPY`, `INSTALL`, `LOAD`, `CALL`, DML/DDL).
   DuckDB reports `PRAGMA` as `SELECT`, so after stripping SQL comments also
   reject a leading `PRAGMA` keyword. `DESCRIBE`, `SHOW`, `SUMMARIZE` and
   `FROM x` also report as `SELECT` and are allowed on purpose (read-only
   schema inspection). This check is defence in depth; guardrails 1–2 are the
   primary controls.
4. **Bounded results.** Apply the limit with the relation API,
   `connection.sql(query).limit(n)` (default 1,000 rows), and report when the
   limit was hit. Unlike wrapping the text as `SELECT * FROM (<query>) LIMIT n`,
   this tolerates a trailing `;` or `-- comment` in model output.
5. **Bounded cost.** Per-query timeout via `connection.interrupt()` from a timer
   (default 10 s), plus `memory_limit` and `threads` settings on the query
   connection.
6. **Transparent answers.** Every aggregate answer returns the executed SQL,
   the result rows (or a preview), and whether limits were hit, so users can
   verify it. Errors are returned to the planner, which may retry a bounded
   number of times with the error message.

DuckDB becomes an optional dependency (e.g. `ragsearch[structured]`); without
it the `aggregate` strategy is unavailable and the planner does not route to it.

## Alternatives considered

- **Model-generated pandas/Python in a sandbox.** Sandboxing Python in-process
  is not reliable; a subprocess/container sandbox adds heavy platform-specific
  setup and still exposes more surface than SQL. Rejected.
- **SQLite.** It can be locked down (`mode=ro`, `set_authorizer`, attach
  limits, extensions off by default), but it has no native Parquet reading
  and weaker analytical SQL. Rejected on capability, not safety.
- **A fixed set of aggregation functions chosen by the model (tool calls).**
  Safest, but too narrow for group-bys, filters, and joins across sheets.
  May still be used later for a "safe mode".

## Consequences

Positive:

- Aggregation cannot run arbitrary code, touch the file system, or reach the network.
- Answers are auditable: the SQL and rows are shown.
- DuckDB reads CSV, Parquet, and JSON natively and handles analytical queries at scale.

Trade-offs:

- Adds an optional native dependency.
- Excel is not built into the DuckDB Python wheel (the `excel` extension is
  downloaded on first use), which conflicts with guardrail 2. Load Excel
  through pandas at ingestion, as `setup()` does today.
- Text-to-SQL quality depends on schema profiling and a data dictionary
  (roadmap Part 5); those are follow-up work.
- Read-only SQL can still return sensitive columns. Document-level permission
  filters must also apply to structured tables (tracked separately).

## Verification

Before `aggregate` ships, tests must show that each of these is rejected or
contained: multiple statements, non-SELECT statements (`COPY`, `ATTACH`,
`INSTALL`, `SET`, `PRAGMA`), file-reading table functions (`read_csv`,
`read_text`), re-enabling configuration, runaway queries (timeout), and
oversized results (row limit).

Prototype check (DuckDB 1.4.5, guardrails 1, 2, 4, 5 applied): an aggregate
`SELECT` succeeded; `read_csv`, `read_text`, `COPY ... TO`, `ATTACH`,
`INSERT`, `INSTALL`, and `SET enable_external_access=true` were all refused;
`interrupt()` stopped a long query at the timeout; `.limit(n)` capped
results, including for queries ending in `;` or a `--` comment. `extract_statements` classified `PRAGMA version` as `SELECT`, hence
the extra keyword check in guardrail 3.

## Implementation for the agent toolkit (2026-12-07, #148)

`ragsearch.sql.run_readonly_query()` implements the guardrails, and the toolkit's opt-in
`query_table` tool (`as_tools(include_sql=True)`, `ragsearch-mcp --sql`) calls it. Here the SQL is
written by the calling agent, not by ragsearch's LLM. The extra is named `sql`
(`pip install 'ragsearch[sql]'`), not `structured`, and locks DuckDB 1.5.6 (`>=1.4.0,<2.0`).

The decision stands. These details changed while implementing it, each after checking what
DuckDB 1.5.6 does:

1. **Guardrail 1: an in-memory database per query, not a database file.** The engine already
   holds the table as a DataFrame (`engine.data`). Each query gets a new in-memory DuckDB database
   with that DataFrame registered as a scan under the table name `data`, and the database is
   discarded afterwards. This avoids a second copy of the data on disk that could go stale, and
   nothing a query does can outlast it. An in-memory database cannot be opened `read_only`, so the
   read-only property comes from three things instead: a registered DataFrame is a scan that
   DuckDB cannot write to (`INSERT`, `UPDATE` and `DELETE` on it fail), the statement checks
   below, and the database being thrown away. Opening one costs about 10 ms for a million rows.
2. **Guardrail 2: more is switched off.** Besides `enable_external_access = false`:
   `disabled_filesystems = 'LocalFileSystem'`; `temp_directory = ''` and
   `max_temp_directory_size = '0KB'`, because an in-memory database otherwise spills large sorts
   to `./.tmp` in the working directory (a single `ORDER BY` wrote 2.9 GiB there before DuckDB
   stopped it); and community and unsigned extensions off. `temp_directory` must be set before
   external access is disabled, since it cannot be changed afterwards. The two are therefore
   applied as `SET` statements in a fixed order after connecting, not together in the connect
   configuration: DuckDB applies connect-time settings in an order that differs between platforms,
   and given together they worked on macOS and failed on Linux (found by the first CI run).
   `lock_configuration = true` is still applied last. Disabling external access also turns off
   DuckDB's lookup of Python variables as tables, so a query cannot read other DataFrames of the
   calling program.
3. **Guardrail 3: an allowlist on the syntax tree, in addition to the statement type.** One
   statement of type `SELECT` is not enough, because these are `SELECT` statements too:
   `SELECT * FROM enable_logging(storage='stdout')` (after which DuckDB logs later queries of that
   database to the process's stdout, the stream an MCP server speaks its protocol on), `SELECT * FROM duckdb_settings()` (which shows the user's
   home directory in `secret_directory` and the working directory in `allowed_paths`), and
   `SELECT * FROM duckdb_logs`. So the query is also serialized with `json_serialize_sql()` and
   its tree is walked: the only table is `data` (unqualified) or one of the query's own CTEs, a CTE
   may not take the name of an existing system view, table functions are limited to `range`,
   `generate_series`, `unnest`, `json_each` and `json_tree`, and the scalar functions `getenv`,
   `current_setting`, `write_log` and `sleep_ms` are refused. The first keyword must be `SELECT`,
   `WITH`, `FROM`, `VALUES`, `DESCRIBE` or `SUMMARIZE`, which replaces the `PRAGMA` denylist.
   `SHOW` is refused; `DESCRIBE data` and `SUMMARIZE data` stay allowed. Two consequences:
   `PIVOT ... ON` without an `IN (...)` list is refused, because DuckDB runs it as two statements,
   and parsing itself happens on the locked-down connection, because DuckDB's parser opens files
   for `IMPORT DATABASE`.
4. **Guardrail 4: `fetchmany(max_rows + 1)` instead of `.limit(n)`.** DuckDB streams results, so
   fetching one row more than the limit does not compute the rest, and it tells exactly whether
   rows were left out. The validated statement object from `extract_statements()` is what is
   executed, so the text that was checked and the statement that runs cannot differ.
5. **Guardrail 5** is as planned: `connection.interrupt()` from a timer (10 s), `memory_limit`
   (1 GB) and `threads` (2).
6. **Guardrail 6:** the tool returns the rows, how many were returned and produced, and whether the
   result was cut. The SQL is in the toolkit's `call_log`. Errors go back to the agent as
   `invalid_arguments` with DuckDB's message.

What is not covered:

- The tool can read every row and column of the table. There are no column or row permissions.
- A query can use two threads of CPU until the timeout.
- The timeout is not a hard bound. `connection.interrupt()` takes effect only while a query executes: not while DuckDB parses or plans it, and not inside one scalar function call. Review found queries of a few hundred characters that ran for minutes that way (30 nested scalar subqueries, whose planning time doubles per level; `levenshtein` over two long `repeat` strings; thousands of nested comments). So the query text is limited to 10,000 characters, expression subqueries and lambdas to 8 levels, the syntax tree to 400 levels, and `repeat`, `rpad`, `lpad` and the edit-distance functions are refused. These make a long stall unlikely, not impossible; a hard bound needs a process that can be killed, which is left to the caller.
- Keeping DuckDB's logging and profiling off stdout relies on the statement and syntax-tree checks, not on the sandbox: on a raw connection `PRAGMA enable_profiling` is not stopped by the locked configuration.
- The scalar-function denylist names the four functions found to matter; it is not a proof that
  no other scalar function has an effect. File and network access do not depend on it.
- The sandbox is DuckDB's. `libs/tests/test_sql.py` runs every attack below against the installed
  DuckDB, with the statement checks and again with them bypassed, and CI runs it in the
  `tests-sql` job. Re-run it before raising the supported DuckDB range.

Verified by tests on DuckDB 1.5.6 (and on 1.4.0, where `sleep_ms` does not exist): multiple
statements; statements hidden after comments; DDL, DML, `COPY`, `ATTACH`, `INSTALL`, `LOAD`,
`PRAGMA`, `SET`, `RESET`, `EXPORT`, `IMPORT`, `CALL`, `EXPLAIN`; `read_csv`, `read_parquet`,
`read_text`, `read_json`, `read_blob`, `glob`, file names and URLs as tables; system tables and
settings; logging and profiling functions. With the statement checks bypassed: file reads, network
reads, `COPY`/`EXPORT`/`ATTACH`/log files (no file is created), extension install and load,
re-enabling configuration, writes to the DataFrame, Python variables as tables, spilling to disk,
runaway queries (timeout), memory exhaustion, and oversized results (row limit).
