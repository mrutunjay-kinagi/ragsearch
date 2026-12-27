# Finance Cookbook: Reports Plus Prices in One Index

A walkthrough over two kinds of finance data at once: a folder of
annual-report style documents and a prices table, indexed together so one
agent can quote the reports and aggregate the numbers. It shows which
questions search answers with citations, and which need SQL.

All data here is synthetic. The example generates three fictional
companies (Aurelia Solar, Bracken Foods and Cobalt Rail Systems), writes
an annual-report style document for each, and invents twelve monthly
price rows per company. No real filing, ticker or market data is used, so
the data is safe to publish, copy and modify. It is not investment
advice. The runnable script is
[`examples/finance_cookbook.py`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/examples/finance_cookbook.py);
this page explains what it does and how to point it at your own reports
and prices.

```bash
pip install 'ragsearch[sql]'
python examples/finance_cookbook.py
```

The default run is offline and needs no API key. The `sql` extra is for
the `query_table` aggregation in section 3. Add `--keep ./finance-sample`
to write the generated reports and `prices.csv` to a folder you can
inspect, or pass your own pair: `python examples/finance_cookbook.py
path/to/reports path/to/prices.csv`.

## 1. Generate the synthetic data

`generate_synthetic_finance(root)` in the example writes
`reports/<company>-2025.md` for each fictional company, with business
review, financial review, risks and outlook sections, and a `prices.csv`
with `ticker`, `company`, `date`, `close` and `volume` columns. The
prices are a fixed formula, not random, so the cookbook numbers are the
same on every run. Each report says it is synthetic example data about a
fictional company.

For your own data, the shape is the same: a folder of report documents
(PDF, DOCX, HTML, Markdown or text) and one prices table (CSV, JSON or
Parquet). Real filings are yours to supply; ragsearch ships none.

## 2. Index the folder and the table together

Multi-source `setup()` takes a list holding the reports folder and the
prices table, and builds one index over both:

```python
from ragsearch import setup

engine = setup(
    [reports_folder, prices_csv],
    llm_provider=None,        # no LLM: retrieval only, no key
    embedding_provider=None,  # keyword and grep only, no key, no download
)
toolkit = engine.as_tools(include_sql=True, max_calls=8)
```

`describe_index` then describes the combined index, and `search` and
`grep` cover report passages and price rows alike. Keyword search
matches whole words, so use words that appear in the reports. To search
by meaning instead, configure an embedding provider in `setup()`; that
is a provider choice, not a code change anywhere else.

## 3. Cited answers from the reports, aggregates from the table

A question about what a report says is a search question. The example
asks why Aurelia Solar raised its warranty provision:

```python
found = toolkit.call("search", {"query": "solar warranty provision", "top_k": 3})
for result in found["results"]:
    print(result.get("source"), result.get("text"))
```

Each result names its source file, so the printed passages are an
extractive, cited answer: every claim is a quote with the report it came
from. If you configure an LLM provider in `setup()` instead of
`llm_provider=None`, `engine.answer("Why did Aurelia Solar raise its
warranty provision?")` writes that prose for you from the same cited
sources. That LLM step is the only part of this cookbook that needs a
provider key.

A question that calculates over prices is not a search question.
`query_table` runs one read-only SQL `SELECT` over the table (always
named `data`), so averages and ranges are exact:

```python
aggregated = toolkit.call("query_table", {"sql": (
    "SELECT ticker, count(*) AS months, round(avg(close), 2) AS avg_close, "
    "min(close) AS low, max(close) AS high FROM data "
    "WHERE ticker IS NOT NULL GROUP BY ticker ORDER BY ticker"
)})
print(aggregated["columns"], aggregated["rows"])
```

The `WHERE ticker IS NOT NULL` keeps the query about price rows in the
combined index. The SQL tool is read-only and sandboxed; see
[Using ragsearch as an agent tool](./agent-tools.md) for what a query
can and cannot do, and the budgets that cap every tool call.

## 4. Limits worth knowing

- Keyword search cannot find a passage whose wording differs from the
  query. Add an embedding provider for search by meaning, or use `grep`
  for an exact phrase, figure or identifier.
- Search returns passages and rows, not calculations. Counts, averages
  and comparisons belong in `query_table`; a search result that looks
  like an answer to "what was the average close" is a coincidence, not a
  computation.
- The synthetic reports are short and clean. Real annual reports are
  long, scanned and full of tables, so check `describe_index` and the
  ingestion diagnostics after indexing, and evaluate retrieval on your
  own questions before trusting it (see
  [Evaluating an agent](./agent-evaluation.md)).
- Nothing here is financial advice, and the fictional companies must not
  be read as commentary on any real company.

## Where this came from

This cookbook is the conversion of issue #9, which asked for a finance
example over annual reports and price data. The original form needed
real filings and market data that cannot be redistributed with the
repository, and a folder-plus-table index that ragsearch did not have.
Synthetic data plus multi-source `setup()` removes both blockers while
keeping the shape of the task: cited answers from reports, exact
aggregates from prices, one index for an agent to call.
