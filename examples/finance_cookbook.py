"""Finance cookbook: annual reports plus a prices table, one index.

Run from the repository root after ``pip install 'ragsearch[sql]'``:

    python examples/finance_cookbook.py
    python examples/finance_cookbook.py path/to/reports path/to/prices.csv
    python examples/finance_cookbook.py --keep ./finance-sample

With no arguments it generates synthetic data (three fictional companies,
annual-report style documents and a monthly prices table, all invented
for this example and safe to publish), then indexes the reports folder
and the prices table together with the multi-source form of ``setup()``::

    engine = setup([reports_folder, prices_csv],
                   llm_provider=None, embedding_provider=None)

The default run is offline and needs no API key: keyword search gives a
cited, extractive answer from the reports, and the ``query_table`` tool
aggregates the prices table with read-only SQL. To have an LLM write the
cited answer instead, configure an LLM provider in ``setup()`` (that is
the part that needs a provider key) and call ``engine.answer(question)``;
the retrieved sources are the same ones printed here. The walkthrough is
docs/cookbook-finance.md.

This example needs multi-source ``setup()`` (a folder and a table in one
list). On a build without it, the script says so plainly and exits with
status 2 after generating the synthetic data, rather than pretending the
combined index was built.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

from ragsearch import setup

# Fictional companies. Any resemblance to a real company, ticker or price
# is coincidental; the numbers below are invented for this example.
COMPANIES = [
    {
        "name": "Aurelia Solar",
        "ticker": "AURL",
        "sector": "solar panels and inverters",
        "revenue": "412 million",
        "growth": "18 percent",
        "highlight": (
            "Panel shipments rose as rooftop installers adopted the new "
            "high-efficiency module, and the inverter backlog doubled."
        ),
        "risk": (
            "The warranty provision increased after a batch of junction "
            "boxes failed early in hot climates. Management raised the "
            "solar warranty provision and extended the replacement "
            "programme for affected panels."
        ),
        "outlook": (
            "Aurelia expects module prices to stabilise and plans a second "
            "assembly line if installer demand holds."
        ),
        "base_close": 84.0,
        "drift": 1.6,
    },
    {
        "name": "Bracken Foods",
        "ticker": "BRKN",
        "sector": "packaged bakery goods",
        "revenue": "268 million",
        "growth": "4 percent",
        "highlight": (
            "Own-label bakery contracts grew, while the snack bar range "
            "won two regional supermarket listings."
        ),
        "risk": (
            "Grain and cocoa costs squeezed margins in the second half. "
            "Bracken hedged part of its wheat exposure and raised list "
            "prices on sliced bread."
        ),
        "outlook": (
            "Bracken expects flat volumes and a slow margin recovery as "
            "hedges roll off."
        ),
        "base_close": 37.5,
        "drift": -0.4,
    },
    {
        "name": "Cobalt Rail Systems",
        "ticker": "CBLT",
        "sector": "rail signalling equipment",
        "revenue": "529 million",
        "growth": "11 percent",
        "highlight": (
            "A multi-year signalling contract with a national operator "
            "lifted the order book, and maintenance revenue grew steadily."
        ),
        "risk": (
            "Component lead times lengthened, delaying two signalling "
            "installations. Cobalt dual-sourced its control boards to "
            "protect delivery dates."
        ),
        "outlook": (
            "Cobalt expects the signalling contract to support growth for "
            "three years, with hiring concentrated in field engineers."
        ),
        "base_close": 121.0,
        "drift": 2.3,
    },
]

MONTHS = [f"2025-{month:02d}-28" for month in range(1, 13)]
# A fixed wiggle so the prices look like prices, not a straight line.
# Deterministic on purpose: the cookbook numbers must not move between runs.
WIGGLE = [0.0, 1.2, -0.8, 2.0, 0.6, -1.4, 1.8, 0.4, -0.6, 2.4, 1.0, 0.2]

QUESTION = "Why did Aurelia Solar raise its warranty provision?"


class MultiSourceNotSupported(RuntimeError):
    """This build of ragsearch cannot index a folder and a table together."""


def report_text(company: dict) -> str:
    return (
        f"# {company['name']} annual report 2025\n\n"
        "Synthetic example data. This is a fictional company invented for "
        "the ragsearch finance cookbook; it is not investment advice.\n\n"
        f"## Business review\n\n{company['name']} ({company['ticker']}) makes "
        f"{company['sector']}. {company['highlight']}\n\n"
        f"## Financial review\n\nRevenue was {company['revenue']}, up "
        f"{company['growth']} on the prior year.\n\n"
        f"## Risks\n\n{company['risk']}\n\n"
        f"## Outlook\n\n{company['outlook']}\n"
    )


def price_rows() -> list[dict]:
    rows = []
    for company in COMPANIES:
        for index, month in enumerate(MONTHS):
            close = round(
                company["base_close"] + company["drift"] * index + WIGGLE[index], 2
            )
            rows.append({
                "ticker": company["ticker"],
                "company": company["name"],
                "date": month,
                "close": close,
                "volume": 100_000 + 7_500 * index + 1_000 * len(company["ticker"]),
            })
    return rows


def generate_synthetic_finance(root: Path) -> tuple[Path, Path]:
    """Write the reports folder and prices table under ``root``.

    Returns ``(reports_folder, prices_csv)``. Everything is generated
    from the constants above, so the data is identical on every run and
    safe to publish: no real company, filing or market data is used.
    """
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for company in COMPANIES:
        slug = company["name"].lower().replace(" ", "-")
        (reports / f"{slug}-2025.md").write_text(
            report_text(company), encoding="utf-8"
        )
    prices = root / "prices.csv"
    with prices.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["ticker", "company", "date", "close", "volume"]
        )
        writer.writeheader()
        writer.writerows(price_rows())
    return reports, prices


def build_engine(reports: Path, prices: Path):
    """One embedding-free engine over the reports folder and prices table."""
    try:
        return setup([reports, prices], llm_provider=None, embedding_provider=None)
    except ValueError as error:
        message = str(error)
        if "folder" in message or "list of paths" in message or "table" in message:
            raise MultiSourceNotSupported(
                "multi-source setup([folder, table]) is not supported by "
                f"this build of ragsearch yet: {message}"
            ) from error
        raise


def _result_line(result: dict) -> str:
    source = result.get("source") or result.get("fields", {}).get("ticker", "?")
    text = result.get("text") or json.dumps(result.get("fields", {}), default=str)
    return f"[{source}] " + " ".join(str(text).split())[:300]


def run(reports: Path, prices: Path) -> int:
    engine = build_engine(reports, prices)
    # include_sql adds query_table over the prices table; it needs the
    # sql extra: pip install 'ragsearch[sql]'.
    toolkit = engine.as_tools(include_sql=True, max_calls=8)
    print("Tools:", [spec.name for spec in toolkit.specs])
    print("describe_index:",
          json.dumps(toolkit.call("describe_index", {}), default=str)[:500])

    print(f"\nQuestion: {QUESTION}")
    found = toolkit.call(
        "search", {"query": "solar warranty provision", "top_k": 3}
    )
    if "error" in found or not found.get("results"):
        print("No keyword match:", json.dumps(found, default=str)[:500])
        return 1
    # An extractive, cited answer: quoted passages with their source.
    # With an LLM provider configured in setup() (needs a provider key),
    # engine.answer(QUESTION) writes this prose from the same sources.
    print("Cited answer (extractive, no LLM):")
    for result in found["results"]:
        print(" ", _result_line(result))

    print("\nAverage monthly close by ticker (query_table over prices):")
    aggregated = toolkit.call("query_table", {"sql": (
        "SELECT ticker, count(*) AS months, round(avg(close), 2) AS avg_close, "
        "min(close) AS low, max(close) AS high FROM data "
        "WHERE ticker IS NOT NULL GROUP BY ticker ORDER BY ticker"
    )})
    if "error" in aggregated:
        print(json.dumps(aggregated, indent=2, default=str))
        return 1
    print(" ", aggregated["columns"])
    for row in aggregated["rows"]:
        print(" ", row)

    print("\nUsage:", json.dumps(toolkit.usage, indent=2, default=str))
    return 0


def main(argv: list[str]) -> int:
    args = argv[1:]
    if "--keep" in args:
        index = args.index("--keep")
        if index + 1 >= len(args):
            print("Usage: python examples/finance_cookbook.py --keep DIR")
            return 2
        root = Path(args[index + 1])
        reports, prices = generate_synthetic_finance(root)
        print(f"Synthetic finance data written to {root} "
              f"({len(COMPANIES)} reports, {len(price_rows())} price rows).")
        return _run_or_explain(reports, prices)
    if len(args) >= 2:
        return _run_or_explain(Path(args[0]), Path(args[1]))
    with tempfile.TemporaryDirectory(prefix="ragsearch-finance-") as tmp:
        reports, prices = generate_synthetic_finance(Path(tmp))
        print(f"Generated synthetic data: {len(COMPANIES)} fictional annual "
              f"reports and {len(price_rows())} monthly price rows.")
        return _run_or_explain(reports, prices)


def _run_or_explain(reports: Path, prices: Path) -> int:
    try:
        return run(reports, prices)
    except MultiSourceNotSupported as error:
        print(f"\nCannot run the combined index yet: {error}")
        print("The synthetic data above is ready; re-run on a build with "
              "multi-source setup() to search reports and aggregate prices "
              "in one index.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
