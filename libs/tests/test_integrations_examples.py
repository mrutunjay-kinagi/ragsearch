"""Offline checks for the framework examples and the finance cookbook.

LangChain and the OpenAI Agents SDK are not ragsearch dependencies and are
not installed in CI, so the example helpers are tested with fakes that
record exactly what the real ``StructuredTool.from_function`` and
``FunctionTool`` would receive: name, description and the JSON Schema
from ``toolkit.specs``, plus a callable that routes back into
``toolkit.call``. The schemas themselves are validated as JSON Schema
objects either way.

The finance cookbook data generation is tested directly. Its end-to-end
run needs multi-source ``setup([folder, table])``; until that lands in
the same tree, the end-to-end test skips with that reason instead of
faking a combined index.
"""

import asyncio
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from ragsearch import setup

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"

SAMPLE_CSV = (
    "claim_id,status,description\n"
    'CLM-1002,under review,"Burst pipe flooded the kitchen ceiling."\n'
    'CLM-1003,denied,"Windshield cracked by road debris."\n'
)


def load_example(name):
    spec = importlib.util.spec_from_file_location(name[:-3], EXAMPLES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def toolkit(tmp_path):
    csv_path = tmp_path / "claims.csv"
    csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
    engine = setup(csv_path, llm_provider=None, embedding_provider=None)
    return engine.as_tools(max_calls=8)


def assert_valid_tool_schema(schema):
    assert schema["type"] == "object"
    assert isinstance(schema["properties"], dict)
    assert schema["additionalProperties"] is False
    assert set(schema.get("required", [])) <= set(schema["properties"])
    json.dumps(schema)  # must stay plain JSON for either framework


class FakeStructuredTool:
    """Records what LangChain's StructuredTool.from_function receives."""

    def __init__(self, func, name, description, args_schema):
        self.func = func
        self.name = name
        self.description = description
        self.args_schema = args_schema

    @classmethod
    def from_function(cls, func, name, description, args_schema):
        return cls(func, name, description, args_schema)

    def invoke(self, arguments):
        return self.func(**arguments)


class FakeFunctionTool:
    """Records what the Agents SDK FunctionTool constructor receives."""

    def __init__(self, name, description, params_json_schema,
                 on_invoke_tool, strict_json_schema):
        self.name = name
        self.description = description
        self.params_json_schema = params_json_schema
        self.on_invoke_tool = on_invoke_tool
        self.strict_json_schema = strict_json_schema


def test_langchain_wrapper_passes_specs_through(toolkit):
    module = load_example("langchain_tools.py")
    tools = module.make_langchain_tools(toolkit, structured_tool=FakeStructuredTool)

    assert [tool.name for tool in tools] == [spec.name for spec in toolkit.specs]
    for tool, spec in zip(tools, toolkit.specs):
        assert tool.description == spec.description
        assert tool.args_schema == spec.input_schema
        assert_valid_tool_schema(tool.args_schema)

    search = next(tool for tool in tools if tool.name == "search")
    result = search.invoke({"query": "burst pipe kitchen", "top_k": 1})
    assert result["results"][0]["fields"]["claim_id"] == "CLM-1002"
    # The wrapper routes through toolkit.call, so budgets and usage apply.
    assert toolkit.usage["calls"] == 1


def test_agents_wrapper_passes_specs_through(toolkit):
    module = load_example("openai_agents_tools.py")
    tools = module.make_agents_tools(toolkit, function_tool=FakeFunctionTool)

    assert [tool.name for tool in tools] == [spec.name for spec in toolkit.specs]
    # The schemas the SDK would send are the openai_tools() parameters.
    definitions = toolkit.openai_tools()
    for tool, spec, definition in zip(tools, toolkit.specs, definitions):
        assert tool.description == spec.description
        assert tool.params_json_schema == spec.input_schema
        assert tool.params_json_schema == definition["function"]["parameters"]
        assert_valid_tool_schema(tool.params_json_schema)
        # Optional arguments mean strict mode must stay off.
        assert tool.strict_json_schema is False

    search = next(tool for tool in tools if tool.name == "search")
    result_json = asyncio.run(
        search.on_invoke_tool(None, json.dumps({"query": "burst pipe", "top_k": 1}))
    )
    result = json.loads(result_json)
    assert result["results"][0]["fields"]["claim_id"] == "CLM-1002"
    assert toolkit.usage["calls"] == 1


def test_finance_synthetic_data_is_deterministic_and_labelled(tmp_path):
    module = load_example("finance_cookbook.py")
    reports, prices = module.generate_synthetic_finance(tmp_path / "one")
    reports2, prices2 = module.generate_synthetic_finance(tmp_path / "two")

    report_files = sorted(p.name for p in reports.glob("*.md"))
    assert report_files == [
        "aurelia-solar-2025.md",
        "bracken-foods-2025.md",
        "cobalt-rail-systems-2025.md",
    ]
    for name in report_files:
        text = (reports / name).read_text(encoding="utf-8")
        assert "Synthetic example data" in text
        assert "fictional company" in text
        assert text == (reports2 / name).read_text(encoding="utf-8")

    rows = list(csv.DictReader(prices.open(encoding="utf-8")))
    assert len(rows) == 36
    assert {row["ticker"] for row in rows} == {"AURL", "BRKN", "CBLT"}
    assert all(float(row["close"]) > 0 for row in rows)
    assert prices.read_text(encoding="utf-8") == prices2.read_text(encoding="utf-8")
    # The search question must be answerable from the generated reports.
    aurelia = (reports / "aurelia-solar-2025.md").read_text(encoding="utf-8")
    assert "solar warranty provision" in aurelia.lower()


def test_finance_cookbook_end_to_end(tmp_path):
    pytest.importorskip("duckdb", reason="query_table needs ragsearch[sql]")
    module = load_example("finance_cookbook.py")
    reports, prices = module.generate_synthetic_finance(tmp_path)
    try:
        engine = module.build_engine(reports, prices)
    except module.MultiSourceNotSupported as error:
        pytest.skip(
            "multi-source setup([folder, table]) not in this build yet; "
            f"enable this test when it lands ({error})"
        )

    toolkit = engine.as_tools(include_sql=True, max_calls=8)
    assert "query_table" in [spec.name for spec in toolkit.specs]

    found = toolkit.call("search", {"query": "solar warranty provision", "top_k": 3})
    assert found["results"], found
    top_text = json.dumps(found["results"][0], default=str).lower()
    assert "warranty" in top_text

    aggregated = toolkit.call("query_table", {"sql": (
        "SELECT ticker, count(*) AS months, round(avg(close), 2) AS avg_close "
        "FROM data WHERE ticker IS NOT NULL GROUP BY ticker ORDER BY ticker"
    )})
    assert "error" not in aggregated, aggregated
    assert [row[0] for row in aggregated["rows"]] == ["AURL", "BRKN", "CBLT"]
    assert all(row[1] == 12 and row[2] > 0 for row in aggregated["rows"])
