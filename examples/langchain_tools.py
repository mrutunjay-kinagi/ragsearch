"""ragsearch tools as LangChain tools, offline first, live agent opt-in.

Run from the repository root after ``pip install ragsearch``:

    python examples/langchain_tools.py
    python examples/langchain_tools.py path/to/your.csv

That default run needs no API key and no LangChain install. It builds an
embedding-free engine (keyword and grep only), wraps
``engine.as_tools()`` as LangChain ``StructuredTool`` objects when
``langchain-core`` is installed, and calls the ``search`` tool once. When
LangChain is not installed it prints the tool definitions it would wrap
and dispatches the same call through the toolkit directly, so the result
shape is still visible. Install the framework with::

    pip install langchain-core

The live agent at the bottom is the only part that needs a provider key.
It is never run by default; see ``run_live_agent`` and the ``--live``
flag. ragsearch itself adds no LangChain dependency: the wrapper below is
about fifteen lines over ``toolkit.specs`` and ``toolkit.call``.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

from ragsearch import setup

SAMPLE_CSV = (
    "claim_id,policy_type,status,description\n"
    'CLM-1001,auto,approved,"Rear-end collision; bumper and trunk damage."\n'
    'CLM-1002,home,under review,"Burst pipe flooded the kitchen ceiling."\n'
    'CLM-1003,auto,denied,"Windshield cracked by road debris; no glass coverage."\n'
    'CLM-1004,home,approved,"Storm tore tiles from the roof; rain entered the attic."\n'
)

QUESTION = "What happened in the burst pipe claim, and what is its status?"


def make_langchain_tools(toolkit, structured_tool=None):
    """Wrap every ragsearch tool as a LangChain ``StructuredTool``.

    ``toolkit.specs`` already carries each tool's name, description and
    JSON Schema, so the wrapper passes the schema through unchanged as
    ``args_schema`` and routes the call to ``toolkit.call``, which keeps
    the budgets, usage tracking and structured errors of
    ``engine.as_tools()``. ``structured_tool`` is injectable so tests can
    pass a fake instead of installing LangChain.
    """
    if structured_tool is None:
        from langchain_core.tools import StructuredTool as structured_tool

    tools = []
    for spec in toolkit.specs:
        def run(_name=spec.name, **arguments):
            return toolkit.call(_name, arguments)

        tools.append(
            structured_tool.from_function(
                func=run,
                name=spec.name,
                description=spec.description,
                args_schema=copy.deepcopy(spec.input_schema),
            )
        )
    return tools


def run_live_agent(tools, question: str) -> str:
    """Run the tools in a real LangChain agent. NEEDS A PROVIDER KEY.

    This is the only function here that leaves your machine. It needs
    ``pip install langchain langchain-openai`` and ``OPENAI_API_KEY`` in
    the environment (or point ``LANGCHAIN_MODEL`` at another provider you
    have installed and keyed, in LangChain's ``provider:model`` form).
    Nothing else in this file needs a key.
    """
    from langchain.agents import create_agent

    model = os.environ.get("LANGCHAIN_MODEL", "openai:gpt-4o-mini")
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "Answer only from the ragsearch tools. Search before answering, "
            "and cite the record ids you used."
        ),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


def run(csv_path: Path, live: bool = False) -> int:
    engine = setup(csv_path, llm_provider=None, embedding_provider=None)
    toolkit = engine.as_tools(max_calls=8)

    print("ragsearch tools:", [spec.name for spec in toolkit.specs])
    print("search schema:", json.dumps(toolkit.specs[0].input_schema)[:300], "...")

    try:
        tools = make_langchain_tools(toolkit)
    except ImportError:
        tools = None
        print("\nlangchain-core is not installed, so no StructuredTool objects "
              "were built. Install it with: pip install langchain-core")
        print("Dispatching the same search through the toolkit instead:")
        result = toolkit.call("search", {"query": "burst pipe kitchen", "top_k": 2})
    else:
        print("LangChain tools:", [tool.name for tool in tools])
        search_tool = next(tool for tool in tools if tool.name == "search")
        print("\nCalling the LangChain search tool offline (no model, no key):")
        result = search_tool.invoke({"query": "burst pipe kitchen", "top_k": 2})

    print(json.dumps(result, indent=2, default=str)[:900])
    print("\nUsage:", json.dumps(toolkit.usage, indent=2, default=str))

    if live:
        if tools is None:
            print("\n--live needs LangChain: pip install langchain langchain-openai")
            return 2
        if not os.environ.get("OPENAI_API_KEY") and "LANGCHAIN_MODEL" not in os.environ:
            print("\n--live needs a provider key: set OPENAI_API_KEY "
                  "(or LANGCHAIN_MODEL plus that provider's key).")
            return 2
        print(f"\nLive agent question: {QUESTION}")
        print(run_live_agent(tools, QUESTION))
    else:
        print("\nOffline run complete. For a live agent (needs a provider "
              "key), re-run with --live; see run_live_agent in this file.")
    return 0


def main(argv: list[str]) -> int:
    live = "--live" in argv[1:]
    args = [arg for arg in argv[1:] if arg != "--live"]
    if args:
        return run(Path(args[0]), live=live)
    with tempfile.TemporaryDirectory(prefix="ragsearch-example-") as tmp:
        csv_path = Path(tmp) / "claims.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        return run(csv_path, live=live)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
