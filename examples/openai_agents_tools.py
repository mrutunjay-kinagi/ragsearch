"""ragsearch tools in the OpenAI Agents SDK, offline first, live opt-in.

Run from the repository root after ``pip install ragsearch``:

    python examples/openai_agents_tools.py
    python examples/openai_agents_tools.py path/to/your.csv

That default run needs no API key and no Agents SDK install. It builds an
embedding-free engine (keyword and grep only), shows the OpenAI tool
definitions from ``toolkit.openai_tools()``, wraps them as Agents SDK
``FunctionTool`` objects when ``openai-agents`` is installed, and invokes
the ``search`` tool once. When the SDK is not installed it dispatches a
scripted tool call through ``toolkit.openai_tool_messages`` instead, so
the message shape an agent loop would send back is still visible.
Install the SDK with::

    pip install openai-agents

The live agent at the bottom is the only part that needs a provider key.
It is never run by default; see ``run_live_agent`` and the ``--live``
flag. ragsearch itself adds no Agents SDK dependency: the wrapper below
is about fifteen lines over ``toolkit.specs`` and ``toolkit.call_json``.
"""

from __future__ import annotations

import asyncio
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


def make_agents_tools(toolkit, function_tool=None):
    """Wrap every ragsearch tool as an Agents SDK ``FunctionTool``.

    Each spec's JSON Schema becomes ``params_json_schema`` unchanged, and
    ``on_invoke_tool`` routes the model's JSON argument string to
    ``toolkit.call_json``, which keeps the budgets, usage tracking and
    structured errors of ``engine.as_tools()``. ``strict_json_schema`` is
    off because ragsearch schemas have optional arguments (``top_k``,
    ``mode`` and friends); strict mode would require every property to be
    required. ``function_tool`` is injectable so tests can pass a fake
    instead of installing the SDK.
    """
    if function_tool is None:
        from agents import FunctionTool as function_tool

    tools = []
    for spec in toolkit.specs:
        async def on_invoke_tool(_context, args_json, _name=spec.name):
            return toolkit.call_json(_name, args_json or "{}")

        tools.append(
            function_tool(
                name=spec.name,
                description=spec.description,
                params_json_schema=copy.deepcopy(spec.input_schema),
                on_invoke_tool=on_invoke_tool,
                strict_json_schema=False,
            )
        )
    return tools


def run_live_agent(tools, question: str) -> str:
    """Run the tools in a real Agents SDK agent. NEEDS A PROVIDER KEY.

    This is the only function here that leaves your machine. It needs
    ``pip install openai-agents`` and ``OPENAI_API_KEY`` in the
    environment. Nothing else in this file needs a key.
    """
    from agents import Agent, Runner

    agent = Agent(
        name="ragsearch assistant",
        instructions=(
            "Answer only from the ragsearch tools. Search before answering, "
            "and cite the record ids you used."
        ),
        tools=tools,
    )
    return Runner.run_sync(agent, question).final_output


def run(csv_path: Path, live: bool = False) -> int:
    engine = setup(csv_path, llm_provider=None, embedding_provider=None)
    toolkit = engine.as_tools(max_calls=8)

    definitions = toolkit.openai_tools()
    print("OpenAI tool definitions:",
          [tool["function"]["name"] for tool in definitions])
    print("search parameters:",
          json.dumps(definitions[0]["function"]["parameters"])[:300], "...")

    try:
        tools = make_agents_tools(toolkit)
    except ImportError:
        tools = None
        print("\nopenai-agents is not installed, so no FunctionTool objects "
              "were built. Install it with: pip install openai-agents")
        print("Dispatching a scripted tool call through the toolkit instead:")
        messages = toolkit.openai_tool_messages([{
            "id": "call_offline_example",
            "function": {
                "name": "search",
                "arguments": json.dumps({"query": "burst pipe kitchen", "top_k": 2}),
            },
        }])
        print(json.dumps(messages, indent=2, default=str)[:900])
    else:
        print("Agents SDK tools:", [tool.name for tool in tools])
        search_tool = next(tool for tool in tools if tool.name == "search")
        print("\nInvoking the Agents SDK search tool offline (no model, no key):")
        result_json = asyncio.run(
            search_tool.on_invoke_tool(
                None, json.dumps({"query": "burst pipe kitchen", "top_k": 2})
            )
        )
        print(json.dumps(json.loads(result_json), indent=2)[:900])

    print("\nUsage:", json.dumps(toolkit.usage, indent=2, default=str))

    if live:
        if tools is None:
            print("\n--live needs the SDK: pip install openai-agents")
            return 2
        if not os.environ.get("OPENAI_API_KEY"):
            print("\n--live needs a provider key: set OPENAI_API_KEY.")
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
