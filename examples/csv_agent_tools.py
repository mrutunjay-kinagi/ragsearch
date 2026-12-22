"""Agent tools over a CSV, driven by a scripted fake model. No API key.

Run from the repository root after ``pip install ragsearch``:

    python examples/csv_agent_tools.py
    python examples/csv_agent_tools.py path/to/your.csv

``engine.as_tools()`` gives an agent four tools (search, get_record,
describe_index, grep) as Anthropic and OpenAI tool definitions, plus a
dispatcher, ``toolkit.call(name, arguments)``. A real agent loop sends
the definitions to a model API and dispatches the tool calls it returns.
Here a tiny scripted model plays that role offline, so you can see the
exact shapes with no key and no network. Swap the script for a real
model loop as shown in docs/agent-tools.md; nothing else changes.

The engine is embedding-free (keyword and grep only), so the search tool
defaults to keyword mode. With an embedding provider configured it
defaults to hybrid (meaning plus exact words) instead.
"""

from __future__ import annotations

import json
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


class ScriptedModel:
    """A fake model: it replays fixed tool calls, then answers.

    Each step is either a (tool name, arguments) pair or a final answer
    string. A real model chooses these from the tool definitions and the
    results so far; the dispatcher and result shapes are identical.
    """

    def __init__(self, steps):
        self._steps = list(steps)

    def next_step(self, tool_results):
        if not self._steps:
            return "Done."
        step = self._steps.pop(0)
        if callable(step):
            return step(tool_results)
        return step


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        return run(Path(argv[1]))
    with tempfile.TemporaryDirectory(prefix="ragsearch-example-") as tmp:
        csv_path = Path(tmp) / "claims.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        return run(csv_path)


def run(csv_path: Path) -> int:
    engine = setup(csv_path, llm_provider=None, embedding_provider=None)
    # Budgets an agent cannot blow: at most 8 calls in this session.
    toolkit = engine.as_tools(max_calls=8)

    print("Anthropic tools:", [tool["name"] for tool in toolkit.anthropic_tools()])
    print("OpenAI tools:   ",
          [tool["function"]["name"] for tool in toolkit.openai_tools()])

    question = "What happened in the burst pipe claim, and what is its status?"
    print(f"\nQuestion: {question}")

    model = ScriptedModel([
        ("describe_index", {}),
        ("search", {"query": "burst pipe kitchen", "top_k": 2}),
        # Read the best hit in full, the way a model would after searching.
        lambda results: (
            "get_record",
            {"record_id": results[-1]["results"][0]["record_id"]},
        ),
        ("grep", {"pattern": "CLM-1003"}),
        "CLM-1002 (home) is under review: a burst pipe flooded the kitchen "
        "ceiling. Separately, grep found CLM-1003, the denied windshield claim.",
    ])

    tool_results = []
    while True:
        step = model.next_step(tool_results)
        if isinstance(step, str):
            print(f"\nFinal answer: {step}")
            break
        name, arguments = step
        result = toolkit.call(name, arguments)
        tool_results.append(result)
        print(f"\n-> {name}({json.dumps(arguments)})")
        print(json.dumps(result, indent=2)[:900])

    print("\nUsage:", json.dumps(toolkit.usage, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
