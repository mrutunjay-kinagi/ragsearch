"""
Offline checks for docs/agent-tools.md (#139).

Every python block of the guide is run exactly as written, in order. The ``anthropic`` and
``openai`` packages are replaced by scripted stand-ins that ask for one search and then answer, so
the documented tool loops are exercised in CI without keys or network access.
"""

import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDE = REPO_ROOT / "docs" / "agent-tools.md"
SAMPLE_CSV = REPO_ROOT / "samples" / "quickstart" / "insurance_claims.csv"
KEYWORDS = ["windshield", "glass", "denied", "water", "pipe"]

_PYTHON_BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)


def _blocks():
    return _PYTHON_BLOCK.findall(GUIDE.read_text(encoding="utf-8"))


def _block_containing(marker):
    matches = [block for block in _blocks() if marker in block]
    assert len(matches) == 1, f"expected one python block containing {marker!r}"
    return matches[0]


@pytest.fixture
def namespace(tmp_path):
    engine = RagSearchEngine(
        data=pd.read_csv(SAMPLE_CSV),
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=CannedLLMClient(),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name=SAMPLE_CSV.name,
    )
    return {"__name__": "__main__", "rag_engine": engine}


def _run(block, namespace):
    exec(compile(block, str(GUIDE), "exec"), namespace)


def test_guide_has_the_expected_examples():
    assert len(_blocks()) == 6


def test_grep_example_runs_as_written_without_an_embedding_request(namespace, capsys):
    def refuse(texts):
        raise AssertionError("grep must not call the embedding provider")

    namespace["rag_engine"].embedding_model.embed = refuse

    _run(_block_containing('toolkit.call("grep", {"pattern": "clm-1003"})'), namespace)

    output = capsys.readouterr().out
    assert "2 claim_id CLM-1003" in output
    assert "\n1 1\n" in output
    assert "['CLM-1001', 'CLM-1002']" in output


def test_toolkit_example_runs_as_written(namespace, capsys):
    _run(_block_containing('toolkit.call("get_record", {"record_id": 99})'), namespace)

    output = capsys.readouterr().out
    assert "['search', 'get_record', 'describe_index', 'grep']" in output
    assert "CLM-1002" in output
    assert "'type': 'not_found'" in output


def test_anthropic_loop_runs_as_written_against_a_scripted_model(namespace, capsys, monkeypatch):
    requests = []

    def create(**kwargs):
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if len(requests) == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(type="text", text="I will search."),
                    SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"query": "denied claims"}),
                ],
            )
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="CLM-1003 was denied: no glass coverage.")],
        )

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda: SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "anthropic", fake)

    _run(_block_containing("import anthropic"), namespace)

    assert capsys.readouterr().out.strip() == "CLM-1003 was denied: no glass coverage."
    assert len(requests) == 2
    assert [tool["name"] for tool in requests[0]["tools"]] == ["search", "get_record", "describe_index", "grep"]
    assert [message["role"] for message in requests[1]["messages"]] == ["user", "assistant", "user"]
    (tool_result,) = requests[1]["messages"][2]["content"]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert tool_result["is_error"] is False and "CLM-1003" in tool_result["content"]
    assert namespace["toolkit"].usage["calls"] == 1


def test_openai_loop_runs_as_written_against_a_scripted_model(namespace, capsys, monkeypatch):
    requests = []

    def create(**kwargs):
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if len(requests) == 1:
            call = SimpleNamespace(
                id="call_1", function=SimpleNamespace(name="search", arguments='{"query": "denied claims"}')
            )
            message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
        else:
            message = SimpleNamespace(role="assistant", content="CLM-1003 was denied.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    fake = types.ModuleType("openai")
    fake.OpenAI = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", fake)

    _run(_block_containing("from openai import OpenAI"), namespace)

    assert capsys.readouterr().out.strip() == "CLM-1003 was denied."
    assert len(requests) == 2
    assert requests[0]["tools"][0]["function"]["name"] == "search"
    tool_message = requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "call_1"
    assert "CLM-1003" in tool_message["content"]


def test_usage_and_prefix_examples_run_as_written(namespace, capsys):
    _run(_block_containing("toolkit.estimated_cost("), namespace)
    _run(_block_containing('name_prefix="claims_"'), namespace)

    output = capsys.readouterr().out
    assert "search {'query': 'windshield'} True" in output
    assert "['claims_search', 'claims_get_record', 'claims_describe_index', 'claims_grep']" in output
