"""
Offline checks for docs/agent-evaluation.md (#151).

The guide's python examples are run as written. The ``anthropic`` package is replaced by a scripted
stand-in and the LLM by a fake, so nothing here calls a provider.
"""

import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDE = REPO_ROOT / "docs" / "agent-evaluation.md"
# The ScriptedModel example moved from the README to the advanced usage guide
# when the README was slimmed; it is still executed as written.
ADVANCED = REPO_ROOT / "docs" / "advanced-usage.md"
SAMPLE_CSV = REPO_ROOT / "samples" / "quickstart" / "insurance_claims.csv"
KEYWORDS = ["windshield", "glass", "denied", "water", "pipe"]

_PYTHON_BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)


class ClaimIdWriter:
    """Stands in for an LLM: asks for the id of the claim in the passage."""

    def generate(self, prompt, **kwargs):
        passage = prompt.split("<passage>")[-1]
        claim_id = re.search(r"CLM-\d+", passage).group(0)
        policy = passage.split("|")[1].strip()
        return json.dumps({"question": f"What is the id of the {policy} claim number {claim_id[-1]}?", "answer": claim_id})


def _block_containing(path, marker):
    matches = [block for block in _PYTHON_BLOCK.findall(path.read_text(encoding="utf-8")) if marker in block]
    assert len(matches) == 1, f"expected one python block containing {marker!r} in {path.name}"
    return matches[0]


@pytest.fixture
def namespace(tmp_path):
    engine = RagSearchEngine(
        data=pd.read_csv(SAMPLE_CSV),
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=ClaimIdWriter(),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name=SAMPLE_CSV.name,
    )
    return {"__name__": "__main__", "rag_engine": engine}


def _run(block, namespace):
    exec(compile(block, str(GUIDE), "exec"), namespace)


@pytest.mark.parametrize("path", [GUIDE, ADVANCED])
def test_offline_example_runs_as_written(path, namespace, capsys):
    _run(_block_containing(path, "ScriptedModel(["), namespace)

    output = capsys.readouterr().out
    assert output.startswith("True 1.0 2.0")
    assert namespace["report"]["results"][0]["tool_calls"][0]["arguments"] == {
        "query": "Why was the windshield claim denied?"
    }


def test_real_model_example_runs_as_written_against_a_scripted_client(namespace, capsys, monkeypatch):
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"query": "windshield"})],
                usage=SimpleNamespace(input_tokens=900, output_tokens=30),
            )
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="Denied: the policy has no glass coverage.")],
            usage=SimpleNamespace(input_tokens=1300, output_tokens=20),
        )

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda api_key: SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setenv("AGENT_EVAL_MODEL", "some-model")

    _run(_block_containing(GUIDE, "ScriptedModel(["), namespace)
    capsys.readouterr()
    _run(_block_containing(GUIDE, "max_cost_usd=0.50"), namespace)

    report = namespace["report"]
    assert [request["model"] for request in requests] == ["some-model", "some-model"]
    assert report["pass"] is True and report["guards"]["max_cost_usd"] == 0.50
    assert report["estimated_cost"]["total"] == pytest.approx(2200 * 3 / 1e6 + 50 * 15 / 1e6)
    assert capsys.readouterr().out.startswith("True 1.0 {'input': 0.0066")


def test_generation_example_runs_as_written(namespace, capsys):
    _run(_block_containing(GUIDE, "generate_eval_cases(rag_engine"), namespace)

    assert capsys.readouterr().out.startswith("8 8 {")  # eight records, so eight of the twenty asked for
    assert all(case["expected_text"].startswith("CLM-") for case in namespace["cases"])


def test_report_example_lists_the_keys_the_harness_returns(namespace):
    documented = eval(_block_containing(GUIDE, '"task_success_rate": 0.85'))  # a dict literal
    _run(_block_containing(GUIDE, "ScriptedModel(["), namespace)
    actual = namespace["report"]

    assert set(documented) <= set(actual)
    assert set(documented["results"][0]) <= set(actual["results"][0]) | {"error"}
    assert set(documented["stop_reasons"]) == set(actual["stop_reasons"])


def test_guide_is_honest_about_synthetic_cases_and_unverified_providers():
    text = GUIDE.read_text(encoding="utf-8")

    assert "Synthetic questions are easier than real ones" in text
    assert "Have a person read every generated case" in text
    assert "not against the providers" in text
