"""
Offline checks for docs/cookbook-dataset-analytics.md and its notebook (#112).

The cookbook's python examples are run as written and in order, with the embedding model and the
LLM replaced by deterministic fakes. Search results that depend on the real embedding model are not
asserted; what does not depend on it (the SQL results, keyword search, the sample data) is compared
with the output the page shows.
"""

import csv
import importlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
COOKBOOK = REPO_ROOT / "docs" / "cookbook-dataset-analytics.md"
NOTEBOOK = REPO_ROOT / "docs" / "notebook-dataset-analytics.ipynb"
SAMPLES = REPO_ROOT / "samples" / "cookbook"
BUILDER = REPO_ROOT / ".github" / "ci" / "build_cookbook_notebook.py"

_PYTHON_BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
_TEXT_BLOCK = re.compile(r"^```text\n(.*?)^```", re.DOTALL | re.MULTILINE)


def _cookbook() -> str:
    return COOKBOOK.read_text(encoding="utf-8")


def _tickets() -> list:
    with (SAMPLES / "support_tickets.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _builder():
    spec = importlib.util.spec_from_file_location("build_cookbook_notebook", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cookbook_examples_run_as_written_offline(tmp_path, monkeypatch, capsys):
    pytest.importorskip("duckdb")
    setup_module = importlib.import_module("ragsearch.setup")
    llm = CannedLLMClient("Water was getting into the power connector [1].")
    monkeypatch.setattr(setup_module, "CohereClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        setup_module,
        "create_embedding_model",
        lambda **kwargs: KeywordEmbeddingModel(["charged", "refunded", "rain", "camera", "firmware"]),
    )
    monkeypatch.setattr(setup_module, "create_llm_client", lambda **kwargs: llm)
    monkeypatch.setenv("COHERE_API_KEY", "offline-test-key")
    shutil.copytree(SAMPLES, tmp_path / "samples" / "cookbook")
    monkeypatch.chdir(tmp_path)

    blocks = _PYTHON_BLOCK.findall(_cookbook())
    assert len(blocks) == 8
    namespace = {"__name__": "__main__"}
    for number, block in enumerate(blocks, start=1):
        exec(compile(block, f"{COOKBOOK.name} example {number}", "exec"), namespace)

    output = capsys.readouterr().out
    shown = "\n".join(_TEXT_BLOCK.findall(_cookbook()))
    # These lines do not depend on the embedding model, so the page must show exactly what runs.
    for line in (
        "24 tickets indexed",
        "keyword ['TCK-2017']",
        "['tickets'] [[4]]",
        "['camera', 4, 18.3]",
        "['mesh', 4, 14.0]",
        "['router', 5, 7.6]",
        "['app', 4, 5.0]",
        "keyword   hit rate at 1: 0.4  at 3: 0.4  missed: 6",
    ):
        assert line in output, line
        assert line in shown, line
    assert "Water was getting into the power connector [1]." in output
    assert "[1] record " in output
    assert "TCK-2006" in llm.prompts[0]


def test_cookbook_statements_about_the_sample_data_hold():
    tickets = _tickets()
    text = _cookbook()

    assert len(tickets) == 24 and "24 support tickets" in text
    assert len({ticket["ticket_id"] for ticket in tickets}) == 24
    for column, values in (("product", "router mesh camera app"), ("priority", "low medium high"), ("status", "open resolved escalated")):
        assert {ticket[column] for ticket in tickets} == set(values.split())
    assert all((ticket["hours_to_resolve"] != "") == (ticket["status"] == "resolved") for ticket in tickets)
    # "No ticket says 'billed' or 'two times'": the paraphrase example must stay a paraphrase.
    summaries = " ".join(ticket["summary"].lower() for ticket in tickets)
    assert "billed" not in summaries and "two times" not in summaries
    # Every ticket id the page mentions exists.
    assert set(re.findall(r"TCK-\d{4}", text)) <= {ticket["ticket_id"] for ticket in tickets}


def test_cookbook_eval_cases_name_real_tickets_and_match_the_description():
    cases = json.loads((SAMPLES / "eval_cases.json").read_text(encoding="utf-8"))
    ticket_ids = {ticket["ticket_id"] for ticket in _tickets()}

    assert len(cases) == 10 and "ten questions" in _cookbook()
    assert all(case["expected_text"] in ticket_ids for case in cases)
    assert len({case["query"] for case in cases}) == 10


def test_notebook_is_generated_from_the_cookbook():
    builder = _builder()

    assert NOTEBOOK.read_text(encoding="utf-8") == builder.render(_cookbook()), (
        "docs/notebook-dataset-analytics.ipynb is out of date: run python .github/ci/build_cookbook_notebook.py"
    )
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code == [block.strip("\n") for block in _PYTHON_BLOCK.findall(_cookbook())]
    assert all(cell["outputs"] == [] for cell in notebook["cells"] if cell["cell_type"] == "code")


def test_notebook_builder_refuses_a_cookbook_without_its_notebook_link():
    with pytest.raises(ValueError, match="link to the notebook"):
        _builder().build_notebook("# Cookbook\n\n```python\nprint(1)\n```\n")
