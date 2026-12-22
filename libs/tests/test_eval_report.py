"""
Tests for the retrieval evaluation report (``ragsearch.eval_report``).

The report runs evaluation cases in every search mode and writes one HTML page. Everything here is
offline: the embedding model is a keyword-counting fake.
"""

import json
import re

import pandas as pd
import pytest

from libs.ragsearch import evaluation
from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.eval_report import (
    available_modes,
    build_retrieval_report,
    render_retrieval_report,
    write_retrieval_report,
)
from libs.ragsearch.evaluation import run_retrieval_eval
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

KEYWORDS = ["water", "roof", "fire", "theft"]
NOTES = [
    "CLM-1 water came through the kitchen ceiling",
    "CLM-2 roof tiles lost in the storm",
    "CLM-3 fire in the garage",
    "CLM-4 theft of a bicycle",
    "CLM-5 water and roof damage after heavy rain",
    "CLM-6 a cracked window",
]
CASES = [
    {"query": "water in the kitchen", "expected_text": "CLM-1"},
    {"query": "roof", "expected_text": "CLM-2"},
    {"query": "fire", "expected_text": "CLM-3"},
    {"query": "broken pane glass", "expected_text": "CLM-6"},  # no word in common with the data
]
_ENGINE_DIR = {}


class CountingModel(KeywordEmbeddingModel):
    def __init__(self):
        super().__init__(KEYWORDS)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def _engine(tmp_path, **options):
    return RagSearchEngine(
        data=pd.DataFrame({"note": NOTES}),
        embedding_model=CountingModel(),
        llm_client=CannedLLMClient("Answer [1]."),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="claims.csv",
        **options,
    )


def make_engine():
    """Engine factory for the command-line tests."""
    return _engine(_ENGINE_DIR["path"])


def test_the_report_has_the_numbers_of_the_retrieval_evaluation_for_every_mode(tmp_path):
    engine = _engine(tmp_path)

    report = build_retrieval_report(engine, CASES, generated_at="2026-12-08")

    assert report["modes"] == ["semantic", "keyword", "hybrid"] == available_modes(engine)
    assert report["total_cases"] == 4 and report["k_values"] == [1, 3, 5]
    for mode in report["modes"]:
        expected = run_retrieval_eval(engine, CASES, mode=mode)
        assert report["summary"][mode]["hit_rate"] == expected["hit_rate"]
        assert report["summary"][mode]["mrr"] == expected["mrr"]
        assert [case["ranks"][mode] for case in report["cases"]] == [item["first_hit_rank"] for item in expected["results"]]
    assert report["data"] == {
        "label": "claims.csv",
        "records": 6,
        "sources": [],
        "embedding_free": False,
        "embedding_model": engine.embedding_model_id,
    }
    assert report["default_mode"] == "semantic" and report["llm_requests"] == 0
    json.dumps(report)  # JSON-safe


def test_each_case_is_searched_once_per_mode(tmp_path):
    engine = _engine(tmp_path)
    before = engine.embedding_model.calls

    report = build_retrieval_report(engine, CASES)

    # Semantic and hybrid embed each query once; keyword embeds nothing; the flag costs nothing.
    assert engine.embedding_model.calls - before == 2 * len(CASES) == report["embedding_requests"]
    assert report["summary"]["keyword"]["embedding_requests"] == 0


def test_a_miss_without_a_flag_is_counted_and_a_flagged_miss_is_not(tmp_path):
    report = build_retrieval_report(_engine(tmp_path), CASES)
    glass = report["cases"][3]

    # Keyword search finds nothing for a question with no word in the data, and says so.
    assert glass["ranks"]["keyword"] is None and glass["weak"]["keyword"] == "no_keyword_match"
    assert report["summary"]["keyword"]["weak_flagged"] >= 1
    for mode in report["modes"]:
        numbers = report["summary"][mode]
        misses = sum(case["ranks"][mode] is None for case in report["cases"])
        flagged_misses = sum(case["ranks"][mode] is None and bool(case["weak"][mode]) for case in report["cases"])
        assert numbers["missed"] == misses
        assert numbers["unflagged_misses"] == misses - flagged_misses
        assert numbers["flagged_hits"] == numbers["weak_flagged"] - flagged_misses


def test_modes_can_be_chosen_and_are_checked(tmp_path):
    engine = _engine(tmp_path)

    assert build_retrieval_report(engine, CASES, modes=["hybrid"])["modes"] == ["hybrid"]
    with pytest.raises(ValueError, match="unknown mode 'fuzzy'"):
        build_retrieval_report(engine, CASES, modes=["fuzzy"])
    with pytest.raises(ValueError, match="must not repeat"):
        build_retrieval_report(engine, CASES, modes=["hybrid", "hybrid"])


def test_an_engine_without_a_keyword_index_is_measured_in_semantic_mode_only(tmp_path):
    engine = _engine(tmp_path)
    engine.lexical_index = None

    assert available_modes(engine) == ["semantic"]
    assert build_retrieval_report(engine, CASES)["modes"] == ["semantic"]
    with pytest.raises(ValueError, match="no keyword index"):
        build_retrieval_report(engine, CASES, modes=["hybrid"])


def test_the_best_mode_is_named_and_a_tie_goes_to_the_engines_own_mode(tmp_path):
    cases = [{"query": "fire", "expected_text": "CLM-3"}]  # every mode puts it first

    assert build_retrieval_report(_engine(tmp_path / "a"), cases)["best_mode"] == "semantic"
    assert build_retrieval_report(_engine(tmp_path / "b", search_mode="hybrid"), cases)["best_mode"] == "hybrid"


def test_the_page_is_self_contained_and_shows_the_numbers(tmp_path):
    report = build_retrieval_report(_engine(tmp_path), CASES, title="Claims search", generated_at="2026-12-08")

    page = render_retrieval_report(report)

    assert page.startswith("<!DOCTYPE html>") and "<title>Claims search</title>" in page
    assert "<script" not in page and "http://" not in page and "https://" not in page
    assert "4 questions" in page and "claims.csv" in page and "6 indexed records" in page
    assert page.count("<svg") == 1 and 'class="legend"' in page
    for mode in ("Semantic", "Keyword", "Hybrid"):
        assert mode in page
    assert "broken pane glass" in page and "missed" in page
    assert "With 4 questions, one question is 25 percentage points" in page
    assert "no LLM requests" in page


def test_text_from_the_data_and_the_cases_is_escaped(tmp_path):
    engine = RagSearchEngine(
        data=pd.DataFrame({"note": ["<script>alert(1)</script> water", "roof & tiles"]}),
        embedding_model=CountingModel(),
        llm_client=None,
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="x.csv",
    )
    cases = [{"query": '<img src=x onerror="1"> water', "expected_text": "<script>alert(1)</script>"}]

    page = render_retrieval_report(build_retrieval_report(engine, cases, title="<b>T</b>"))

    assert "<script" not in page and "<img" not in page and "<b>T</b>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "&lt;b&gt;T&lt;/b&gt;" in page


def test_result_text_can_be_left_out(tmp_path):
    engine = _engine(tmp_path)

    with_text = render_retrieval_report(build_retrieval_report(engine, CASES))
    without = build_retrieval_report(engine, CASES, include_text=False)
    page = render_retrieval_report(without)

    assert "kitchen ceiling" in with_text and "Top result" in with_text
    assert all(case["top_result"] == {} and case["top_source"] == {} for case in without["cases"])
    assert "kitchen ceiling" not in page and "Top result" not in page


def test_one_mode_has_no_legend_and_a_clean_run_says_so(tmp_path):
    cases = [{"query": "fire", "expected_text": "CLM-3"}]

    page = render_retrieval_report(build_retrieval_report(_engine(tmp_path), cases, modes=["semantic"]))

    assert 'class="legend"' not in page
    assert "Every question got the right record first" in page


def test_bars_are_as_long_as_their_share(tmp_path):
    report = build_retrieval_report(_engine(tmp_path), CASES, modes=["keyword"], k_values=[1])
    rate = report["summary"]["keyword"]["hit_rate"]["1"]

    page = render_retrieval_report(report)

    (width,) = re.findall(r'<path d="M150\.0,[\d.]+h([\d.]+)a', page)
    assert 0 < rate < 1
    assert float(width) + 4 == pytest.approx(400 * rate, abs=0.2)  # the plot is 400 wide; the end cap is 4


def test_write_retrieval_report_writes_the_page_and_returns_the_numbers(tmp_path):
    path = tmp_path / "out.html"

    report = write_retrieval_report(_engine(tmp_path), CASES, path, title="Claims")

    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert report["title"] == "Claims"


def test_the_command_writes_the_report_and_the_numbers(tmp_path, capsys):
    _ENGINE_DIR["path"] = tmp_path
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")
    out, numbers = tmp_path / "report.html", tmp_path / "report.json"

    code = evaluation._run_cli(
        ["report", "--engine-factory", "libs.tests.test_eval_report.make_engine", "--cases", str(cases_path),
         "--out", str(out), "--json", str(numbers), "--modes", "semantic,hybrid", "--k", "1,2", "--title", "Claims", "--no-text"]
    )

    printed = capsys.readouterr().out
    assert code == 0
    assert "semantic: hit_rate@1=" in printed and "hybrid: hit_rate@1=" in printed and "keyword" not in printed
    assert f"report written to {out}" in printed
    saved = json.loads(numbers.read_text(encoding="utf-8"))
    assert saved["modes"] == ["semantic", "hybrid"] and saved["k_values"] == [1, 2]
    page = out.read_text(encoding="utf-8")
    assert "<title>Claims</title>" in page and "kitchen ceiling" not in page


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--cases", "CASES"], "give either a file or folder to index or --engine-factory"),
        (["data.csv", "--engine-factory", "a.b", "--cases", "CASES"], "give either a file or folder to index or --engine-factory"),
        (["--engine-factory", "libs.tests.test_eval_report.make_engine", "--cases", "CASES", "--k", "one"], "--k must be"),
        (["--engine-factory", "libs.tests.test_eval_report.make_engine", "--cases", "CASES", "--modes", "fuzzy"], "unknown mode"),
    ],
)
def test_the_command_rejects_wrong_arguments(tmp_path, capsys, arguments, message):
    _ENGINE_DIR["path"] = tmp_path
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        evaluation._run_cli(["report"] + [str(cases_path) if value == "CASES" else value for value in arguments])

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_the_command_indexes_a_file_given_by_path(tmp_path, monkeypatch, capsys):
    import importlib

    ragsearch_setup = importlib.import_module("libs.ragsearch.setup")
    monkeypatch.setattr(ragsearch_setup, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(KEYWORDS))
    data = tmp_path / "claims.csv"
    pd.DataFrame({"note": NOTES}).to_csv(data, index=False)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")
    out = tmp_path / "report.html"

    code = evaluation._run_cli(
        ["report", str(data), "--cases", str(cases_path), "--out", str(out),
         "--embedding-provider", "sentence_transformers", "--embeddings-dir", str(tmp_path / "embeddings")]
    )

    assert code == 0
    page = out.read_text(encoding="utf-8")
    assert "claims.csv" in page and "6 indexed records" in page


# --- Sprint 4 revival: embedding-free engines, folder indexes, hybrid fusion ----------------------
#
# The report was written before embedding-free setup (#182), the folder index (ADR-0016) and the
# hybrid fusion rewrite (#169, fusion_score 0 to 1, above 1 only for an identifier match). These
# tests cover the combinations neither side had alone.


def _folder(tmp_path):
    root = tmp_path / "contracts"
    (root / "harbour").mkdir(parents=True)
    (root / "garden").mkdir()
    (root / "harbour" / "notes.txt").write_text(
        "The harbour bollard was cracked near pier seven. The termination clause needs ninety days notice.",
        encoding="utf-8",
    )
    (root / "garden" / "notes.txt").write_text(
        "The garden roses were pruned before the spring show.", encoding="utf-8"
    )
    (root / "invoice.md").write_text(
        "Invoice payment is due thirty days after delivery.", encoding="utf-8"
    )
    return root


FOLDER_CASES = [
    {"query": "termination clause notice", "expected_text": "ninety days"},
    {"query": "garden roses pruned", "expected_text": "spring show"},
    {"query": "invoice payment due", "expected_text": "thirty days"},
    {"query": "submarine periscope depth", "expected_text": "periscope"},  # a miss, flagged
]


def test_an_embedding_free_engine_is_measured_in_keyword_mode_only(tmp_path):
    from libs.ragsearch.setup import setup

    data = tmp_path / "claims.csv"
    pd.DataFrame({"note": NOTES}).to_csv(data, index=False)
    engine = setup(data, llm_provider=None, embedding_provider=None)

    assert available_modes(engine) == ["keyword"]
    report = build_retrieval_report(engine, CASES)
    assert report["modes"] == ["keyword"] and report["default_mode"] == "keyword"
    assert report["embedding_requests"] == 0 and report["llm_requests"] == 0
    assert report["data"]["embedding_free"] is True and report["data"]["embedding_model"] == ""
    expected = run_retrieval_eval(engine, CASES, mode="keyword")
    assert report["summary"]["keyword"]["hit_rate"] == expected["hit_rate"]
    page = render_retrieval_report(report)
    assert "keyword only, no embeddings" in page and "0 embedding requests" in page
    with pytest.raises(ValueError, match=r"embedding-free \(keyword search only\)"):
        build_retrieval_report(engine, CASES, modes=["hybrid"])


def test_the_command_reports_on_a_csv_with_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    data = tmp_path / "claims.csv"
    pd.DataFrame({"note": NOTES}).to_csv(data, index=False)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")
    out, numbers = tmp_path / "report.html", tmp_path / "report.json"

    code = evaluation._run_cli(
        ["report", str(data), "--cases", str(cases_path), "--out", str(out), "--json", str(numbers),
         "--embedding-provider", "none"]
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "keyword: hit_rate@1=" in printed and "semantic" not in printed and "hybrid" not in printed
    saved = json.loads(numbers.read_text(encoding="utf-8"))
    assert saved["modes"] == ["keyword"] and saved["embedding_requests"] == 0
    page = out.read_text(encoding="utf-8")
    assert "claims.csv" in page and "6 indexed records" in page
    assert "<script" not in page and "http://" not in page and "https://" not in page


def test_the_command_reports_on_a_folder_with_no_key_and_names_the_files(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    root = _folder(tmp_path)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(FOLDER_CASES), encoding="utf-8")
    out, numbers = tmp_path / "report.html", tmp_path / "report.json"

    code = evaluation._run_cli(
        ["report", str(root), "--cases", str(cases_path), "--out", str(out), "--json", str(numbers),
         "--embedding-provider", "none"]
    )

    assert code == 0
    assert "keyword: hit_rate@1=0.75" in capsys.readouterr().out
    saved = json.loads(numbers.read_text(encoding="utf-8"))
    assert saved["modes"] == ["keyword"] and saved["embedding_requests"] == 0
    assert saved["data"]["label"] == "contracts"
    assert saved["data"]["sources"] == ["garden/notes.txt", "harbour/notes.txt", "invoice.md"]
    assert saved["cases"][0]["ranks"]["keyword"] == 1
    assert saved["cases"][0]["top_source"]["keyword"] == "harbour/notes.txt"
    assert saved["cases"][3]["ranks"]["keyword"] is None
    assert saved["cases"][3]["weak"]["keyword"] == "no_keyword_match"
    assert saved["summary"]["keyword"]["missed"] == 1
    assert saved["summary"]["keyword"]["unflagged_misses"] == 0
    page = out.read_text(encoding="utf-8")
    assert "3 source files" in page and "harbour/notes.txt" in page and "missed" in page
    assert "<script" not in page and "http://" not in page and "https://" not in page


def test_the_command_folder_report_honours_exclude(tmp_path):
    root = _folder(tmp_path)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(FOLDER_CASES[:2]), encoding="utf-8")
    out, numbers = tmp_path / "report.html", tmp_path / "report.json"

    code = evaluation._run_cli(
        ["report", str(root), "--cases", str(cases_path), "--out", str(out), "--json", str(numbers),
         "--embedding-provider", "none", "--exclude", "garden/*"]
    )

    assert code == 0
    saved = json.loads(numbers.read_text(encoding="utf-8"))
    assert saved["data"]["sources"] == ["harbour/notes.txt", "invoice.md"]


def test_a_folder_index_with_embeddings_is_measured_in_every_mode(tmp_path, monkeypatch):
    import importlib

    ragsearch_setup = importlib.import_module("libs.ragsearch.setup")
    keywords = ["harbour", "garden", "invoice", "termination", "roses", "payment"]
    monkeypatch.setattr(
        ragsearch_setup, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(keywords)
    )
    from libs.ragsearch.setup import setup

    engine = setup(
        _folder(tmp_path),
        llm_provider=None,
        embedding_provider="sentence_transformers",
        embeddings_dir=str(tmp_path / "embeddings"),
    )

    report = build_retrieval_report(engine, FOLDER_CASES)

    assert report["modes"] == ["semantic", "keyword", "hybrid"] == available_modes(engine)
    assert report["data"]["sources"] == ["garden/notes.txt", "harbour/notes.txt", "invoice.md"]
    assert report["data"]["embedding_free"] is False
    for mode in report["modes"]:
        expected = run_retrieval_eval(engine, FOLDER_CASES, mode=mode)
        assert report["summary"][mode]["hit_rate"] == expected["hit_rate"]
        assert report["cases"][0]["top_source"][mode] == "harbour/notes.txt"
    page = render_retrieval_report(report)
    assert "3 source files" in page and "harbour/notes.txt" in page


def test_hybrid_identifier_match_ranks_first_under_the_fusion_rewrite(tmp_path):
    engine = _engine(tmp_path)
    cases = [{"query": "CLM-3", "expected_text": "CLM-3"}]

    results = engine.search("CLM-3", top_k=5, mode="hybrid")
    assert results[0]["metadata"]["note"].startswith("CLM-3")
    # fusion_score runs 0 to 1, and above 1 only for a record holding an identifier (#169).
    assert results[0]["fusion_score"] > 1.0
    assert all(result["fusion_score"] >= 0.0 for result in results)

    report = build_retrieval_report(engine, cases, modes=["hybrid"])
    assert report["cases"][0]["ranks"]["hybrid"] == 1
    assert report["summary"]["hybrid"]["hit_rate"]["1"] == 1.0
    assert report["summary"]["hybrid"]["unflagged_misses"] == 0


def test_the_command_rejects_embedding_options_with_provider_none(tmp_path, capsys):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        evaluation._run_cli(
            ["report", "data.csv", "--cases", str(cases_path),
             "--embedding-provider", "none", "--embedding-model", "some-model"]
        )

    assert excinfo.value.code == 2
    assert "keyword only" in capsys.readouterr().err


def test_the_command_without_a_key_says_how_to_run_with_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    data = tmp_path / "claims.csv"
    pd.DataFrame({"note": NOTES}).to_csv(data, index=False)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(CASES), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        evaluation._run_cli(["report", str(data), "--cases", str(cases_path)])

    assert excinfo.value.code == 2
    assert "--embedding-provider none" in capsys.readouterr().err
