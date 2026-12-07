"""
Tests for retrieval evaluation (ragsearch.evaluation.run_retrieval_eval, #142): hit rate, MRR,
result tokens, thresholds, and the --retrieval CLI. No test calls an LLM.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens
from libs.ragsearch.evaluation import RetrievalThresholds, _run_cli, load_cases, run_retrieval_eval
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = REPO_ROOT / "samples" / "quickstart"
KEYWORDS = ["water", "pipe", "windshield", "glass", "denied", "luggage"]


class NoLLM:
    """Fails the test if retrieval evaluation asks for a generated answer."""

    def generate(self, prompt, **kwargs):
        raise AssertionError("retrieval evaluation must not call the LLM")


def _engine(tmp_path, data, **options):
    return RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=NoLLM(),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        **options,
    )


@pytest.fixture
def claims(tmp_path):
    return _engine(tmp_path, pd.read_csv(SAMPLE_DIR / "insurance_claims.csv"))


def build_sample_engine():
    """Engine factory for the CLI tests (the sample claims with offline embeddings)."""
    import tempfile

    return _engine(Path(tempfile.mkdtemp()), pd.read_csv(SAMPLE_DIR / "insurance_claims.csv"))


def test_hit_rate_and_mrr_for_text_and_id_expectations(claims):
    cases = [
        # Rank 1: the windshield claim is the only row with these keywords.
        {"query": "windshield glass denied", "expected_text": "policy has no glass coverage"},
        # Matched by record id (row 6 is the lost luggage claim).
        {"query": "luggage", "expected_record_ids": [6]},
        # Nothing retrieved contains this phrase.
        {"query": "water pipe", "expected_text": "volcanic eruption"},
    ]

    summary = run_retrieval_eval(claims, cases, k_values=(1, 3))

    ranks = [item["first_hit_rank"] for item in summary["results"]]
    assert ranks == [1, 1, None]
    assert summary["hit_rate"] == {"1": 0.6667, "3": 0.6667}
    assert summary["mrr"] == 0.6667
    assert summary["missed_queries"] == ["water pipe"]
    assert summary["total_cases"] == 3 and summary["k_values"] == [1, 3]
    assert summary["embedding_requests"] == 3 and summary["llm_requests"] == 0
    assert summary["pass"] is True  # no thresholds given
    assert summary["results"][0]["retrieved_record_ids"][0] == 2


def test_a_lower_ranked_hit_counts_at_larger_k_only(tmp_path):
    # The keyword embedding ranks a note higher the closer its "water" count is to the query's one.
    data = pd.DataFrame(
        {
            "note": [
                "water leak in the hall",
                "water water stain on the ceiling",
                "water water water water meter reading for March",
            ]
        }
    )
    engine = _engine(tmp_path, data)

    summary = run_retrieval_eval(engine, [{"query": "water", "expected_text": "meter reading"}], k_values=(1, 2, 3))

    assert summary["results"][0]["first_hit_rank"] == 3
    assert summary["results"][0]["reciprocal_rank"] == 0.3333
    assert summary["hit_rate"] == {"1": 0.0, "2": 0.0, "3": 1.0}
    assert summary["mrr"] == 0.3333


def test_text_matching_ignores_case_and_whitespace_and_reads_any_string_column(claims):
    cases = [
        {"query": "windshield", "expected_text": "POLICY  has\nno glass   coverage"},
        {"query": "windshield", "expected_text": "CLM-1003"},  # a value from another column
        {"query": "windshield", "expected_text": ["not there", "cracked by road debris"]},  # alternatives
    ]

    summary = run_retrieval_eval(claims, cases, k_values=(1,))

    assert summary["hit_rate"] == {"1": 1.0}


def test_a_chunk_is_matched_on_its_own_text_not_the_whole_document(tmp_path):
    words = ["intro"] * 30 + ["water"] * 30 + ["glass"] * 29 + ["bollard"]
    data = pd.DataFrame(
        [{"text": " ".join(words), "metadata": {}, "source_path": "/docs/a.txt", "parser_name": "fallback"}]
    )
    engine = _engine(
        tmp_path, data, chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=30, overlap_words=0)
    )

    # "bollard" is in the document, but only in the third chunk; a water query retrieves the second first.
    summary = run_retrieval_eval(engine, [{"query": "water", "expected_text": "bollard"}], k_values=(1, 4))

    assert summary["results"][0]["retrieved_record_ids"][0] == 1
    assert summary["results"][0]["first_hit_rank"] > 1
    assert summary["hit_rate"] == {"1": 0.0, "4": 1.0}


def test_result_tokens_and_latency_are_reported(claims):
    summary = run_retrieval_eval(claims, [{"query": "luggage", "expected_text": "luggage"}], k_values=(2,))

    result = summary["results"][0]
    expected_tokens = sum(
        estimate_tokens(claims.index_data.iloc[record_id]["combined_text"])
        for record_id in result["retrieved_record_ids"]
    )
    assert len(result["retrieved_record_ids"]) == 2
    assert result["result_tokens"] == expected_tokens == summary["mean_result_tokens"]
    assert result["latency_ms"] >= 0 and summary["mean_latency_ms"] >= 0


@pytest.mark.parametrize(
    "thresholds, passed",
    [
        (RetrievalThresholds(min_hit_rate=0.5, min_mrr=0.5), True),
        (RetrievalThresholds(min_hit_rate=0.6), False),
        (RetrievalThresholds(min_mrr=0.6), False),
    ],
)
def test_thresholds_gate_the_result(claims, thresholds, passed):
    cases = [
        {"query": "windshield glass", "expected_text": "no glass coverage"},
        {"query": "water pipe", "expected_text": "volcanic eruption"},
    ]

    summary = run_retrieval_eval(claims, cases, thresholds, k_values=(1, 3))

    assert summary["hit_rate"]["3"] == 0.5 and summary["mrr"] == 0.5
    assert summary["pass"] is passed
    assert summary["thresholds"] == {"min_hit_rate": thresholds.min_hit_rate, "min_mrr": thresholds.min_mrr}


@pytest.mark.parametrize(
    "cases, message",
    [
        ([], "at least one case"),
        (["windshield"], "must be a JSON object"),
        ([{"query": " ", "expected_text": "x"}], "non-empty query"),
        ([{"query": "windshield"}], "case 1 ('windshield') has no expectation"),
        ([{"query": "windshield", "expected_text": ""}], "expected_text entries must be non-empty"),
        ([{"query": "windshield", "expected_record_ids": ["two"]}], "expected_record_ids must be integers"),
        ([{"query": "windshield", "expected_text": {"a": 1}}], "must be lists"),
    ],
)
def test_invalid_cases_are_rejected(claims, cases, message):
    with pytest.raises(ValueError) as error:
        run_retrieval_eval(claims, cases)

    assert message in str(error.value)


@pytest.mark.parametrize(
    "options",
    [
        {"k_values": ()},
        {"k_values": (0, 3)},
        {"thresholds": RetrievalThresholds(min_hit_rate=1.5)},
        {"thresholds": RetrievalThresholds(min_mrr=-0.1)},
    ],
)
def test_invalid_settings_are_rejected(claims, options):
    with pytest.raises(ValueError):
        run_retrieval_eval(claims, [{"query": "windshield", "expected_text": "glass"}], **options)


def test_shipped_sample_cases_carry_expectations_found_in_the_sample_data(claims):
    cases = load_cases(SAMPLE_DIR / "eval_cases.json")
    sample = (SAMPLE_DIR / "insurance_claims.csv").read_text(encoding="utf-8")

    summary = run_retrieval_eval(claims, cases, k_values=(1, 3))

    assert cases and all(case["expected_text"] in sample for case in cases)
    # The offline keyword embedding cannot relate "water damage" to a burst pipe, so only the
    # windshield case is asserted here; the README example runs both against a real model.
    windshield = [item for item in summary["results"] if "windshield" in item["query"]]
    assert [item["first_hit_rank"] for item in windshield] == [1]


def test_cli_retrieval_mode_reports_metrics_and_gates_on_thresholds(tmp_path, capsys):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [
                {"query": "windshield glass", "expected_text": "no glass coverage"},
                {"query": "water pipe", "expected_text": "volcanic eruption"},
            ]
        ),
        encoding="utf-8",
    )
    common = ["--engine-factory", "libs.tests.test_retrieval_eval.build_sample_engine", "--cases", str(cases_path)]

    passing = _run_cli(common + ["--retrieval", "--k", "1,3", "--min-hit-rate", "0.5", "--summary-only"])
    line = capsys.readouterr().out.strip()
    failing = _run_cli(common + ["--retrieval", "--min-mrr", "0.9"])
    report = json.loads(capsys.readouterr().out)

    assert passing == 0
    assert line.startswith("pass=True total_cases=2 hit_rate@1=0.5 hit_rate@3=0.5 mrr=0.5 mean_result_tokens=")
    assert line.endswith("llm_requests=0")
    assert failing == 1
    assert report["pass"] is False and report["k_values"] == [1, 3, 5] and report["missed_queries"] == ["water pipe"]
