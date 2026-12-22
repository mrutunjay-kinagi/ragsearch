"""
Tests for search modes (#150): keyword and hybrid search on the engine, the search tool's ``mode``
argument and weak-result signal, and ``mode`` in the retrieval evaluation and the MCP command.

Everything runs offline with the keyword-count fake embedding model.
"""

import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch import mcp_server
from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens
from libs.ragsearch.evaluation import _run_cli, run_retrieval_eval
from libs.ragsearch.setup import setup
from libs.ragsearch.tools import RagSearchToolkit
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = REPO_ROOT / "samples" / "quickstart" / "insurance_claims.csv"
KEYWORDS = ["windshield", "glass", "water", "pipe", "luggage"]

ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")


class CountingEmbeddingModel(KeywordEmbeddingModel):
    """The keyword fake, counting embed() calls so tests can assert that none was made."""

    def __init__(self, keywords):
        super().__init__(keywords)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def _engine(tmp_path, data, keywords=KEYWORDS, **options):
    return RagSearchEngine(
        data=data,
        embedding_model=CountingEmbeddingModel(keywords),
        llm_client=CannedLLMClient("Answer [1]."),
        vector_db=VectorDB(embedding_dim=len(keywords) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name=options.pop("file_name", "claims.csv"),
        **options,
    )


def _ids(results):
    return [result["citation"]["record_id"] for result in results]


@pytest.fixture
def claims(tmp_path):
    """The eight sample claims, CLM-1001 to CLM-1008 (record ids 0 to 7)."""
    return _engine(tmp_path, pd.read_csv(SAMPLE_CSV))


@pytest.fixture
def themed(tmp_path):
    """Six rows that each contain one embedding keyword, so no row is close to an unrelated query."""
    data = pd.DataFrame(
        {
            "ref": ["A-1", "A-2", "A-3", "A-4", "A-5", "A-6"],
            "note": [
                "water leak under the sink",
                "water stain on the ceiling",
                "windshield chipped by gravel",
                "windshield wiper torn off",
                "luggage lost at the airport",
                "luggage zipper broken in transit",
            ],
        }
    )
    return _engine(tmp_path, data)


# --- The gain: an exact identifier ------------------------------------------------------------------


def test_an_exact_identifier_misses_in_semantic_mode_and_hits_in_keyword_and_hybrid(claims):
    """'CLM-1007' means nothing to the embedding model; the keyword index finds the row that has it."""
    query = "CLM-1007"

    semantic = claims.search(query, top_k=3, mode="semantic")
    keyword = claims.search(query, top_k=3, mode="keyword")
    hybrid = claims.search(query, top_k=3, mode="hybrid")

    assert 6 not in _ids(semantic)
    assert _ids(keyword) == [6]
    assert _ids(hybrid)[0] == 6
    assert hybrid[0]["metadata"]["claim_id"] == "CLM-1007"


def test_retrieval_eval_shows_the_gain_per_mode(claims):
    cases = [
        {"query": "CLM-1007", "expected_text": "CLM-1007"},
        {"query": "claim CLM-1002", "expected_record_ids": [1]},
        {"query": "cracked windshield glass", "expected_text": "no glass coverage"},
        {"query": "burst water pipe", "expected_text": "plumber invoice"},
    ]

    semantic = run_retrieval_eval(claims, cases, k_values=(1, 3), mode="semantic")
    hybrid = run_retrieval_eval(claims, cases, k_values=(1, 3), mode="hybrid")
    keyword = run_retrieval_eval(claims, cases, k_values=(1, 3), mode="keyword")

    assert semantic["hit_rate"] == {"1": 0.5, "3": 0.5}
    assert semantic["missed_queries"] == ["CLM-1007", "claim CLM-1002"]
    assert hybrid["hit_rate"] == {"1": 1.0, "3": 1.0} and hybrid["mrr"] == 1.0
    assert keyword["hit_rate"]["1"] == 1.0
    assert (semantic["mode"], hybrid["mode"], keyword["mode"]) == ("semantic", "hybrid", "keyword")
    assert (semantic["embedding_requests"], hybrid["embedding_requests"], keyword["embedding_requests"]) == (4, 4, 0)


# --- Engine: modes and result fields ----------------------------------------------------------------


def test_default_search_is_semantic_with_the_unchanged_result_shape(claims):
    default = claims.search("cracked windshield glass", top_k=3)
    explicit = claims.search("cracked windshield glass", top_k=3, mode="semantic")

    assert claims.search_mode == "semantic"
    assert default == explicit
    assert all(set(result) == {"metadata", "citation", "similarity"} for result in default)
    assert _ids(default)[0] == 2
    assert default[0]["similarity"] == pytest.approx(1.0, abs=0.02)


def test_keyword_mode_makes_no_embedding_request(claims):
    calls_before = claims.embedding_model.calls

    results = claims.search("windshield", top_k=3, mode="keyword")

    assert claims.embedding_model.calls == calls_before
    assert _ids(results) == [2]
    assert set(results[0]) == {"metadata", "citation", "keyword_score", "matched_by"}
    assert results[0]["matched_by"] == ["keyword"]
    assert results[0]["keyword_score"] > 0


def test_keyword_mode_returns_only_matching_records_and_may_return_none(claims):
    assert claims.search("volcano eruption", top_k=5, mode="keyword") == []
    assert _ids(claims.search("luggage airline", top_k=5, mode="keyword")) == [6]


def test_hybrid_results_carry_fusion_score_and_how_each_matched(themed):
    calls_before = themed.embedding_model.calls

    results = themed.search("A-4 water", top_k=6, mode="hybrid")

    assert themed.embedding_model.calls == calls_before + 1
    by_id = {result["citation"]["record_id"]: result for result in results}
    # Rows 0 and 1 hold 'water' (semantic and keyword); row 3 holds 'A-4' (keyword, and a low similarity).
    assert by_id[0]["matched_by"] == ["semantic", "keyword"]
    assert by_id[3]["matched_by"] == ["semantic", "keyword"]
    assert by_id[4]["matched_by"] == ["semantic"]
    assert "keyword_score" not in by_id[4] and "similarity" in by_id[4]
    scores = [result["fusion_score"] for result in results]
    assert scores == sorted(scores, reverse=True)
    assert set(_ids(results)[:3]) == {0, 1, 3}
    # similarity keeps its meaning: the cosine similarity that semantic mode reports.
    semantic = {r["citation"]["record_id"]: r["similarity"] for r in themed.search("A-4 water", top_k=6)}
    assert all(result["similarity"] == pytest.approx(semantic[record_id]) for record_id, result in by_id.items())


def test_hybrid_score_is_half_similarity_and_half_keyword_evidence(themed):
    results = themed.search("water", top_k=2, mode="hybrid")

    # Rows 0 and 1 hold the whole query ('water') and share the best similarity: 0.5 + 0.5 each.
    assert sorted(_ids(results)) == [0, 1]
    assert [result["fusion_score"] for result in results] == pytest.approx([1.0, 1.0])
    # An identifier from the query puts its record first, with a score above 1.
    single = themed.search("A-4", top_k=1, mode="hybrid")[0]
    assert single["citation"]["record_id"] == 3
    assert single["fusion_score"] >= 1.5  # the identifier bonus, plus full keyword evidence


def test_hybrid_with_no_keyword_match_falls_back_to_the_semantic_ranking(themed):
    hybrid = themed.search("waterlogged", top_k=3, mode="hybrid")
    semantic = themed.search("waterlogged", top_k=3, mode="semantic")

    # The two 'water' rows lead both; the rest tie on similarity, so their order is not compared.
    assert sorted(_ids(hybrid)[:2]) == sorted(_ids(semantic)[:2]) == [0, 1]
    assert all(result["matched_by"] == ["semantic"] for result in hybrid)
    assert all("keyword_score" not in result for result in hybrid)


def test_an_unknown_mode_is_rejected(claims, tmp_path):
    with pytest.raises(ValueError, match="semantic, keyword, hybrid"):
        claims.search("water", mode="bm25")
    with pytest.raises(ValueError, match="semantic, keyword, hybrid"):
        _engine(tmp_path / "other", pd.read_csv(SAMPLE_CSV), search_mode="fuzzy")


def test_the_reranker_runs_after_fusion(tmp_path):
    seen = []

    class ReverseReranker:
        def rerank(self, query, results):
            seen.append([dict(result) for result in results])
            return list(reversed(results))

    engine = _engine(tmp_path, pd.read_csv(SAMPLE_CSV), reranker=ReverseReranker())

    results = engine.search("CLM-1007", top_k=3, mode="hybrid")

    (received,) = seen
    assert _ids(received)[0] == 6 and all("fusion_score" in result for result in received)
    # The reranker is given the candidate pool (all eight claims here); the first top_k of its answer come back.
    assert len(received) == 8
    assert _ids(results) == list(reversed(_ids(received)))[:3]


def test_engine_search_mode_sets_the_default_and_answer_uses_it(tmp_path):
    engine = _engine(tmp_path, pd.read_csv(SAMPLE_CSV), search_mode="keyword")
    calls_before = engine.embedding_model.calls

    payload = engine.answer("CLM-1007", top_k=2)

    assert engine.embedding_model.calls == calls_before
    assert [citation["record_id"] for citation in payload["citations"]] == [6]
    assert "keyword_score:" in payload["context"] and "similarity:" not in payload["context"]
    assert _ids(engine.search("CLM-1007", top_k=2)) == [6]
    # A per-call mode still overrides the engine default.
    assert "similarity" in engine.search("CLM-1007", top_k=1, mode="semantic")[0]
    assert engine.observability_events[-1]["payload"]["mode"] == "semantic"


def test_semantic_answer_context_is_unchanged(claims):
    payload = claims.answer("cracked windshield glass", top_k=1)

    assert "similarity: " in payload["context"] and "keyword_score" not in payload["context"]


def test_hybrid_answer_context_shows_similarity_or_keyword_score(tmp_path):
    engine = _engine(tmp_path, pd.read_csv(SAMPLE_CSV), search_mode="hybrid")

    payload = engine.answer("CLM-1007", top_k=1)

    assert payload["citations"][0]["record_id"] == 6
    assert payload["context"].count("similarity: ") + payload["context"].count("keyword_score: ") == 1


# --- Engine: the keyword index stays aligned with the vectors ---------------------------------------


def test_the_keyword_index_is_correct_when_embeddings_come_from_the_cache(tmp_path):
    data = pd.read_csv(SAMPLE_CSV)
    first = _engine(tmp_path, data)
    second = _engine(tmp_path, data)

    assert first.indexing_diagnostics["embedded_records"] == 8
    assert second.indexing_diagnostics["reused_records"] == 8
    assert second.indexing_diagnostics["embedded_records"] == 0
    assert len(second.lexical_index) == 8
    for query in ("CLM-1007", "windshield", "plumber invoice"):
        assert _ids(second.search(query, mode="keyword")) == _ids(first.search(query, mode="keyword"))
        assert _ids(second.search(query, mode="hybrid")) == _ids(first.search(query, mode="hybrid"))
    assert _ids(second.search("CLM-1007", mode="hybrid"))[0] == 6


def test_the_keyword_index_follows_changed_rows_with_a_partly_reused_cache(tmp_path):
    data = pd.read_csv(SAMPLE_CSV)
    _engine(tmp_path, data)
    changed = data.copy()
    changed.loc[1, "description"] = "Volcano ash covered the solar panels."

    engine = _engine(tmp_path, changed)

    assert engine.indexing_diagnostics["reused_records"] == 7
    assert engine.indexing_diagnostics["changed_records"] == 1
    assert _ids(engine.search("volcano", mode="keyword")) == [1]
    assert engine.search("plumber", mode="keyword") == []


def test_keyword_and_hybrid_search_address_chunks_of_a_chunked_document(tmp_path):
    words = ["intro"] * 40 + ["water"] * 39 + ["REF-77"] + ["windshield"] * 40
    data = pd.DataFrame(
        [
            {"text": " ".join(words), "metadata": {}, "source_path": "/docs/letter.txt",
             "parser_name": "fallback/plain_text"},
            {"text": "luggage " * 30, "metadata": {}, "source_path": "/docs/other.txt",
             "parser_name": "fallback/plain_text"},
        ]
    )
    engine = _engine(
        tmp_path,
        data,
        file_name="letter.txt",
        text_columns=["text"],
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=40, overlap_words=0),
    )

    assert len(engine.lexical_index) == len(engine.index_data) == 4
    keyword = engine.search("REF-77", top_k=3, mode="keyword")
    hybrid = engine.search("REF-77", top_k=3, mode="hybrid")

    assert _ids(keyword) == [1]
    assert keyword[0]["metadata"]["chunk_index"] == 1
    assert "REF-77" in keyword[0]["metadata"]["combined_text"]
    assert _ids(hybrid)[0] == 1
    # Every keyword hit is the chunk that holds the term, not another chunk of the same document.
    for term, chunk in (("intro", 0), ("windshield", 2), ("luggage", 3)):
        assert _ids(engine.search(term, top_k=4, mode="keyword")) == [chunk]


def test_metadata_columns_of_documents_are_not_keyword_searchable(tmp_path):
    data = pd.DataFrame(
        [
            {"text": "water damage report", "metadata": {}, "source_path": "/docs/alpha.txt", "parser_name": "plain"},
            {"text": "windshield repair note", "metadata": {}, "source_path": "/docs/beta.txt", "parser_name": "plain"},
            {"text": "luggage claim form", "metadata": {}, "source_path": "/docs/gamma.txt", "parser_name": "plain"},
        ]
    )
    engine = _engine(tmp_path, data, text_columns=["text"])

    assert engine.search("beta.txt", mode="keyword") == []
    assert _ids(engine.search("repair", mode="keyword")) == [1]


def test_non_semantic_search_mode_needs_an_indexed_backend(tmp_path):
    with pytest.raises(ValueError, match="indexed vector backend"):
        RagSearchEngine(
            data=pd.read_csv(SAMPLE_CSV),
            embedding_model=KeywordEmbeddingModel(KEYWORDS),
            llm_client=None,
            vector_db=None,
            save_dir=str(tmp_path / "embeddings"),
            search_mode="hybrid",
        )


# --- setup() ----------------------------------------------------------------------------------------


@pytest.fixture
def offline_setup(monkeypatch):
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        ragsearch_setup_module, "create_embedding_model", lambda **kwargs: CountingEmbeddingModel(KEYWORDS)
    )


def test_setup_defaults_to_semantic_and_accepts_search_mode(offline_setup, tmp_path):
    default = setup(SAMPLE_CSV, llm_provider=None, embedding_api_key="k", embeddings_dir=str(tmp_path / "a"))
    hybrid = setup(
        SAMPLE_CSV, llm_provider=None, embedding_api_key="k", embeddings_dir=str(tmp_path / "b"), search_mode="hybrid"
    )

    assert default.search_mode == "semantic"
    assert set(default.search("CLM-1007", top_k=1)[0]) == {"metadata", "citation", "similarity"}
    assert hybrid.search_mode == "hybrid"
    assert _ids(hybrid.search("CLM-1007", top_k=1)) == [6]


def test_setup_rejects_an_unknown_search_mode_before_calling_a_provider(monkeypatch, tmp_path):
    def fail(**kwargs):
        raise AssertionError("no provider may be created for an invalid search_mode")

    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", fail)

    with pytest.raises(ValueError, match="semantic, keyword, hybrid"):
        setup(SAMPLE_CSV, llm_provider=None, embedding_api_key="k", embeddings_dir=str(tmp_path), search_mode="x")


# --- Toolkit: the mode argument ---------------------------------------------------------------------


def test_the_search_tool_defaults_to_hybrid_and_reports_how_each_hit_matched(claims):
    toolkit = claims.as_tools()

    result = toolkit.call("search", {"query": "CLM-1007", "top_k": 3})

    assert toolkit.search_mode == "hybrid" and result["mode"] == "hybrid"
    best = result["results"][0]
    assert best["fields"]["claim_id"] == "CLM-1007"
    assert best["matched_by"] == ["semantic", "keyword"]
    assert all(item["matched_by"] == ["semantic"] for item in result["results"][1:])
    assert "weak_results" not in result
    json.dumps(result)


def test_the_search_tool_schema_offers_the_three_modes(claims):
    spec = claims.as_tools().specs[0]
    mode = spec.input_schema["properties"]["mode"]

    assert mode["enum"] == ["semantic", "keyword", "hybrid"] and mode["default"] == "hybrid"
    assert spec.input_schema["required"] == ["query"]
    for phrase in ("mode='keyword'", "identifier", "mode='semantic'", "matched_by", "weak_results"):
        assert phrase in spec.description
    assert claims.as_tools(search_mode="semantic").specs[0].input_schema["properties"]["mode"]["default"] == "semantic"


def test_the_model_can_choose_the_mode_per_call(claims):
    toolkit = claims.as_tools()

    semantic = toolkit.call("search", {"query": "CLM-1007", "top_k": 3, "mode": "semantic"})
    keyword = toolkit.call("search", {"query": "CLM-1007", "top_k": 3, "mode": "Keyword"})

    assert semantic["mode"] == "semantic"
    assert "CLM-1007" not in [item["fields"]["claim_id"] for item in semantic["results"]]
    assert all(item["matched_by"] == ["semantic"] for item in semantic["results"])
    assert keyword["mode"] == "keyword"
    assert [item["fields"]["claim_id"] for item in keyword["results"]] == ["CLM-1007"]
    assert keyword["results"][0]["matched_by"] == ["keyword"]


def test_an_invalid_mode_is_a_structured_error(claims):
    result = claims.as_tools().call("search", {"query": "water", "mode": "fuzzy"})

    assert result["error"]["type"] == "invalid_arguments"
    assert "semantic, keyword, hybrid" in result["error"]["message"]


def test_tool_scores_follow_the_mode(themed):
    toolkit = themed.as_tools()

    semantic = toolkit.call("search", {"query": "water", "top_k": 2, "mode": "semantic"})
    hybrid = toolkit.call("search", {"query": "water", "top_k": 2, "mode": "hybrid"})
    keyword = toolkit.call("search", {"query": "water", "top_k": 2, "mode": "keyword"})

    engine_similarity = themed.search("water", top_k=1)[0]["similarity"]
    assert semantic["results"][0]["score"] == round(engine_similarity, 4)
    # Fused score: 1.0 is "the best similarity and the whole query in the record". Both rows are that.
    assert [item["score"] for item in hybrid["results"]] == [1.0, 1.0]
    # The identifier bonus is not shown: the tool's score stops at 1.0.
    assert RagSearchToolkit._result_score({"fusion_score": 1.75}, "hybrid") == 1.0
    assert RagSearchToolkit._result_score({"fusion_score": 0.5}, "hybrid") == 0.5
    assert keyword["results"][0]["score"] == round(themed.search("water", top_k=1, mode="keyword")[0]["keyword_score"], 4)


def test_keyword_mode_counts_no_embedding_request_in_usage(claims):
    toolkit = claims.as_tools()
    calls_before = claims.embedding_model.calls

    toolkit.call("search", {"query": "CLM-1007", "mode": "keyword"})
    assert claims.embedding_model.calls == calls_before
    assert toolkit.usage["embedding_requests"] == 0 and toolkit.usage["embedding_input_tokens"] == 0
    assert "embedding_requests" not in toolkit.call_log[-1]

    toolkit.call("search", {"query": "CLM-1007"})
    assert toolkit.usage["embedding_requests"] == 1


def test_toolkit_mode_is_independent_of_the_engine_mode(claims):
    assert claims.search_mode == "semantic"
    assert claims.as_tools().call("search", {"query": "CLM-1007", "top_k": 1})["results"][0]["record_id"] == 6
    assert set(claims.search("CLM-1007", top_k=1)[0]) == {"metadata", "citation", "similarity"}


def test_invalid_toolkit_search_options_are_rejected(claims):
    for options in ({"search_mode": "fuzzy"}, {"weak_similarity_threshold": "low"}, {"weak_similarity_spread": True}):
        with pytest.raises(ValueError):
            claims.as_tools(**options)


def test_an_engine_without_a_keyword_index_gets_a_semantic_only_tool(claims):
    claims.lexical_index = None

    toolkit = RagSearchToolkit(claims)

    assert toolkit.search_mode == "semantic"
    assert toolkit.specs[0].input_schema["properties"]["mode"]["enum"] == ["semantic"]
    assert toolkit.specs[0].description.startswith("Semantic search over")
    assert toolkit.call("search", {"query": "windshield", "top_k": 1})["results"][0]["record_id"] == 2
    assert toolkit.call("search", {"query": "x", "mode": "keyword"})["error"]["type"] == "invalid_arguments"
    with pytest.raises(ValueError, match="keyword index"):
        RagSearchToolkit(claims, search_mode="hybrid")


# --- Toolkit: weak-result signal --------------------------------------------------------------------


def test_weak_results_are_flagged_when_nothing_overlaps_and_similarity_is_low(themed):
    toolkit = themed.as_tools()

    result = toolkit.call("search", {"query": "volcano eruption insurance", "top_k": 3})

    assert result["weak_results"] is True
    assert result["weak_reason"] == "no_keyword_overlap_low_similarity"
    for phrase in ("Rephrase", "mode='keyword'", "does not contain"):
        assert phrase in result["hint"]
    assert len(result["results"]) == 3, "the results are still returned; the flag is advice"
    assert toolkit.usage["llm_requests"] == 0


@pytest.mark.parametrize("mode", ["hybrid", "semantic"])
def test_results_with_a_query_word_are_not_flagged(themed, mode):
    result = themed.as_tools().call("search", {"query": "water", "top_k": 3, "mode": mode})

    assert "weak_results" not in result and "weak_reason" not in result and "hint" not in result


def test_a_close_semantic_match_without_shared_words_is_not_flagged(themed):
    # 'waterlogged' shares no whole word with any row, but the fake embedding puts it next to 'water'.
    result = themed.as_tools().call("search", {"query": "waterlogged", "top_k": 2})

    assert all(item["matched_by"] == ["semantic"] for item in result["results"])
    assert result["results"][0]["record_id"] in (0, 1)
    assert "weak_results" not in result


def test_a_low_similarity_hit_that_contains_a_query_word_is_not_flagged(themed):
    # 'A-4' is found by keyword only; its row has a low similarity, yet the exact match is good evidence.
    result = themed.as_tools().call("search", {"query": "A-4", "top_k": 1})

    assert result["results"][0]["fields"]["ref"] == "A-4"
    assert "weak_results" not in result


def test_a_keyword_search_that_matches_nothing_is_flagged(themed):
    result = themed.as_tools().call("search", {"query": "volcano", "mode": "keyword"})

    assert result["results"] == []
    assert result["weak_results"] is True and result["weak_reason"] == "no_keyword_match"
    assert "mode='hybrid'" in result["hint"]


def test_words_found_in_most_records_do_not_count_as_overlap(tmp_path):
    data = pd.DataFrame(
        {
            "claim_id": ["CLM-1", "CLM-2", "CLM-3", "CLM-4"],
            "description": ["water in the cellar", "water in the attic", "windshield in pieces", "luggage in transit"],
        }
    )
    toolkit = _engine(tmp_path, data).as_tools()

    # 'clm' and 'in' are in every row: an unknown id must not look like a keyword match.
    result = toolkit.call("search", {"query": "CLM-9999 in", "top_k": 2})

    assert all(item["matched_by"] == ["semantic"] for item in result["results"])
    assert result["weak_reason"] == "no_keyword_overlap_low_similarity"


def test_the_similarity_threshold_is_configurable_and_can_be_switched_off(themed):
    query = {"query": "volcano eruption insurance", "top_k": 3}
    top = themed.search(query["query"], top_k=1)[0]["similarity"]
    assert 0.05 < top < 0.3

    assert "weak_results" not in themed.as_tools(
        weak_similarity_threshold=0.05, weak_similarity_spread=None
    ).call("search", query)
    assert themed.as_tools(weak_similarity_threshold=0.9, weak_similarity_spread=None).call("search", query)[
        "weak_reason"
    ] == "no_keyword_overlap_low_similarity"
    assert "weak_results" not in themed.as_tools(
        weak_similarity_threshold=None, weak_similarity_spread=None
    ).call("search", query)


def test_flat_similarities_are_flagged_even_when_none_is_below_the_threshold(themed):
    query = {"query": "volcano eruption insurance", "top_k": 4}
    toolkit = themed.as_tools(weak_similarity_threshold=None)

    result = toolkit.call("search", query)

    scores = [item["score"] for item in toolkit.call("search", {**query, "mode": "semantic"})["results"]]
    assert max(scores) - min(scores) < 0.02
    assert result["weak_reason"] == "no_keyword_overlap_flat_similarity"
    assert "none stands out" in result["hint"]
    # Fewer than three results say nothing about flatness.
    assert "weak_results" not in toolkit.call("search", {**query, "top_k": 2})
    # A wider spread than the configured one is not flat.
    assert "weak_results" not in themed.as_tools(
        weak_similarity_threshold=None, weak_similarity_spread=0.0
    ).call("search", query)


def test_a_flagged_result_still_fits_the_smallest_budget(tmp_path):
    data = pd.DataFrame(
        {"ref": ["A-1", "A-2", "A-3"], "note": ["water " * 400, "windshield " * 400, "luggage " * 400]}
    )
    toolkit = _engine(tmp_path, data).as_tools(max_result_tokens=200)

    result = toolkit.call("search", {"query": "volcano eruption insurance", "top_k": 3})

    assert result["weak_results"] is True
    assert estimate_tokens(json.dumps(result, ensure_ascii=False, separators=(",", ":"))) <= 200
    assert len(result["results"]) == 1 and "hint" in result


# --- Evaluation CLI and MCP command -----------------------------------------------------------------


def build_claims_engine():
    """Engine factory for the CLI test (the sample claims with offline embeddings)."""
    import tempfile

    return _engine(Path(tempfile.mkdtemp()), pd.read_csv(SAMPLE_CSV))


def test_evaluation_cli_accepts_a_mode(tmp_path, capsys):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps([{"query": "CLM-1007", "expected_text": "CLM-1007"}]), encoding="utf-8")
    common = [
        "--engine-factory", "libs.tests.test_hybrid_search.build_claims_engine",
        "--cases", str(cases_path), "--retrieval", "--min-hit-rate", "1.0",
    ]

    semantic_exit = _run_cli(common)
    semantic = json.loads(capsys.readouterr().out)
    hybrid_exit = _run_cli(common + ["--mode", "hybrid"])
    hybrid = json.loads(capsys.readouterr().out)

    assert (semantic_exit, semantic["mode"], semantic["hit_rate"]["5"]) == (1, "semantic", 0.0)
    assert (hybrid_exit, hybrid["mode"], hybrid["hit_rate"]["1"]) == (0, "hybrid", 1.0)
    with pytest.raises(SystemExit):
        _run_cli(common + ["--mode", "fuzzy"])


def test_mcp_command_search_mode_option_sets_the_tool_default():
    factory = ["--engine-factory", "libs.tests.test_hybrid_search.build_claims_engine"]

    default = mcp_server.build_toolkit(mcp_server._build_parser().parse_args(factory))
    semantic = mcp_server.build_toolkit(mcp_server._build_parser().parse_args(factory + ["--search-mode", "semantic"]))

    assert default.search_mode == "hybrid"
    assert semantic.search_mode == "semantic"
    assert semantic.specs[0].input_schema["properties"]["mode"]["default"] == "semantic"


# --- Review fixes ----------------------------------------------------------------------------------------


def _mostly_water(tmp_path):
    data = pd.DataFrame(
        {
            "claim_id": [f"CLM-100{number}" for number in range(6)],
            "description": ["water damage in the cellar"] * 4 + ["windshield cracked", "luggage lost"],
        }
    )
    return _engine(tmp_path, data).as_tools()


def test_words_in_most_records_are_reported_as_too_common_not_as_absent(tmp_path):
    toolkit = _mostly_water(tmp_path)

    common = toolkit.call("search", {"query": "water damage", "mode": "keyword"})
    absent = toolkit.call("search", {"query": "volcano", "mode": "keyword"})

    assert common["results"] == [] and common["weak_reason"] == "only_common_words"
    assert "ARE in the data" in common["hint"]
    assert absent["weak_reason"] == "no_keyword_match"


def test_results_that_contain_every_query_word_are_not_flagged_weak(tmp_path):
    toolkit = _mostly_water(tmp_path)

    result = toolkit.call("search", {"query": "water damage", "top_k": 3})

    assert len(result["results"]) == 3
    assert "weak_results" not in result and "weak_reason" not in result


def test_a_negative_top_k_gives_no_hybrid_results(tmp_path):
    engine = _engine(tmp_path, pd.DataFrame({"description": ["water", "windshield", "luggage"]}))

    assert engine.search("water", top_k=-1, mode="hybrid") == []


def test_function_words_in_a_question_are_not_keyword_matches(tmp_path):
    # Found with a real embedding model: 'in' and 'the' matched rows of a small table, so an
    # off-topic question was not flagged and keyword noise entered the hybrid ranking.
    data = pd.DataFrame(
        {
            "claim_id": [f"CLM-100{number}" for number in range(8)],
            "description": [
                "Burst pipe in the kitchen", "Windshield cracked on the motorway", "Theft of a bicycle",
                "Luggage lost in transit", "Roof damaged by hail", "Laptop stolen", "Phone screen cracked",
                "Fence blown down",
            ],
        }
    )
    engine = _engine(tmp_path, data)
    index = engine.lexical_index

    assert index.query_terms("zebra migration patterns in the Serengeti") == []
    assert engine.search("zebra migration patterns in the Serengeti", top_k=3, mode="keyword") == []
    assert index.query_terms("Why was the windshield cracked?") == ["windshield", "cracked"]
    flagged = engine.as_tools().call("search", {"query": "zebra migration patterns in the Serengeti", "top_k": 3})
    assert flagged["weak_results"] is True
    assert all(item["matched_by"] == ["semantic"] for item in flagged["results"])


def test_a_query_of_function_words_only_is_searched_as_written_and_the_list_can_be_replaced():
    from libs.ragsearch.lexical import BM25Index

    texts = ["state: OR", "state: WA", "state: CA", "state: NV", "der Hund", "the dog"]

    assert BM25Index(texts).search("or") == [(0, pytest.approx(BM25Index(texts).search("or")[0][1]))]
    assert BM25Index(texts).query_terms("the dog") == ["dog"]
    assert BM25Index(texts, stopwords=frozenset()).query_terms("the dog") == ["the", "dog"]
    assert BM25Index(texts, stopwords={"der"}).query_terms("der Hund") == ["hund"]
