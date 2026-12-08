"""
Tests for the reranker's candidate pool (#116).

A reranker that is given only ``top_k`` results can reorder them, but can never return a result the
first ranking placed lower. With a reranker, search() now retrieves a wider pool, reranks it, and
returns the first ``top_k``. Everything runs offline.
"""

import importlib
from pathlib import Path

import pandas as pd
import pytest

from libs.ragsearch.engine import RERANK_CANDIDATE_MULTIPLIER, RERANK_MIN_CANDIDATES, RagSearchEngine
from libs.ragsearch.reranking import NoOpReranker
from libs.ragsearch.setup import setup
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

KEYWORDS = ["water"]
ROWS = 30
ragsearch_setup = importlib.import_module("libs.ragsearch.setup")


class CountingModel(KeywordEmbeddingModel):
    def __init__(self):
        super().__init__(KEYWORDS)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


class PreferMarked:
    """Puts the results whose note says 'urgent' first, and records what it was given."""

    def __init__(self):
        self.seen = []

    def rerank(self, query, results):
        self.seen.append([result["citation"]["record_id"] for result in results])
        return sorted(results, key=lambda result: "urgent" not in result["metadata"]["note"])


def _data():
    # Row i mentions water (ROWS - i) times, so the semantic ranking is 0, 1, 2, ... Row 12 is marked.
    # Rows 8 to 17 also say 'roof': a word in a third of the rows, which keyword search can rank by.
    notes = [" ".join(["water"] * (ROWS - index)) + f" leak number {index}" for index in range(ROWS)]
    for index in range(8, 18):
        notes[index] += " roof"
    notes[12] += " urgent"
    return pd.DataFrame({"note": notes})


def _engine(tmp_path, **options):
    return RagSearchEngine(
        data=_data(),
        embedding_model=CountingModel(),
        llm_client=CannedLLMClient("Answer [1]."),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="notes.csv",
        **options,
    )


def _ids(results):
    return [result["citation"]["record_id"] for result in results]


def test_a_reranker_can_bring_in_a_result_from_outside_top_k(tmp_path):
    reranker = PreferMarked()
    engine = _engine(tmp_path, reranker=reranker)

    results = engine.search("water", top_k=3)

    # Row 12 is thirteenth by similarity, far outside top_k=3; the reranker saw it and put it first.
    assert _ids(results)[0] == 12
    assert len(results) == 3
    assert len(reranker.seen[0]) == RERANK_MIN_CANDIDATES == 20
    assert 12 not in _ids(_engine(tmp_path / "plain").search("water", top_k=3))


def test_without_a_reranker_exactly_top_k_results_are_retrieved(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    asked = []
    original = engine._dense_candidates
    monkeypatch.setattr(engine, "_dense_candidates", lambda query, top_k: asked.append(top_k) or original(query, top_k))

    results = engine.search("water", top_k=3)

    assert asked == [3]
    assert isinstance(engine.reranker, NoOpReranker) and engine.candidate_k is None
    assert len(results) == 3


def test_the_default_pool_grows_with_top_k(tmp_path):
    engine = _engine(tmp_path, reranker=PreferMarked())

    assert engine._candidate_pool(3) == 20
    assert engine._candidate_pool(5) == 20
    assert engine._candidate_pool(8) == 8 * RERANK_CANDIDATE_MULTIPLIER == 32
    assert engine._candidate_pool(0) == 0


def test_candidate_k_sets_the_pool_and_is_never_below_top_k(tmp_path):
    reranker = PreferMarked()
    engine = _engine(tmp_path, reranker=reranker, candidate_k=6)

    narrow = engine.search("water", top_k=3)
    wide = engine.search("water", top_k=10)

    assert len(reranker.seen[0]) == 6 and 12 not in _ids(narrow)  # row 12 is outside a pool of 6
    assert len(reranker.seen[1]) == 10 and len(wide) == 10


def test_candidate_k_with_the_default_reranker_changes_no_result(tmp_path):
    plain = _engine(tmp_path / "a").search("water", top_k=4)
    pooled = _engine(tmp_path / "b", candidate_k=15).search("water", top_k=4)

    assert _ids(pooled) == _ids(plain)


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_the_pool_applies_in_every_search_mode(tmp_path, mode):
    reranker = PreferMarked()
    engine = _engine(tmp_path, reranker=reranker)

    results = engine.search("water roof", top_k=2, mode=mode)

    assert len(results) == 2
    # Keyword mode returns only the ten rows that hold 'roof' ('water' is in every row and is ignored).
    assert len(reranker.seen[0]) == (10 if mode == "keyword" else 20)
    assert _ids(results)[0] == 12


def test_a_pool_larger_than_the_data_returns_what_there_is(tmp_path):
    reranker = PreferMarked()
    engine = _engine(tmp_path, reranker=reranker, candidate_k=500)

    results = engine.search("water", top_k=3)

    assert len(reranker.seen[0]) == ROWS and len(results) == 3


def test_the_pool_costs_one_embedding_request_and_is_reported(tmp_path):
    engine = _engine(tmp_path, reranker=PreferMarked())
    calls_before = engine.embedding_model.calls

    engine.search("water", top_k=3)

    assert engine.embedding_model.calls == calls_before + 1
    event = [e for e in engine.observability_events if e["event"] == "search_completed"][-1]
    assert event["payload"]["results_count"] == 3 and event["payload"]["candidates_count"] == 20


def test_answer_uses_the_reranked_top_k(tmp_path):
    engine = _engine(tmp_path, reranker=PreferMarked())

    response = engine.answer("water", top_k=2)

    assert [citation["record_id"] for citation in response["citations"]][0] == 12
    assert len(response["citations"]) == 2


@pytest.mark.parametrize("bad", [0, -1, 2.5, "10", True])
def test_candidate_k_must_be_a_positive_integer(tmp_path, bad):
    with pytest.raises(ValueError, match="candidate_k must be a positive integer"):
        _engine(tmp_path, candidate_k=bad)


def test_setup_passes_candidate_k_to_the_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(ragsearch_setup, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(KEYWORDS))
    path = Path(tmp_path) / "notes.csv"
    _data().to_csv(path, index=False)
    reranker = PreferMarked()

    engine = setup(
        path,
        llm_provider=None,
        embedding_provider="sentence_transformers",
        embeddings_dir=str(tmp_path / "embeddings"),
        reranker=reranker,
        candidate_k=7,
    )
    engine.search("water", top_k=2)

    assert engine.candidate_k == 7 and len(reranker.seen[0]) == 7
