"""
Tests for hybrid search's fusion (#169): keyword evidence, and the fusion that uses it.

Plain reciprocal rank fusion let a record that shared one everyday word with a question outrank the
record that answered it in other words. Everything here runs offline.
"""

import math

import pandas as pd
import pytest

from libs.ragsearch.engine import RagSearchEngine
from libs.ragsearch.lexical import (
    HYBRID_IDENTIFIER_BONUS,
    HYBRID_SEMANTIC_WEIGHT,
    BM25Index,
    evidence_weighted_fusion,
    reciprocal_rank_fusion,
)
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, FakeEmbeddingResponse

TICKETS = [
    "TCK-1 | Charged twice for the yearly plan; one payment was refunded.",
    "TCK-2 | Customer cannot log in after losing the old phone two days ago.",
    "TCK-3 | The parcel was delivered to the wrong address.",
    "TCK-4 | Feature request: a dark mode for the app.",
    "TCK-5 | Camera goes offline whenever it rains.",
    "TCK-6 | Router overheats and reboots under heavy load.",
    "TCK-7 | Night vision footage is completely black.",
    "TCK-8 | Motion alerts fire constantly because of a tree branch.",
]


class ConceptEmbeddingModel:
    """Embeds by concept, so different words for one thing are close: a stand-in for a real model."""

    CONCEPTS = (
        ("charged", "billed", "payment", "refund", "refunded", "invoice"),
        ("log in", "locked out", "password"),
        ("camera", "footage", "motion"),
        ("router", "reboots", "wifi"),
    )
    model_name = "concept-fake"

    def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = str(text).lower()
            vectors.append([0.05] + [float(sum(lowered.count(word) for word in words)) for words in self.CONCEPTS])
        return FakeEmbeddingResponse(vectors)


@pytest.fixture
def tickets(tmp_path):
    return RagSearchEngine(
        data=pd.DataFrame({"text": TICKETS}),
        embedding_model=ConceptEmbeddingModel(),
        llm_client=CannedLLMClient("Answer [1]."),
        vector_db=VectorDB(embedding_dim=len(ConceptEmbeddingModel.CONCEPTS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="tickets.csv",
    )


def _ids(results):
    return [result["citation"]["record_id"] for result in results]


# --- Keyword evidence -------------------------------------------------------------------------------


def test_evidence_is_the_share_of_the_query_that_a_record_contains():
    index = BM25Index(TICKETS)

    evidence = index.query_evidence("camera offline rains", [4, 6])

    assert evidence[4] == pytest.approx(1.0)  # holds all three words
    assert evidence[6] == 0.0  # holds none


def test_a_word_the_data_does_not_contain_still_counts_against_a_partial_match():
    index = BM25Index(TICKETS)

    # 'billed' and 'times' are in no ticket. Ticket 1 holds 'customer' and 'two'; ticket 6 holds neither.
    evidence = index.query_evidence("customer billed two times", [1, 6])

    assert evidence[6] == 0.0
    assert 0.0 < evidence[1] < 0.5
    unseen = math.log(1.0 + (len(TICKETS) + 0.5) / 0.5)
    once = math.log(1.0 + (len(TICKETS) - 1 + 0.5) / 1.5)  # 'customer' and 'two' are each in one ticket
    assert evidence[1] == pytest.approx(2 * once / (2 * once + 2 * unseen))


def test_a_record_holding_an_identifier_from_the_query_has_full_evidence():
    index = BM25Index(TICKETS)

    evidence = index.query_evidence("Can you find TCK-5 and tell me the details", [4, 5])

    assert evidence[4] == 1.0
    assert evidence[5] == 0.0


def test_a_number_found_in_many_records_is_not_an_identifier():
    texts = [f"order {number} shipped in 2024" for number in range(12)] + ["an unrelated note"] * 20

    index = BM25Index(texts)
    evidence = index.query_evidence("what shipped in 2024 from the warehouse", [0, 1])

    # '2024' is in 12 records, more than the identifier limit of 3, so the share rule applies.
    assert 0.0 < evidence[0] < 1.0


def test_function_words_do_not_dilute_the_evidence():
    index = BM25Index(TICKETS)

    plain = index.query_evidence("camera offline", [4])
    wordy = index.query_evidence("why is the camera offline", [4])

    assert wordy[4] == pytest.approx(plain[4]) == pytest.approx(1.0)


def test_evidence_of_an_empty_request_or_index_is_zero():
    index = BM25Index(TICKETS)

    assert index.query_evidence("camera", []) == {}
    assert index.query_evidence("", [0]) == {0: 0.0}
    assert index.query_evidence("zzz qqq", [0]) == {0: 0.0}
    assert BM25Index([]).query_evidence("camera", [0]) == {0: 0.0}


def test_evidence_stays_between_zero_and_one_for_every_record():
    index = BM25Index(TICKETS)

    for query in ("customer payment refunded", "TCK-3 parcel", "the", "night night night"):
        values = index.query_evidence(query, range(len(TICKETS))).values()
        assert all(0.0 <= value <= 1.0 for value in values), query


# --- The fusion --------------------------------------------------------------------------------------


def test_the_closest_record_holding_the_whole_query_scores_one():
    fused = evidence_weighted_fusion([7, 8], [(7, 0.9), (9, 0.5), (8, 0.1)], {7: 1.0, 8: 0.5})

    assert fused[0] == (7, pytest.approx(1.0))
    assert dict(fused)[9] == pytest.approx(0.5 * (0.5 - 0.1) / (0.9 - 0.1))  # semantic only, rescaled
    assert dict(fused)[8] == pytest.approx(0.5 * 0.5)  # last semantic candidate: evidence only
    assert HYBRID_SEMANTIC_WEIGHT == 0.5


def test_a_weak_keyword_hit_no_longer_outranks_the_best_semantic_hit():
    # Record 1 shares one everyday word with the query; record 0 answers it in other words.
    semantic = [(0, 0.48), (2, 0.21), (3, 0.20), (1, 0.19)]

    plain = [doc for doc, _ in reciprocal_rank_fusion([[1], [doc for doc, _ in semantic]])]
    weighted = [doc for doc, _ in evidence_weighted_fusion([1], semantic, {1: 0.2})]

    assert plain[0] == 1  # the old behaviour: being in both rankings wins
    assert weighted[0] == 0


def test_similarity_is_rescaled_so_a_narrow_score_range_gives_the_same_order():
    wide = evidence_weighted_fusion([1], [(0, 0.9), (2, 0.5), (1, 0.1)], {1: 0.3})
    narrow = evidence_weighted_fusion([1], [(0, 0.89), (2, 0.85), (1, 0.81)], {1: 0.3})

    assert [doc for doc, _ in wide] == [doc for doc, _ in narrow] == [0, 2, 1]
    assert [score for _, score in wide] == pytest.approx([score for _, score in narrow])


def test_a_record_holding_an_identifier_comes_before_every_other_record():
    fused = evidence_weighted_fusion([5, 6], [(9, 0.9), (5, 0.8), (6, 0.1)], {5: 1.0, 6: 1.0}, identified=[6])

    assert [doc for doc, _ in fused] == [6, 5, 9]
    assert fused[0][1] == pytest.approx(HYBRID_IDENTIFIER_BONUS + 0.5)
    assert all(score <= 1.0 for _, score in fused[1:])


def test_on_equal_scores_the_keyword_hit_comes_first():
    fused = evidence_weighted_fusion([4], [(9, 0.7)], {4: 1.0})

    assert fused == [(4, pytest.approx(0.5)), (9, pytest.approx(0.5))]


def test_equal_similarities_all_count_as_the_best():
    fused = dict(evidence_weighted_fusion([], [(1, 0.4), (2, 0.4)], {}))

    assert fused == {1: pytest.approx(0.5), 2: pytest.approx(0.5)}


def test_fusion_of_nothing_is_empty_and_a_weight_outside_zero_to_one_is_refused():
    assert evidence_weighted_fusion([], [], {}) == []
    with pytest.raises(ValueError, match="semantic_weight must be between 0 and 1"):
        evidence_weighted_fusion([1], [(1, 0.5)], {1: 1.0}, semantic_weight=1.5)


def test_identifier_matches_names_only_records_holding_a_rare_term_with_a_digit():
    index = BM25Index(TICKETS)

    assert index.identifier_matches("What is the status of TCK-7?", range(len(TICKETS))) == {6}
    assert index.identifier_matches("camera offline", range(len(TICKETS))) == set()
    assert index.identifier_matches("TCK-7", []) == set()
    assert BM25Index([]).identifier_matches("TCK-7", [0]) == set()


# --- The engine --------------------------------------------------------------------------------------


def test_hybrid_keeps_a_paraphrased_answer_first(tickets):
    """Ticket 0 answers the question and shares no word with it; ticket 1 shares 'customer' and 'two'."""
    query = "customer billed two times"

    semantic = tickets.search(query, top_k=3, mode="semantic")
    keyword = tickets.search(query, top_k=3, mode="keyword")
    hybrid = tickets.search(query, top_k=3, mode="hybrid")

    assert _ids(semantic)[0] == 0
    assert _ids(keyword) == [1]
    assert _ids(hybrid)[0] == 0
    assert hybrid[0]["matched_by"] == ["semantic"]
    # Plain reciprocal rank fusion of the same two rankings put ticket 1 first.
    lexical = tickets._keyword_candidates(query, 20)
    dense = tickets._dense_candidates(query, 20)
    plain = reciprocal_rank_fusion([[doc for doc, _ in lexical], [doc for doc, _ in dense]])
    assert plain[0][0] == 1


def test_hybrid_still_puts_an_identifier_first_inside_a_sentence(tickets):
    for query in ("TCK-7", "What is the status of TCK-7?", "summarise TCK-7 for me"):
        hybrid = tickets.search(query, top_k=3, mode="hybrid")

        assert _ids(hybrid)[0] == 6, query
        assert "keyword" in hybrid[0]["matched_by"]
        assert hybrid[0]["fusion_score"] > 1.0


def test_hybrid_scores_are_sorted_and_bounded(tickets):
    for query in ("customer billed two times", "TCK-7", "refunded payment", "zzz"):
        scores = [result["fusion_score"] for result in tickets.search(query, top_k=5, mode="hybrid")]

        assert scores == sorted(scores, reverse=True), query
        assert all(0.0 <= score <= 1.0 + HYBRID_IDENTIFIER_BONUS for score in scores), query
