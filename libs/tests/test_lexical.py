"""
Tests for the lexical index (ragsearch.lexical, #150): the tokenizer, BM25 ranking, the common-term
rule and reciprocal rank fusion.
"""

import pytest

from libs.ragsearch.lexical import RRF_K, BM25Index, reciprocal_rank_fusion, tokenize, validate_search_mode


# --- Tokenizer --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, token",
    [
        ("Claim CLM-1003 was denied.", "clm-1003"),
        ("Released in v0.2.0 today", "v0.2.0"),
        ("the a_b column", "a_b"),
        ("paid 1200 dollars", "1200"),
        ("a ratio of 3.5 to one", "3.5"),
    ],
)
def test_identifiers_versions_and_numbers_stay_one_token(text, token):
    assert token in tokenize(text)


def test_tokens_are_lower_cased_and_punctuation_is_dropped():
    assert tokenize("Water, WATER; water. (Pipe!)") == ["water", "water", "water", "pipe"]


def test_a_joined_token_is_also_indexed_as_its_parts():
    assert tokenize("CLM-1003") == ["clm-1003", "clm", "1003"]
    assert tokenize("v0.2.0") == ["v0.2.0", "v0", "2", "0"]
    assert tokenize("a_b") == ["a_b", "a", "b"]
    assert tokenize("water-damage") == ["water-damage", "water", "damage"]


def test_a_sentence_end_is_not_part_of_a_token():
    assert tokenize("See CLM-1003. Then stop-") == ["see", "clm-1003", "clm", "1003", "then", "stop"]


def test_other_separators_split_tokens():
    assert tokenize("INV/2024/07 at 12:30") == ["inv", "2024", "07", "at", "12", "30"]


def test_non_ascii_words_are_tokens():
    assert tokenize("Schäden in Zürich") == ["schäden", "in", "zürich"]


def test_empty_and_non_string_input():
    assert tokenize("") == []
    assert tokenize(None) == ["none"]
    assert tokenize(1003) == ["1003"]


# --- BM25 -------------------------------------------------------------------------------------------

CLAIMS = [
    "CLM-1001 | auto | Rear-end collision at a red light",
    "CLM-1002 | home | Burst pipe flooded the kitchen ceiling",
    "CLM-1003 | auto | Windshield cracked by road debris",
    "CLM-1004 | health | Sprained ankle after a fall at work",
    "INV-1003 | home | Invoice for the plumber",
]


def test_an_exact_identifier_ranks_its_record_first():
    index = BM25Index(CLAIMS)

    ranked = index.search("CLM-1003", top_k=5)

    assert ranked[0][0] == 2
    # 'clm' is in four of five records, so it is ignored: the other CLM rows do not match at all.
    assert [doc_id for doc_id, _ in ranked] == [2, 4]
    assert ranked[0][1] > ranked[1][1] > 0


def test_a_partial_lookup_finds_every_identifier_with_that_part():
    index = BM25Index(CLAIMS)

    assert {doc_id for doc_id, _ in index.search("1003")} == {2, 4}
    assert index.search("CLM-10") == []  # whole tokens only: no prefix matching


def test_only_records_containing_a_query_term_are_returned():
    index = BM25Index(CLAIMS)

    assert [doc_id for doc_id, _ in index.search("windshield debris", top_k=5)] == [2]
    assert index.search("volcano", top_k=5) == []
    assert index.search("", top_k=5) == []
    assert index.search("windshield", top_k=0) == []


def test_rarer_terms_and_repeated_terms_score_higher():
    index = BM25Index(
        [
            "pipe pipe pipe burst in the cellar",
            "pipe burst in the cellar once",
            "roof leak in the attic today",
            "roof tile fell in the garden",
            "fence broke near the garden gate",
            "window cracked near the garden gate",
        ]
    )

    ranked = index.search("pipe", top_k=3)
    assert [doc_id for doc_id, _ in ranked] == [0, 1]

    # 'burst' (2 records) outweighs 'garden' (3 records) for a record that has one of each kind.
    burst = dict(index.search("burst"))[1]
    garden = dict(index.search("garden"))[3]
    assert burst > garden


def test_terms_in_more_than_half_of_the_records_are_ignored():
    index = BM25Index(CLAIMS)

    assert index.document_frequency("clm") == 4
    assert index.query_terms("the CLM home claim") == ["home"]  # "the" is a function word, "clm" too common
    assert BM25Index(CLAIMS, stopwords=frozenset()).query_terms("the CLM home claim") == ["the", "home"]
    assert index.search("clm") == []

    keep_all = BM25Index(CLAIMS, max_df_ratio=None)
    assert len(keep_all.search("clm")) == 4


def test_the_common_term_rule_does_not_apply_to_one_or_two_records():
    assert [doc_id for doc_id, _ in BM25Index(["only record about water"]).search("water")] == [0]
    assert [doc_id for doc_id, _ in BM25Index(["water here", "water there"]).search("water")] == [0, 1]


def test_equal_scores_are_ordered_by_document_id():
    index = BM25Index(["alpha one", "beta two", "alpha one", "gamma three", "delta four", "epsilon five"])

    assert [doc_id for doc_id, _ in index.search("alpha")] == [0, 2]


def test_matching_reports_which_records_contain_a_query_term():
    index = BM25Index(CLAIMS)

    assert index.matching("windshield invoice", [0, 2, 4]) == {2, 4}
    assert index.matching("clm", [0, 1, 2]) == set()  # too common to count
    assert index.matching("volcano", [0, 1]) == set()
    assert index.matching("windshield", []) == set()


def test_an_empty_index_returns_nothing():
    index = BM25Index([])

    assert len(index) == 0
    assert index.search("anything") == []


@pytest.mark.parametrize("options", [{"k1": -1}, {"b": 1.5}, {"max_df_ratio": 0}, {"max_df_ratio": 2}])
def test_invalid_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        BM25Index(["text"], **options)


# --- Fusion and modes -------------------------------------------------------------------------------


def test_rrf_adds_reciprocal_ranks_with_k_60():
    fused = dict(reciprocal_rank_fusion([[7, 8], [8, 9]]))

    assert RRF_K == 60
    assert fused[8] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[7] == pytest.approx(1 / 61)
    assert fused[9] == pytest.approx(1 / 62)


def test_rrf_orders_by_score_and_breaks_ties_in_favour_of_the_first_list():
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])

    # 2 is in both lists; 1 and 4 tie at rank 1 and the first list wins; then 3 and 5 likewise.
    assert [doc_id for doc_id, _ in fused] == [2, 1, 4, 3, 5]


def test_rrf_of_nothing_is_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_validate_search_mode():
    assert validate_search_mode("hybrid") == "hybrid"
    for bad in ("Hybrid", "bm25", "", None, 1):
        with pytest.raises(ValueError, match="semantic, keyword, hybrid"):
            validate_search_mode(bad)
