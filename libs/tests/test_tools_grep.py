"""
Tests for the agent toolkit's grep tool (ragsearch.tools and ragsearch._grep, #152): exact-match
lookups, snippets, budgets, usage, and the defence against patterns that backtrack.
"""

import json
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from libs.ragsearch import _grep
from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens
from libs.ragsearch.tools import MAX_GREP_MATCHES, MIN_RESULT_TOKENS
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

KEYWORDS = ["water", "windshield", "fire", "theft"]


def _engine(tmp_path, data, **options):
    return RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=CannedLLMClient("The pipe burst [1]."),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name=options.pop("file_name", "claims.csv"),
        **options,
    )


@pytest.fixture
def claims(tmp_path):
    data = pd.DataFrame(
        {
            "claim_id": ["CLM-1001", "CLM-1002", "CLM-1003"],
            "description": [
                "Burst pipe caused water damage in the kitchen; water everywhere.",
                "Windshield cracked by road debris. See also CLM-1001.",
                "Kitchen fire damaged the stove.",
            ],
            "amount": np.array([1200, 300, 4500], dtype=np.int64),
            "paid": [True, False, True],
            "adjuster": ["Ana", None, "Raj"],
            "filed": pd.to_datetime(["2026-01-05", "2026-02-10", None]),
        }
    )
    return _engine(tmp_path, data)


@pytest.fixture
def letter(tmp_path):
    first = ["intro"] * 40 + ["water"] * 39 + ["POL-77-A"] + ["windshield"] * 40 + ["fire"] * 40
    data = pd.DataFrame(
        [
            {"text": " ".join(first), "metadata": {"title": "Claim letter"}, "source_path": "/docs/letter.txt",
             "parser_name": "fallback/plain_text"},
            {"text": "theft " * 29 + "pol-77-a", "metadata": {}, "source_path": "/docs/other.txt",
             "parser_name": "fallback/plain_text"},
        ]
    )
    return _engine(
        tmp_path,
        data,
        file_name="letter.txt",
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=40, overlap_words=0),
    )


def _no_provider_calls(engine):
    """Make any embedding or LLM request fail the test."""

    def refuse(*args, **kwargs):
        raise AssertionError("grep must not call a provider")

    engine.embedding_model.embed = refuse
    engine.llm_client.generate = refuse


# --- Definition -------------------------------------------------------------------------------------


def test_grep_is_offered_by_default_and_can_be_turned_off(claims):
    assert "grep" in [spec.name for spec in claims.as_tools().specs]

    without = claims.as_tools(include_grep=False)

    assert [spec.name for spec in without.specs] == ["search", "get_record", "describe_index"]
    assert without.call("grep", {"pattern": "CLM"})["error"]["type"] == "unknown_tool"
    assert without.call("describe_index")["tools"] == ["search", "get_record", "describe_index"]


def test_grep_comes_before_the_answer_tool_and_takes_the_prefix(claims):
    toolkit = claims.as_tools(name_prefix="claims_", include_answer=True)

    assert [spec.name for spec in toolkit.specs][-2:] == ["claims_grep", "claims_answer"]
    assert toolkit.call("claims_grep", {"pattern": "CLM-1003"})["total_matches"] == 1


def test_description_tells_a_model_when_to_use_grep_instead_of_search(claims, letter):
    table = {spec.name: spec for spec in claims.as_tools(name_prefix="c_").specs}["c_grep"]
    document = {spec.name: spec for spec in letter.as_tools().specs}["grep"]

    assert "exact string" in table.description and "when c_search is the wrong fit" in table.description
    assert "c_get_record" in table.description and "the table 'claims.csv'" in table.description
    assert "rows" in table.description and "passages" in document.description
    schema = table.input_schema
    assert schema["required"] == ["pattern"] and schema["additionalProperties"] is False
    assert list(schema["properties"]) == ["pattern", "field", "ignore_case", "regex", "max_matches"]
    assert schema["properties"]["ignore_case"]["default"] is True
    assert schema["properties"]["regex"]["default"] is False
    assert "c_describe_index" in schema["properties"]["field"]["description"]
    assert "'text'" in document.input_schema["properties"]["field"]["description"]
    json.dumps(schema)


# --- Matching ---------------------------------------------------------------------------------------


def test_literal_pattern_finds_an_identifier_in_any_field_in_record_order(claims):
    _no_provider_calls(claims)
    toolkit = claims.as_tools()

    result = toolkit.call("grep", {"pattern": "clm-1001"})

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == {
        "matches": [
            {"record_id": 0, "field": "claim_id", "snippet": "CLM-1001", "offset": 0},
            {
                "record_id": 1,
                "field": "description",
                "snippet": "Windshield cracked by road debris. See also CLM-1001.",
                "offset": 44,
            },
        ],
        "total_matches": 2,
        "records_matched": 2,
    }
    usage = toolkit.usage
    assert usage["embedding_requests"] == 0 and usage["llm_requests"] == 0
    assert usage["by_tool"]["grep"]["calls"] == 1


def test_field_limits_the_search_to_one_column(claims):
    toolkit = claims.as_tools()

    result = toolkit.call("grep", {"pattern": "CLM-1001", "field": "claim_id"})

    assert [(match["record_id"], match["field"]) for match in result["matches"]] == [(0, "claim_id")]


def test_numbers_booleans_and_dates_match_as_text_and_missing_values_do_not(claims):
    toolkit = claims.as_tools()

    amount = toolkit.call("grep", {"pattern": "4500"})
    paid = toolkit.call("grep", {"pattern": "false", "field": "paid"})
    filed = toolkit.call("grep", {"pattern": "2026-02", "field": "filed"})
    missing = toolkit.call("grep", {"pattern": "nan"})

    assert amount["matches"] == [{"record_id": 2, "field": "amount", "snippet": "4500"}]
    assert paid["matches"] == [{"record_id": 1, "field": "paid", "snippet": "false"}]
    assert filed["matches"][0]["snippet"] == "2026-02-10T00:00:00"
    assert [toolkit.call("grep", {"pattern": word})["total_matches"] for word in ("none", "nat", "null")] == [0, 0, 0]
    assert missing["total_matches"] == 0 and missing["matches"] == []
    assert "search to search by meaning" in missing["hint"]


def test_ignore_case_can_be_turned_off_and_flags_may_be_strings(claims):
    toolkit = claims.as_tools()

    assert toolkit.call("grep", {"pattern": "ana"})["total_matches"] == 1
    assert toolkit.call("grep", {"pattern": "ana", "ignore_case": False})["total_matches"] == 0
    assert toolkit.call("grep", {"pattern": "ana", "ignore_case": "false"})["total_matches"] == 0
    assert toolkit.call("grep", '{"pattern": "CLM-100\\\\d", "regex": "true"}')["total_matches"] == 4


def test_a_literal_pattern_is_not_read_as_a_regular_expression(tmp_path):
    data = pd.DataFrame({"description": ["water cost $5.00 (approx.)", "water cost $5x00"]})
    toolkit = _engine(tmp_path, data).as_tools()

    literal = toolkit.call("grep", {"pattern": "$5.00 (approx.)"})
    regex = toolkit.call("grep", {"pattern": r"\$5.00", "regex": True})

    assert [match["record_id"] for match in literal["matches"]] == [0]
    assert [match["record_id"] for match in regex["matches"]] == [0, 1]


def test_regex_finds_a_pattern_and_counts_occurrences(claims):
    result = claims.as_tools().call("grep", {"pattern": r"wat[eo]r\b", "regex": True})

    assert result["matches"] == [
        {
            "record_id": 0,
            "field": "description",
            "snippet": "Burst pipe caused water damage in the kitchen; water everywhere.",
            "offset": 18,
            "occurrences": 2,
        }
    ]


def test_document_passages_are_searched_by_their_own_text(letter):
    _no_provider_calls(letter)
    toolkit = letter.as_tools()

    result = toolkit.call("grep", {"pattern": "POL-77-A"})

    last = len(letter.index_data) - 1
    assert [(match["record_id"], match["field"]) for match in result["matches"]] == [(1, "text"), (last, "text")]
    assert result["total_matches"] == 2 and result["records_matched"] == 2
    first = result["matches"][0]
    assert first["snippet"].startswith("...") and first["snippet"].endswith("POL-77-A")
    passage = toolkit.call("get_record", {"record_id": 1, "field": "text", "offset": first["offset"]})
    assert passage["value"] == "POL-77-A"
    assert toolkit.call("grep", {"pattern": "POL-77-A", "ignore_case": False})["total_matches"] == 1


def test_a_chunked_table_row_is_reported_once(tmp_path):
    data = pd.DataFrame(
        {"claim_id": ["CLM-1", "CLM-2"], "description": ["water " * 100, "fire " * 100]}
    )
    engine = _engine(
        tmp_path, data, chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=30, overlap_words=0)
    )
    assert len(engine.index_data) > 2

    result = engine.as_tools().call("grep", {"pattern": "CLM-2"})

    first_chunk = int((engine.index_data["source_record_id"] == 0).sum())
    assert result["matches"] == [{"record_id": first_chunk, "field": "claim_id", "snippet": "CLM-2", "offset": 0}]
    assert result["total_matches"] == 1


def test_snippet_is_a_short_window_around_the_match_not_the_record(tmp_path):
    text = "alpha " * 300 + "the  policy number\nis POL-9 exactly " + "omega " * 300
    toolkit = _engine(tmp_path, pd.DataFrame({"description": [text]})).as_tools()

    match = toolkit.call("grep", {"pattern": "POL-9"})["matches"][0]

    assert match["offset"] == text.index("POL-9")
    snippet = match["snippet"]
    assert snippet.startswith("...") and snippet.endswith("...")
    assert "the policy number is POL-9 exactly" in snippet  # whitespace is collapsed
    assert len(snippet) <= 2 * _grep.SNIPPET_CONTEXT_CHARS + len("POL-9") + 6


# --- Arguments and errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({}, "Missing required argument 'pattern'"),
        ({"pattern": "  "}, "'pattern' must be a non-empty string"),
        ({"pattern": "x", "field": "nope"}, "Fields that can be searched: claim_id, description, amount"),
        ({"pattern": "x", "regex": "yes"}, "'regex' must be true or false"),
        ({"pattern": "x", "ignore_case": 1}, "'ignore_case' must be true or false"),
        ({"pattern": "x", "max_matches": 0}, "'max_matches' must be at least 1"),
        ({"pattern": "x", "context": 3}, "Unknown argument(s): context"),
        ({"pattern": "x" * (_grep.MAX_PATTERN_CHARS + 1)}, "the limit is 200"),
        ({"pattern": "(unclosed", "regex": True}, "Not a valid regular expression"),
        ({"pattern": "(unclosed", "regex": True}, "set regex to false"),
        ({"pattern": "(a+)+$", "regex": True}, "quantifier inside a repeated group"),
        ({"pattern": "(a|ab)*c", "regex": True}, "alternation inside a repeated group"),
        ({"pattern": r"(\w+) \1", "regex": True}, "Backreferences"),
        ({"pattern": r"\w+\s+\w+\s+\w+", "regex": True}, "Use one of *, + and {n,}"),
        ({"pattern": "a?" * 20 + "b", "regex": True}, "too many open-ended quantifiers"),
        ({"pattern": "x*", "regex": True}, "matches the empty string"),
    ],
)
def test_bad_arguments_and_patterns_are_invalid_arguments_with_a_hint(claims, arguments, fragment):
    result = claims.as_tools().call("grep", arguments)

    assert set(result) == {"error"}
    assert result["error"]["type"] == "invalid_arguments"
    assert fragment in result["error"]["message"] + " " + result["error"].get("hint", "")


def test_document_field_must_be_text(letter):
    toolkit = letter.as_tools()

    assert toolkit.call("grep", {"pattern": "POL-77-A", "field": "text"})["total_matches"] == 2
    error = toolkit.call("grep", {"pattern": "POL-77-A", "field": "source"})["error"]
    assert error["type"] == "invalid_arguments" and "Fields that can be searched: text." in error["hint"]


# --- Regex safety -----------------------------------------------------------------------------------

CATASTROPHIC = ["(a+)+$", "(a*)*b", "(a|aa)+$", "(a|a?)+b", "([a-z]+)*\\d", "(?:a+){2,}b", "(.*a){12}", "((a+))+b"]


@pytest.mark.parametrize("pattern", CATASTROPHIC)
def test_catastrophic_patterns_are_rejected_before_they_run(tmp_path, pattern):
    toolkit = _engine(tmp_path, pd.DataFrame({"description": ["a" * 5000 + "!"]})).as_tools()

    started = perf_counter()
    result = toolkit.call("grep", {"pattern": pattern, "regex": True})

    assert perf_counter() - started < 1.0
    assert result["error"]["type"] == "invalid_arguments"
    assert "regex to false" in result["error"]["hint"]


@pytest.mark.parametrize("pattern", ["a*a*b", "a*a{0,9}a{0,9}a{0,9}b", r"\w*\w*\d?x", "a{0,9}" * 5 + "b"])
def test_the_slowest_accepted_patterns_stop_at_the_deadline(tmp_path, monkeypatch, pattern):
    # Polynomial backtracking on every window of a long value: bounded per window, then stopped.
    assert _grep.REGEX_SECONDS == 2.0
    monkeypatch.setattr(_grep, "REGEX_SECONDS", 0.3)  # keeps the suite fast; the mechanism is the same
    toolkit = _engine(tmp_path, pd.DataFrame({"description": ["a" * 200_000]})).as_tools()

    started = perf_counter()
    result = toolkit.call("grep", {"pattern": pattern, "regex": True})
    elapsed = perf_counter() - started

    assert elapsed < _grep.REGEX_SECONDS + 5.0  # the deadline plus one window, with slack for slow CI
    assert result["error"]["type"] == "invalid_arguments"
    assert "took longer than 0.3 seconds" in result["error"]["message"]
    assert "'field'" in result["error"]["hint"]


def test_ordinary_regexes_are_accepted():
    for pattern in [
        r"CLM-10\d\d", r"\b[A-Z]{2}\d{6}\b", r"water.*damage", r"(?:denied|rejected)", r"^Policy", r"\d+\.\d+",
        r"\d+\.?\d*", r"error\s{1,3}code\s{1,3}\d+", r"(\d{3}-)+\d", r"colou?r", r"[\w.]+@[\w.]+", r"(?i)x+y",
    ]:
        assert _grep.compile_pattern(pattern, regex=True) is not None, pattern


def test_windowed_regex_scan_finds_the_same_matches_as_a_plain_scan():
    compiled = _grep.compile_pattern(r"needle\d+", regex=True)
    text = ("x" * 137 + "needle42 ") * 40 + "needle7"
    assert len(text) > 10 * _grep.REGEX_WINDOW_CHARS

    windowed = _grep.first_match(compiled, text, windowed=True)

    assert windowed == _grep.first_match(compiled, text, windowed=False) == (137, 145, 41)
    assert _grep.first_match(compiled, "x" * 5000, windowed=True) is None
    # A match that straddles a window boundary is found once.
    straddling = "y" * (_grep.REGEX_WINDOW_CHARS - 3) + "needle123" + "y" * 900
    assert _grep.first_match(compiled, straddling, windowed=True) == (
        _grep.REGEX_WINDOW_CHARS - 3, _grep.REGEX_WINDOW_CHARS + 6, 1
    )


def test_literal_matching_of_a_long_value_is_fast_and_not_windowed(tmp_path):
    text = "a" * 300_000 + " CLM-777 " + "a" * 300_000
    toolkit = _engine(tmp_path, pd.DataFrame({"description": [text]})).as_tools()

    started = perf_counter()
    result = toolkit.call("grep", {"pattern": "a" * 150 + " clm-777"})

    assert perf_counter() - started < 2.0
    assert result["total_matches"] == 1 and result["matches"][0]["offset"] == 300_000 - 150


# --- Budgets and usage ------------------------------------------------------------------------------


def _many(tmp_path, rows=400):
    data = pd.DataFrame(
        {
            "claim_id": [f"CLM-{number}" for number in range(rows)],
            "description": [f'water "leak" in unit {number}\n' + "padding " * 30 for number in range(rows)],
        }
    )
    return _engine(tmp_path, data)


def test_max_matches_limits_the_matches_and_the_rest_are_counted(tmp_path):
    toolkit = _many(tmp_path).as_tools()

    default = toolkit.call("grep", {"pattern": "water"})
    three = toolkit.call("grep", {"pattern": "water", "max_matches": 3})
    huge = toolkit.call("grep", {"pattern": "CLM-", "field": "claim_id", "max_matches": 100000})

    assert len(default["matches"]) == 20 and default["total_matches"] == 400 and default["omitted"] == 380
    assert [match["record_id"] for match in three["matches"]] == [0, 1, 2]
    assert three["omitted"] == 397 and "397 more match(es) are not shown" in three["hint"]
    assert len(huge["matches"]) <= MAX_GREP_MATCHES and huge["total_matches"] == 400
    assert huge["records_matched"] == 400


@pytest.mark.parametrize("max_result_tokens", [MIN_RESULT_TOKENS, 500, 2000])
def test_a_grep_result_never_exceeds_the_per_call_budget(tmp_path, max_result_tokens):
    toolkit = _many(tmp_path).as_tools(max_result_tokens=max_result_tokens)

    text = toolkit.call_json("grep", {"pattern": "leak", "max_matches": 100})
    result = json.loads(text)

    assert estimate_tokens(text) <= max_result_tokens
    assert len(result["matches"]) >= 1
    assert result["total_matches"] == 400
    assert result["omitted"] == 400 - len(result["matches"])
    assert [match["record_id"] for match in result["matches"]] == list(range(len(result["matches"])))


def test_a_match_too_large_for_the_budget_is_shortened_or_counted(tmp_path):
    wide = "column_" + "x" * 300
    data = pd.DataFrame({wide: ['"' * 400 + "water"], "note": ["water"]})
    toolkit = _engine(tmp_path, data).as_tools(max_result_tokens=MIN_RESULT_TOKENS)

    text = toolkit.call_json("grep", {"pattern": '"""water'})
    result = json.loads(text)

    assert estimate_tokens(text) <= MIN_RESULT_TOKENS
    assert result["total_matches"] == 1
    assert len(result["matches"]) + result.get("omitted", 0) == 1


def test_grep_obeys_session_budgets_and_is_logged_like_the_other_tools(claims):
    toolkit = claims.as_tools(max_calls=2)

    text = toolkit.call_json("grep", {"pattern": "CLM-1002"})
    toolkit.call("grep", {"pattern": "(", "regex": True})
    refused = toolkit.call("grep", {"pattern": "CLM-1003"})

    assert refused["error"]["type"] == "budget_exhausted"
    usage = toolkit.usage
    assert usage["calls"] == 2 and usage["errors"] == 2 and usage["rejected_calls"] == 1
    assert usage["by_tool"]["grep"]["calls"] == 2 and usage["by_tool"]["grep"]["errors"] == 2
    assert usage["embedding_requests"] == 0 and usage["embedding_input_tokens"] == 0
    assert [(entry["tool"], entry["ok"], entry["error_type"]) for entry in toolkit.call_log] == [
        ("grep", True, ""),
        ("grep", False, "invalid_arguments"),
        ("grep", False, "budget_exhausted"),
    ]
    assert toolkit.call_log[0]["arguments"] == {"pattern": "CLM-1002"}
    assert toolkit.call_log[0]["result_tokens"] == estimate_tokens(text)
    assert "embedding_requests" not in toolkit.call_log[0]
    events = [event for event in claims.observability_events if event["stage"] == "tool"]
    assert [event["payload"]["tool"] for event in events] == ["grep", "grep", "grep"]
    assert events[0]["event"] == "tool_call_completed" and "arguments" not in events[0]["payload"]
    assert toolkit.estimated_cost(embedding_per_million=100.0)["embedding"] == 0.0


def test_total_result_token_budget_applies_to_grep(tmp_path):
    toolkit = _many(tmp_path).as_tools(max_result_tokens=600, max_total_result_tokens=1000)

    sizes = []
    for _ in range(5):
        text = toolkit.call_json("grep", {"pattern": "leak", "max_matches": 100})
        if "budget_exhausted" in text:
            break
        sizes.append(estimate_tokens(text))

    assert 1 <= len(sizes) < 5 and sum(sizes) <= 1000
    assert json.loads(text)["error"]["type"] == "budget_exhausted"


def test_grep_runs_through_the_anthropic_and_openai_helpers(claims):
    toolkit = claims.as_tools()

    blocks = toolkit.anthropic_tool_results(
        [{"type": "tool_use", "id": "toolu_1", "name": "grep", "input": {"pattern": "CLM-1003"}}]
    )
    messages = toolkit.openai_tool_messages(
        [{"id": "call_1", "function": {"name": "grep", "arguments": '{"pattern": "Raj", "field": "adjuster"}'}}]
    )

    assert blocks[0]["is_error"] is False and json.loads(blocks[0]["content"])["matches"][0]["record_id"] == 2
    assert json.loads(messages[0]["content"])["matches"][0]["snippet"] == "Raj"


# --- Review fixes ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    [
        "(?:(?:(?:){9999}){9999}){9999}x",  # nested fixed repeats of nothing: ran for more than a minute
        "(?:(?:){1000}){1000}b",
        "(?:(?:(?=a)){300}){300}b",
        "(?:(?:a{20}){20}){20}b",
        "a*a*a{0,3}" + r"\w" * 93 + "1",  # two open quantifiers and a long tail: 11 s
        "a*a*a?" + "(?=a)" * 36 + "c",
        "a*a*a?" + "[ab]" * 45 + "c",
        "é*é*(?:é|éé|ééé|éééé)" + "é" * 150 + "x",
        r"foo(?!.*bar)",  # a lookahead that runs past the window would give wrong answers
        r"id=7(?=.*closed)",
        r"\b",  # can never match any text
        "(?=a)",
    ],
)
def test_patterns_found_slow_or_wrong_in_review_are_refused(pattern):
    with pytest.raises(_grep.PatternError):
        _grep.compile_pattern(pattern, regex=True)


@pytest.mark.parametrize(
    "pattern, text",
    [
        (r"a*a*\w\w\w\w\w1", "a" * 400),
        (r"\w*\w*\w\w\w\w\w1", "a" * 400),
        (r"(?:a|b)*(?:a|b)*\w\w1", "a" * 400),
        (r"a*a{0,30}" + r"\w" * 10 + "1", "a" * 400),
        ("a{0,60}a{0,60}a{0,60}1", "a" * 400),
    ],
)
def test_the_costliest_accepted_patterns_finish_one_window_within_the_deadline(pattern, text):
    compiled = _grep.compile_pattern(pattern, regex=True)

    started = perf_counter()
    assert _grep.first_match(compiled, text, windowed=True) is None
    # Measured at about 0.3 s; the bound that matters is the deadline, which is checked between windows.
    assert perf_counter() - started < _grep.REGEX_SECONDS


def test_everyday_patterns_with_two_open_quantifiers_are_still_accepted():
    for pattern in [r"\w+@\w+\.com", r"CLM-\d+", r"(?:\d{3}-){2}\d{4}", r"\bclaim\w*", r"total:\s*\d+", r"(?=.{0,20}x)ab"]:
        _grep.compile_pattern(pattern, regex=True)


def test_a_dollar_anchor_is_not_satisfied_by_the_edge_of_a_window():
    text = "ERROR" + "x" * 500 + "\nsecond line"
    compiled = _grep.compile_pattern("ERROR.*$", regex=True)

    assert compiled.search(text) is None
    assert _grep.first_match(compiled, text, windowed=True) is None
    assert _grep.first_match(_grep.compile_pattern("line$", regex=True), text, windowed=True) == (513, 517, 1)


def test_the_pattern_is_matched_with_its_spaces(tmp_path):
    data = pd.DataFrame({"note": ["CLM-10 is open", "CLM-1003 is closed", "ends with x"]})
    toolkit = _engine(tmp_path, data).as_tools()

    with_space = toolkit.call("grep", {"pattern": "CLM-10 "})
    trailing = toolkit.call("grep", {"pattern": "x "})
    blank = toolkit.call("grep", {"pattern": "   "})

    assert [match["record_id"] for match in with_space["matches"]] == [0]
    assert trailing["total_matches"] == 0
    assert blank["error"]["type"] == "invalid_arguments"


def test_a_phrase_across_two_passages_is_explained_not_reported_as_absent(letter, claims):
    toolkit = letter.as_tools()

    result = toolkit.call("grep", {"pattern": "POL-77-A windshield"})

    assert result["total_matches"] == 0
    assert "runs from one passage into the next" in result["hint"]
    description = {spec.name: spec.description for spec in toolkit.specs}["grep"]
    assert "runs from one passage into the next" in description and "not in the data" not in description
    table = {spec.name: spec.description for spec in claims.as_tools().specs}["grep"]
    assert "No match means the string is not in the data." in table


def test_error_messages_do_not_echo_long_input_and_odd_tool_names_are_unknown_tools(tmp_path):
    data = pd.DataFrame({f"column_{'x' * 900}_{number}": ["value"] for number in range(6)})
    toolkit = _engine(tmp_path, data).as_tools(max_result_tokens=MIN_RESULT_TOKENS)

    unknown_field = toolkit.call("grep", {"pattern": "value", "field": "z" * 50_000})
    odd_name = toolkit.call(["grep"], {"pattern": "value"})

    assert unknown_field["error"]["type"] == "invalid_arguments"
    assert estimate_tokens(json.dumps(unknown_field)) < 400
    assert odd_name["error"]["type"] == "unknown_tool"
