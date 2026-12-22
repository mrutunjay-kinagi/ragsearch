"""
Tests for the agent toolkit (ragsearch.tools, #139): tool definitions, JSON-safe results,
structured errors, per-call and per-session budgets, and usage tracking.
"""

import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens
from libs.ragsearch.tools import MIN_RESULT_TOKENS, RagSearchToolkit, json_safe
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
            "claim_id": ["CLM-1", "CLM-2", "CLM-3"],
            "description": [
                "Burst pipe caused water damage in the kitchen; water everywhere.",
                "Windshield cracked by road debris.",
                "Kitchen fire damaged the stove.",
            ],
            "amount": np.array([1200, 300, 4500], dtype=np.int64),
            "paid": [True, False, True],
            "adjuster": ["Ana", None, "Raj"],
            "score": [0.5, float("nan"), 2.0],
            "filed": pd.to_datetime(["2026-01-05", "2026-02-10", None]),
        }
    )
    return _engine(tmp_path, data)


@pytest.fixture
def letter(tmp_path):
    words = (
        ["intro"] * 40
        + ["water"] * 40
        + ["windshield"] * 40
        + ["fire"] * 40
    )
    data = pd.DataFrame(
        [
            {"text": " ".join(words), "metadata": {"title": "Claim letter"}, "source_path": "/docs/letter.txt",
             "parser_name": "fallback/plain_text"},
            {"text": "theft " * 30, "metadata": {}, "source_path": "/docs/other.txt",
             "parser_name": "fallback/plain_text"},
        ]
    )
    return _engine(
        tmp_path,
        data,
        file_name="letter.txt",
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=40, overlap_words=0),
    )


# --- Definitions ------------------------------------------------------------------------------------


def test_as_tools_returns_a_toolkit_with_search_record_and_describe_tools(claims):
    toolkit = claims.as_tools()

    assert isinstance(toolkit, RagSearchToolkit)
    assert [spec.name for spec in toolkit.specs] == ["search", "get_record", "describe_index", "grep"]


def test_anthropic_and_openai_definitions_share_names_descriptions_and_schemas(claims):
    toolkit = claims.as_tools()

    anthropic = toolkit.anthropic_tools()
    openai = toolkit.openai_tools()

    assert [set(tool) for tool in anthropic] == [{"name", "description", "input_schema"}] * 4
    for spec, a_tool, o_tool in zip(toolkit.specs, anthropic, openai):
        assert a_tool == {"name": spec.name, "description": spec.description, "input_schema": spec.input_schema}
        assert o_tool == {
            "type": "function",
            "function": {"name": spec.name, "description": spec.description, "parameters": spec.input_schema},
        }
        assert spec.input_schema["type"] == "object"
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec.name)
    json.dumps(anthropic), json.dumps(openai)


def test_definitions_are_copies_the_caller_can_edit(claims):
    toolkit = claims.as_tools()

    toolkit.anthropic_tools()[0]["input_schema"]["properties"].clear()

    assert "query" in toolkit.anthropic_tools()[0]["input_schema"]["properties"]


def test_descriptions_say_what_the_data_is(claims, letter):
    table = claims.as_tools().specs[0].description
    document = letter.as_tools().specs[0].description
    custom = claims.as_tools(corpus_description="insurance claims filed in 2026").specs[0].description

    assert "the table 'claims.csv' (3 rows; columns: claim_id, description" in table
    # The letter fixture holds two source files, so it is described as two documents (ADR-0016).
    assert f"the 2 documents in 'letter.txt' ({len(letter.index_data)} passages)" in document
    assert "insurance claims filed in 2026" in custom and "claims.csv" not in custom


def test_name_prefix_is_applied_and_validated(claims):
    toolkit = claims.as_tools(name_prefix="claims_")

    assert [spec.name for spec in toolkit.specs] == [
        "claims_search", "claims_get_record", "claims_describe_index", "claims_grep",
    ]
    assert "claims_get_record" in toolkit.specs[0].description
    assert "results" in toolkit.call("claims_search", {"query": "water"})
    with pytest.raises(ValueError, match="not valid"):
        claims.as_tools(name_prefix="my claims.")


def test_answer_tool_is_opt_in(claims):
    assert "answer" not in [spec.name for spec in claims.as_tools().specs]
    assert "answer" in [spec.name for spec in claims.as_tools(include_answer=True).specs]


def test_engine_without_a_vector_index_is_rejected(tmp_path):
    data = pd.DataFrame({"description": ["water damage"]})
    engine = RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=CannedLLMClient(),
        vector_db=None,
        save_dir=str(tmp_path / "embeddings"),
    )

    with pytest.raises(ValueError, match="no vector index"):
        engine.as_tools()


@pytest.mark.parametrize(
    "options",
    [
        {"max_result_tokens": MIN_RESULT_TOKENS - 1},
        {"max_result_tokens": True},
        {"max_top_k": 0},
        {"max_calls": 0},
        {"max_total_result_tokens": -5},
        {"max_call_log": -1},
    ],
)
def test_invalid_options_are_rejected(claims, options):
    with pytest.raises(ValueError):
        claims.as_tools(**options)


# --- Results ----------------------------------------------------------------------------------------


def test_search_on_a_table_returns_json_safe_rows_best_first(claims):
    toolkit = claims.as_tools()

    result = toolkit.call("search", {"query": "water damage", "top_k": 2})

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    first = result["results"][0]
    assert first["record_id"] == 0
    assert first["fields"]["claim_id"] == "CLM-1"
    assert first["fields"]["amount"] == 1200 and isinstance(first["fields"]["amount"], int)
    assert first["fields"]["paid"] is True
    assert first["fields"]["filed"] == "2026-01-05T00:00:00"
    assert "combined_text" not in first["fields"] and "text" not in first
    assert len(result["results"]) == 2
    assert result["results"][0]["score"] >= result["results"][1]["score"]


def test_missing_values_become_null(claims):
    toolkit = claims.as_tools()

    second = toolkit.call("get_record", {"record_id": 1})["fields"]
    third = toolkit.call("get_record", {"record_id": 2})["fields"]

    assert second["adjuster"] is None and second["score"] is None
    assert third["filed"] is None


def test_json_safe_handles_numpy_pandas_and_nested_values():
    value = {
        "i": np.int64(3),
        "f": np.float32(0.5),
        "nan": float("nan"),
        "inf": float("inf"),
        "na": pd.NA,
        "nat": pd.NaT,
        "array": np.array([1, 2]),
        "nested": {"when": pd.Timestamp("2026-03-01"), "items": (1, {"x": np.bool_(True)})},
        "other": object,
    }

    safe = json_safe(value)

    assert safe["i"] == 3 and safe["f"] == 0.5
    assert safe["nan"] is None and safe["inf"] is None and safe["na"] is None and safe["nat"] is None
    assert safe["array"] == [1, 2]
    assert safe["nested"] == {"when": "2026-03-01T00:00:00", "items": [1, {"x": True}]}
    assert isinstance(safe["other"], str)
    json.dumps(safe, allow_nan=False)


def test_search_on_a_document_returns_passages_with_source(letter):
    toolkit = letter.as_tools()

    result = toolkit.call("search", {"query": "windshield", "top_k": 1})

    passage = result["results"][0]
    assert passage["record_id"] == 2 and passage["chunk_index"] == 2
    assert passage["text"].startswith("windshield windshield")
    assert passage["source"] == "letter.txt"
    assert list(passage)[:2] == ["record_id", "score"]
    assert passage["metadata"] == {"title": "Claim letter"}
    assert "fields" not in passage


def test_source_is_the_file_name_unless_full_paths_are_requested(tmp_path):
    data = pd.DataFrame(
        [
            {"text": "water damage", "metadata": {}, "source_path": "/home/ana/private/claims/letter.txt",
             "parser_name": "fallback"},
            {"text": "fire damage", "metadata": {}, "source_path": "C:\\Users\\ana\\claims\\fire.txt",
             "parser_name": "fallback"},
        ]
    )
    engine = _engine(tmp_path, data, file_name="letter.txt")

    short = engine.as_tools()
    full = engine.as_tools(full_source_paths=True)

    assert short.call("get_record", {"record_id": 0})["source"] == "letter.txt"
    assert short.call("get_record", {"record_id": 1})["source"] == "fire.txt"
    assert "/home/ana" not in short.call_json("search", {"query": "water"})
    assert full.call("get_record", {"record_id": 0})["source"] == "/home/ana/private/claims/letter.txt"


def test_get_record_links_neighbouring_passages_of_the_same_document(letter):
    toolkit = letter.as_tools()

    # The first document's passages are records 0..last_of_first; the second document follows.
    last_of_first = int((letter.index_data["source_record_id"] == 0).sum()) - 1
    assert last_of_first >= 3 and len(letter.index_data) == last_of_first + 2

    first = toolkit.call("get_record", {"record_id": 0})
    middle = toolkit.call("get_record", {"record_id": 2})
    last = toolkit.call("get_record", {"record_id": last_of_first})
    other_document = toolkit.call("get_record", {"record_id": last_of_first + 1})

    assert "prev_record_id" not in first and first["next_record_id"] == 1
    assert (middle["prev_record_id"], middle["next_record_id"]) == (1, 3)
    assert last["prev_record_id"] == last_of_first - 1 and "next_record_id" not in last
    assert "prev_record_id" not in other_document and "next_record_id" not in other_document


def test_table_rows_have_no_neighbours(claims):
    record = claims.as_tools().call("get_record", {"record_id": 1})

    assert "prev_record_id" not in record and "next_record_id" not in record


def test_describe_index_for_a_table_and_a_document(claims, letter):
    table = claims.as_tools().call("describe_index")
    document = letter.as_tools().call("describe_index", {})

    assert table["source"] == "claims.csv" and table["kind"] == "table" and table["records"] == 3
    assert table["columns"] == [
        {"name": "claim_id", "type": "string"},
        {"name": "description", "type": "string"},
        {"name": "amount", "type": "integer"},
        {"name": "paid", "type": "boolean"},
        {"name": "adjuster", "type": "string"},
        {"name": "score", "type": "number"},
        {"name": "filed", "type": "datetime"},
    ]
    assert table["tools"] == ["search", "get_record", "describe_index", "grep"]
    assert document["kind"] == "document" and document["documents"] == 2
    assert document["records"] == len(letter.index_data)
    assert document["record_ids"] == f"0 to {len(letter.index_data) - 1}"
    assert "FixedWordChunkingStrategy" in document["chunking"]
    assert "columns" not in document


def test_top_k_above_the_maximum_is_reduced(claims):
    toolkit = claims.as_tools(max_top_k=2)

    result = toolkit.call("search", {"query": "water", "top_k": 50})

    assert len(result["results"]) == 2
    assert toolkit.specs[0].input_schema["properties"]["top_k"]["maximum"] == 2


def test_answer_tool_returns_the_answer_with_compact_citations(claims):
    toolkit = claims.as_tools(include_answer=True)

    result = toolkit.call("answer", {"query": "What caused the water damage?", "top_k": 2})

    assert result["answer"] == "The pipe burst [1]."
    assert [citation["n"] for citation in result["citations"]] == [1, 2]
    assert result["citations"][0]["record_id"] == 0
    assert "results" not in result and "context" not in result


# --- Arguments and errors ---------------------------------------------------------------------------


def test_arguments_may_be_a_json_string_and_numbers_may_be_strings(claims):
    toolkit = claims.as_tools()

    from_string = toolkit.call("search", '{"query": "water", "top_k": "1"}')
    from_float = toolkit.call("search", {"query": "water", "top_k": 1.0})

    assert len(from_string["results"]) == 1 and len(from_float["results"]) == 1


@pytest.mark.parametrize(
    "name, arguments, error_type, fragment",
    [
        ("lookup", {"query": "water"}, "unknown_tool", "Available tools: search, get_record, describe_index, grep"),
        ("search", {}, "invalid_arguments", "Missing required argument 'query'"),
        ("search", {"query": "   "}, "invalid_arguments", "'query' must be a non-empty string"),
        ("search", {"query": "water", "limit": 3}, "invalid_arguments", "Unknown argument(s): limit"),
        ("search", {"query": "water", "top_k": "many"}, "invalid_arguments", "'top_k' must be an integer"),
        ("search", {"query": "water", "top_k": True}, "invalid_arguments", "'top_k' must be an integer"),
        ("search", {"query": "water", "top_k": 0}, "invalid_arguments", "'top_k' must be at least 1"),
        ("search", "{not json", "invalid_arguments", "not valid JSON"),
        ("search", ["water"], "invalid_arguments", "must be a JSON object"),
        ("get_record", {"record_id": 99}, "not_found", "There is no record 99"),
        ("get_record", {"record_id": -1}, "invalid_arguments", "'record_id' must be at least 0"),
        ("get_record", {"record_id": 0, "field": "amount"}, "invalid_arguments", "no text value named 'amount'"),
        ("get_record", {"record_id": 0, "field": "claim_id", "offset": 500}, "invalid_arguments", "past the end"),
    ],
)
def test_failures_come_back_as_structured_errors(claims, name, arguments, error_type, fragment):
    toolkit = claims.as_tools()

    result = toolkit.call(name, arguments)

    assert set(result) == {"error"}
    assert result["error"]["type"] == error_type
    assert fragment in result["error"]["message"] + " " + result["error"].get("hint", "")


def test_not_found_hint_gives_the_valid_id_range(claims):
    error = claims.as_tools().call("get_record", {"record_id": 3})["error"]

    assert "ids 0 to 2" in error["hint"]


def test_provider_failure_is_reported_not_raised(claims):
    toolkit = claims.as_tools()

    def broken_embed(texts):
        raise ConnectionError("embedding service unreachable")

    claims.embedding_model.embed = broken_embed

    result = toolkit.call("search", {"query": "water"})

    assert result["error"]["type"] == "tool_failed"
    assert "ConnectionError: embedding service unreachable" in result["error"]["message"]
    assert toolkit.usage["errors"] == 1


def test_call_json_returns_the_same_result_as_a_json_string(claims):
    toolkit = claims.as_tools()

    text = toolkit.call_json("get_record", {"record_id": 0})

    assert json.loads(text) == toolkit.call("get_record", {"record_id": 0})


# --- Tool-loop helpers ------------------------------------------------------------------------------


def test_anthropic_tool_results_runs_tool_use_blocks_from_sdk_objects_or_dicts(claims):
    toolkit = claims.as_tools()
    content = [
        SimpleNamespace(type="text", text="Let me look that up."),
        SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"query": "water", "top_k": 1}),
        {"type": "tool_use", "id": "toolu_2", "name": "get_record", "input": {"record_id": 99}},
        {"type": "tool_use", "id": "toolu_3", "name": "send_email", "input": {}},  # someone else's tool
    ]

    blocks = toolkit.anthropic_tool_results(content)

    assert [(block["type"], block["tool_use_id"], block["is_error"]) for block in blocks] == [
        ("tool_result", "toolu_1", False),
        ("tool_result", "toolu_2", True),
    ]
    assert json.loads(blocks[0]["content"])["results"][0]["record_id"] == 0
    assert json.loads(blocks[1]["content"])["error"]["type"] == "not_found"
    assert toolkit.usage["calls"] == 2
    assert toolkit.anthropic_tool_results(None) == []


def test_openai_tool_messages_runs_tool_calls_with_json_string_arguments(claims):
    toolkit = claims.as_tools()
    tool_calls = [
        SimpleNamespace(id="call_1", function=SimpleNamespace(name="search", arguments='{"query": "fire", "top_k": 1}')),
        {"id": "call_2", "function": {"name": "describe_index", "arguments": ""}},
        {"id": "call_3", "function": {"name": "send_email", "arguments": "{}"}},
    ]

    messages = toolkit.openai_tool_messages(tool_calls)

    assert [(message["role"], message["tool_call_id"]) for message in messages] == [("tool", "call_1"), ("tool", "call_2")]
    assert json.loads(messages[0]["content"])["results"][0]["fields"]["claim_id"] == "CLM-3"
    assert json.loads(messages[1]["content"])["kind"] == "table"
    assert toolkit.openai_tool_messages(None) == []


def test_has_tool(claims):
    toolkit = claims.as_tools(name_prefix="claims_")

    assert toolkit.has_tool("claims_search") and not toolkit.has_tool("search")


# --- Budgets ----------------------------------------------------------------------------------------


def _long_table(tmp_path, rows=6, words=400):
    data = pd.DataFrame(
        {
            "claim_id": [f"CLM-{number}" for number in range(rows)],
            "description": [" ".join([f"water{number}"] * words) for number in range(rows)],
        }
    )
    return _engine(tmp_path, data)


def test_a_search_result_never_exceeds_the_per_call_budget(tmp_path):
    toolkit = _long_table(tmp_path).as_tools(max_result_tokens=1000)

    text = toolkit.call_json("search", {"query": "water", "top_k": 6})
    result = json.loads(text)

    assert estimate_tokens(text) <= 1000
    assert 1 <= len(result["results"]) < 6
    assert result["omitted"] == 6 - len(result["results"])
    assert "narrower query" in result["hint"]
    assert all("truncated" not in item for item in result["results"])


def test_an_oversized_best_match_is_cut_and_can_be_paged_in_full(tmp_path):
    engine = _long_table(tmp_path, rows=2, words=3000)
    toolkit = engine.as_tools(max_result_tokens=500)

    text = toolkit.call_json("search", {"query": "water", "top_k": 2})
    result = json.loads(text)

    assert estimate_tokens(text) <= 500
    assert len(result["results"]) == 1 and result["omitted"] == 1
    item = result["results"][0]
    cut = item["truncated"]["description"]
    full = engine.data.iloc[item["record_id"]]["description"]
    assert cut["total_chars"] == len(full) and 0 < cut["returned_chars"] < len(full)
    assert item["fields"]["description"] == full[: cut["returned_chars"]]
    assert item["fields"]["claim_id"].startswith("CLM-")
    assert "get_record(record_id, field=<name>, offset=<returned_chars>)" in result["hint"]

    pieces, offset = [item["fields"]["description"]], cut["returned_chars"]
    while offset is not None:
        page_text = toolkit.call_json(
            "get_record", {"record_id": item["record_id"], "field": "description", "offset": offset}
        )
        page = json.loads(page_text)
        assert estimate_tokens(page_text) <= 500
        assert page["offset"] == offset and page["total_chars"] == len(full)
        pieces.append(page["value"])
        offset = page["next_offset"]
    assert "".join(pieces) == full


def test_get_record_cuts_a_long_passage_and_pages_its_text(tmp_path):
    data = pd.DataFrame(
        [{"text": "water " * 2000, "metadata": {}, "source_path": "/docs/long.txt", "parser_name": "fallback"}]
    )
    engine = _engine(tmp_path, data, file_name="long.txt")
    toolkit = engine.as_tools(max_result_tokens=300)

    text = toolkit.call_json("get_record", {"record_id": 0})
    record = json.loads(text)

    assert estimate_tokens(text) <= 300
    returned = record["truncated"]["text"]["returned_chars"]
    assert record["text"] == ("water " * 2000).strip()[:returned]
    rest = toolkit.call("get_record", {"record_id": 0, "field": "text", "offset": returned})
    assert rest["value"] == ("water " * 2000).strip()[returned:returned + len(rest["value"])]


def test_text_that_needs_json_escaping_still_fits_the_budget(tmp_path):
    data = pd.DataFrame({"description": ['water "quoted"\n\\path\t' * 400]})
    toolkit = _engine(tmp_path, data).as_tools(max_result_tokens=300)

    for name, arguments in [
        ("search", {"query": "water"}),
        ("get_record", {"record_id": 0}),
        ("get_record", {"record_id": 0, "field": "description", "offset": 10}),
    ]:
        assert estimate_tokens(toolkit.call_json(name, arguments)) <= 300, name


def test_answer_tool_fits_the_budget_with_many_citations_or_a_long_answer(tmp_path):
    data = pd.DataFrame({"description": [f"water claim number {number} " * 20 for number in range(20)]})
    engine = _engine(tmp_path, data)
    toolkit = engine.as_tools(include_answer=True, max_result_tokens=MIN_RESULT_TOKENS)

    text = toolkit.call_json("answer", {"query": "water?", "top_k": 20})
    result = json.loads(text)

    assert estimate_tokens(text) <= MIN_RESULT_TOKENS
    assert result["answer"] == "The pipe burst [1]."
    kept = len(result["citations"])
    assert 1 <= kept < 20 and result["citations_omitted"] == 20 - kept
    assert [citation["n"] for citation in result["citations"]] == list(range(1, kept + 1))

    engine.llm_client.answer = "A very long answer. " * 500
    long_text = toolkit.call_json("answer", {"query": "water?", "top_k": 3})
    long_result = json.loads(long_text)

    assert estimate_tokens(long_text) <= MIN_RESULT_TOKENS
    assert long_result["answer_truncated"] is True
    assert long_result["answer"] and ("A very long answer. " * 500).startswith(long_result["answer"])


def test_describe_index_lists_the_columns_that_fit_for_a_very_wide_table(tmp_path):
    data = pd.DataFrame([{f"water_measurement_column_{number}": "water" for number in range(300)}])
    toolkit = _engine(tmp_path, data).as_tools(max_result_tokens=400)

    text = toolkit.call_json("describe_index")
    description = json.loads(text)

    assert estimate_tokens(text) <= 400
    assert 0 < len(description["columns"]) < 300
    assert description["columns_omitted"] == 300 - len(description["columns"])


def test_max_calls_stops_the_session_and_tells_the_model_to_answer(claims):
    toolkit = claims.as_tools(max_calls=2)

    toolkit.call("search", {"query": "water"})
    toolkit.call("search", {})  # a failed call still uses one of the two
    refused = toolkit.call("search", {"query": "fire"})

    assert refused["error"]["type"] == "budget_exhausted"
    assert "answer with the information you already have" in refused["error"]["hint"]
    usage = toolkit.usage
    assert usage["calls"] == 2 and usage["rejected_calls"] == 1 and usage["errors"] == 2
    assert usage["budget"]["calls_remaining"] == 0


def test_max_total_result_tokens_caps_the_session(tmp_path):
    toolkit = _long_table(tmp_path, rows=6, words=300).as_tools(max_result_tokens=600, max_total_result_tokens=1000)

    sizes = []
    for _ in range(4):
        text = toolkit.call_json("search", {"query": "water", "top_k": 6})
        if "budget_exhausted" in text:
            break
        sizes.append(estimate_tokens(text))

    assert 1 <= len(sizes) < 4
    assert sum(sizes) <= 1000
    assert json.loads(text)["error"]["type"] == "budget_exhausted"
    assert toolkit.usage["budget"]["result_tokens_remaining"] < MIN_RESULT_TOKENS


# --- Usage ------------------------------------------------------------------------------------------


def test_usage_and_call_log_match_the_calls_made(claims):
    toolkit = claims.as_tools(include_answer=True)

    search_text = toolkit.call_json("search", {"query": "water damage"})
    toolkit.call("get_record", {"record_id": 99})
    toolkit.call("answer", {"query": "What caused the water damage?"})

    usage = toolkit.usage
    assert usage["calls"] == 3 and usage["errors"] == 1 and usage["rejected_calls"] == 0
    assert usage["embedding_requests"] == 2
    question_tokens = estimate_tokens("What caused the water damage?")
    assert usage["embedding_input_tokens"] == estimate_tokens("water damage") + question_tokens
    assert usage["llm_requests"] == 1
    assert usage["llm_input_tokens"] == estimate_tokens(claims.llm_client.prompts[0])
    assert usage["llm_output_tokens"] == estimate_tokens("The pipe burst [1].")
    assert usage["by_tool"]["search"] == {"calls": 1, "errors": 0, "result_tokens": estimate_tokens(search_text)}
    assert usage["by_tool"]["get_record"]["errors"] == 1
    assert usage["result_tokens"] == sum(tool["result_tokens"] for tool in usage["by_tool"].values())
    assert usage["latency_ms"] > 0

    log = toolkit.call_log
    assert [(entry["tool"], entry["ok"], entry["error_type"]) for entry in log] == [
        ("search", True, ""),
        ("get_record", False, "not_found"),
        ("answer", True, ""),
    ]
    assert log[0]["arguments"] == {"query": "water damage"}
    assert log[0]["result_tokens"] == estimate_tokens(search_text)


def test_each_call_emits_an_observability_event_without_arguments(claims):
    toolkit = claims.as_tools()

    toolkit.call("search", {"query": "water"})

    event = [event for event in claims.observability_events if event["stage"] == "tool"][-1]
    assert event["event"] == "tool_call_completed"
    assert event["payload"]["tool"] == "search" and event["payload"]["ok"] is True
    assert event["payload"]["result_tokens"] > 0
    assert "arguments" not in event["payload"]


def test_reset_usage_starts_a_new_session(claims):
    toolkit = claims.as_tools(max_calls=1)
    toolkit.call("search", {"query": "water"})
    assert toolkit.call("search", {"query": "water"})["error"]["type"] == "budget_exhausted"

    toolkit.reset_usage()

    assert toolkit.usage["calls"] == 0 and toolkit.call_log == []
    assert "results" in toolkit.call("search", {"query": "water"})


def test_call_log_keeps_only_the_most_recent_calls(claims):
    toolkit = claims.as_tools(max_call_log=2)

    for record_id in (0, 1, 2):
        toolkit.call("get_record", {"record_id": record_id})

    assert [entry["arguments"]["record_id"] for entry in toolkit.call_log] == [1, 2]
    assert toolkit.usage["calls"] == 3


def test_estimated_cost_uses_the_supplied_prices(claims):
    toolkit = claims.as_tools(include_answer=True)
    toolkit.call("answer", {"query": "What caused the water damage?"})
    usage = toolkit.usage

    cost = toolkit.estimated_cost(
        embedding_per_million=1.0, llm_input_per_million=2.0, llm_output_per_million=4.0, agent_input_per_million=10.0
    )

    assert cost["embedding"] == pytest.approx(usage["embedding_input_tokens"] * 1.0 / 1e6)
    assert cost["llm_input"] == pytest.approx(usage["llm_input_tokens"] * 2.0 / 1e6)
    assert cost["llm_output"] == pytest.approx(usage["llm_output_tokens"] * 4.0 / 1e6)
    assert cost["agent_input"] == pytest.approx(usage["result_tokens"] * 10.0 / 1e6)
    assert cost["total"] == pytest.approx(sum(value for key, value in cost.items() if key != "total"))
    assert toolkit.estimated_cost()["total"] == 0.0
