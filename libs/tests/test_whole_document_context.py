"""
Whole-document context in answer() (#120).

When a chunked result's source document fits the remaining context budget,
answer() sends the whole document instead of the matched chunk only, so a
named party outside the top chunk is still in front of the model. A document
that does not fit falls back to the chunk, exactly as before. Everything runs
offline with the keyword-count fake embedding model.
"""

import pandas as pd
import pytest

from libs.ragsearch.chunking import FixedWordChunkingStrategy
from libs.ragsearch.engine import RagSearchEngine, estimate_tokens
from libs.ragsearch.vector_db import VectorDB
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

KEYWORDS = ["harbour", "bollard", "mooring", "committee", "authentication", "contract", "signed"]

# Brooks and Crooks style case: the question matches the harbour passage, but
# the named party who signed sits in a later passage of the same document.
DOCUMENT = (
    "The harbour inspection found a cracked mooring bollard on pier seven. "
    "The committee reviewed the harbour maintenance budget for the quarter. "
    "Repairs to the mooring bollard were approved by the harbour master. "
    "The repair contract was signed by Eleanor Brooks on behalf of the port authority. "
    "A copy was countersigned by Thomas Crooks, the harbour solicitor."
)
OTHER = "The committee reviewed authentication records and access control policy."


def _engine(tmp_path, documents, keywords=KEYWORDS, **options):
    data = pd.DataFrame(
        [
            {
                "text": text,
                "source_path": f"/docs/doc{index}.txt",
                "parser_name": "fallback/plain_text",
            }
            for index, text in enumerate(documents)
        ]
    )
    llm = CannedLLMClient("Answer [1].")
    engine = RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(keywords),
        llm_client=llm,
        vector_db=VectorDB(embedding_dim=len(keywords) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="docs.txt",
        chunking_strategy=FixedWordChunkingStrategy(words_per_chunk=12, overlap_words=2),
        text_columns=["text"],
        **options,
    )
    return engine, llm


def test_whole_document_includes_named_party_outside_the_top_chunk(tmp_path):
    engine, llm = _engine(tmp_path, [DOCUMENT, OTHER])

    payload = engine.answer("cracked mooring bollard harbour", top_k=1)

    top_chunk = payload["results"][0]["metadata"]["combined_text"]
    assert "Brooks" not in top_chunk, "the named party must sit outside the matched chunk"
    assert "Eleanor Brooks" in payload["context"]
    assert "Thomas Crooks" in payload["context"]
    assert "Eleanor Brooks" in llm.prompts[-1]
    assert "scope: full document" in payload["context"]
    assert payload["context_whole_documents"] == 1
    assert payload["whole_document_context"] is True
    assert payload["context_truncated"] is False
    # The citation still identifies the matched chunk of that document.
    assert payload["citations"] == [payload["results"][0]["citation"]]
    assert payload["context_tokens_estimate"] == estimate_tokens(payload["context"])


def test_chunk_only_context_misses_the_named_party_when_opted_out(tmp_path):
    engine, llm = _engine(tmp_path, [DOCUMENT, OTHER])

    payload = engine.answer(
        "cracked mooring bollard harbour", top_k=1, whole_document_context=False
    )

    assert "Brooks" not in payload["context"]
    assert "Brooks" not in llm.prompts[-1]
    assert payload["context_whole_documents"] == 0
    assert payload["whole_document_context"] is False


def test_engine_level_opt_out_and_per_call_override(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER], whole_document_context=False)

    assert "Brooks" not in engine.answer("cracked mooring bollard harbour", top_k=1)["context"]
    payload = engine.answer(
        "cracked mooring bollard harbour", top_k=1, whole_document_context=True
    )
    assert "Eleanor Brooks" in payload["context"]


def test_document_that_does_not_fit_falls_back_to_the_chunk(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER])

    # A budget the chunk fits but the whole document does not.
    payload = engine.answer("cracked mooring bollard harbour", top_k=1, max_context_tokens=60)

    assert "Brooks" not in payload["context"]
    assert "mooring bollard" in payload["context"]
    assert payload["context_whole_documents"] == 0
    assert payload["context_tokens_estimate"] <= 60
    assert payload["context_truncated"] is False


def test_budget_cap_still_holds_when_whole_document_is_sent(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER])

    payload = engine.answer("cracked mooring bollard harbour", top_k=5, max_context_tokens=200)

    assert payload["context_tokens_estimate"] <= 200
    assert estimate_tokens(payload["context"]) <= 200
    if payload["context_whole_documents"]:
        assert "Eleanor Brooks" in payload["context"]


def test_chunks_of_one_document_expand_only_once(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER])

    payload = engine.answer("harbour mooring bollard committee contract", top_k=5)

    assert payload["context"].count("Eleanor Brooks") == 1
    assert payload["context"].count("scope: full document") == payload["context_whole_documents"]
    # Blocks sent can be fewer than results when chunks share one document.
    assert payload["context_sources"] == len(payload["citations"])
    assert payload["context_sources"] <= len(payload["results"])
    for number in range(1, payload["context_sources"] + 1):
        assert f"[{number}]" in payload["context"]
    assert f"[{payload['context_sources'] + 1}]" not in payload["context"]


def test_no_budget_cap_sends_whole_documents_deduped(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER], max_context_tokens=None)

    payload = engine.answer("harbour mooring bollard", top_k=5)

    assert payload["context"].count("Eleanor Brooks") == 1
    assert payload["context_truncated"] is False
    assert payload["context_whole_documents"] >= 1


def test_unchunked_table_rows_are_unchanged(tmp_path):
    data = pd.DataFrame(
        {
            "claim_id": ["CLM-1", "CLM-2"],
            "description": ["harbour bollard damage", "committee authentication review"],
        }
    )
    engine = RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=CannedLLMClient("Answer [1]."),
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=str(tmp_path / "embeddings"),
        file_name="claims.csv",
    )

    payload = engine.answer("harbour bollard", top_k=1)

    assert payload["context_whole_documents"] == 0
    assert "scope: full document" not in payload["context"]
    assert "CLM-1" in payload["context"]


def test_invalid_whole_document_context_is_rejected(tmp_path):
    engine, _llm = _engine(tmp_path, [DOCUMENT, OTHER])

    with pytest.raises(ValueError, match="whole_document_context must be a bool"):
        engine.answer("harbour", top_k=1, whole_document_context="yes")
    with pytest.raises(ValueError, match="whole_document_context must be a bool"):
        _engine(tmp_path / "other", [DOCUMENT], whole_document_context=1)
