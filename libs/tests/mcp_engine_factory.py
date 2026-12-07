"""
Offline engine factory for the MCP server tests: ``--engine-factory libs.tests.mcp_engine_factory.build_engine``.

It imports the package as ``ragsearch`` (not ``libs.ragsearch``) because the server subprocess does.
"""

import tempfile

import pandas as pd

from libs.tests.fakes import KeywordEmbeddingModel

KEYWORDS = ["water", "pipe", "windshield", "glass"]


def build_engine():
    from ragsearch.engine import RagSearchEngine
    from ragsearch.vector_db import VectorDB

    data = pd.DataFrame(
        {
            "claim_id": ["CLM-1", "CLM-2"],
            "description": ["Burst water pipe flooded the kitchen.", "Windshield glass cracked by debris."],
        }
    )
    return RagSearchEngine(
        data=data,
        embedding_model=KeywordEmbeddingModel(KEYWORDS),
        llm_client=None,
        vector_db=VectorDB(embedding_dim=len(KEYWORDS) + 1),
        save_dir=tempfile.mkdtemp(),
        file_name="claims.csv",
    )
