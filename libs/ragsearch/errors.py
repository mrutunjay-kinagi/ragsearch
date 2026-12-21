"""
Shared ragsearch error hierarchy.
"""

from __future__ import annotations


class RagSearchError(Exception):
    """Base error for ragsearch failures."""

    def __init__(self, message: str, cause: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.cause = cause


class NoDataFoundError(RagSearchError):
    """Raised when an operation requires data but none is available."""


class ParsingError(RagSearchError):
    """Base error for parser failures."""


class UnsupportedFileTypeError(ParsingError):
    """Raised when no parser supports a file type."""


class ParserUnavailableError(ParsingError):
    """Raised when an optional parser backend is unavailable."""


class ParseTimeoutError(ParsingError):
    """Raised when parsing exceeds the configured timeout."""


class ParseCorruptError(ParsingError):
    """Raised when parser output or input data is invalid."""


class EmbeddingProbeError(RagSearchError, RuntimeError):
    """Raised when setup() cannot determine the embedding dimension from a probe embedding.

    Subclasses RuntimeError so existing ``except RuntimeError`` handlers around setup() still catch it.
    """


class MissingOptionalDependencyError(RagSearchError, ImportError):
    """Raised when a feature needs an optional extra that is not installed (e.g. ragsearch[chromadb])."""


class LLMNotConfiguredError(RagSearchError):
    """Raised when answer() is called on a retrieval-only engine (built with llm_provider=None)."""


class EmbeddingsNotConfiguredError(RagSearchError):
    """Raised when semantic or hybrid search is asked of an embedding-free engine.

    The engine was built with ``embedding_provider=None`` (keyword and grep only, #182), so it has
    no embedding model and no vector index. Keyword search, grep, get_record and describe_index
    still work; the message says how to enable embeddings.
    """


def embeddings_not_configured_message(mode: str | None = None) -> str:
    """The shared wording for an embedding-free engine asked to search by meaning (#182)."""
    asked = f"mode={mode!r} search" if mode else "Semantic and hybrid search"
    return (
        f"{asked} is not available: this engine is embedding-free (it was built with "
        "embedding_provider=None), so it has no embedding model and no vector index. "
        "Keyword search (mode='keyword') and grep still work. To search by meaning, rebuild the "
        "engine with an embedding provider, for example setup(path, llm_provider=None, "
        "embedding_provider='sentence_transformers') for local embeddings with no API key, or "
        "embedding_provider='cohere' with embedding_api_key for a hosted provider."
    )


class ModelNotFoundError(RagSearchError):
    """Raised when a provider rejects the configured model name as unknown or retired."""


def is_model_not_found_error(exc: Exception) -> bool:
    """Return True when a provider SDK error reports an unknown or removed model.

    Cohere reports both cases as HTTP 404 with a body message such as
    "model 'large' not found" or "model 'command-r' was removed".
    """
    if getattr(exc, "status_code", None) != 404:
        return False
    body = getattr(exc, "body", None)
    message = body.get("message", "") if isinstance(body, dict) else str(exc)
    return "model" in str(message).lower()


def provider_error_message(exc: Exception) -> str:
    """Extract the human-readable message from a provider SDK error."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and body.get("message"):
        return str(body["message"])
    return str(exc)
