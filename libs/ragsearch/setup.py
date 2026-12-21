"""
This module contains the setup function for the RAG search engine.

Supports both FAISS and ChromaDB as vector database backends.

Example usage (FAISS, default):
    from ragsearch import setup
    engine = setup(data_path, llm_api_key)

Example usage (embedding-free, keyword and grep only, no key and no model):
    engine = setup(data_path, llm_provider=None, embedding_provider=None)

Example usage (ChromaDB):
    engine = setup(
        data_path,
        llm_api_key,
        use_chromadb=True,
        chromadb_sqlite_path="chroma_data",
        chromadb_collection_name="your_collection_name"
    )

The returned RagSearchEngine instance will use the selected backend for queries.
In ChromaDB mode the named collection is replaced with a fresh index of
data_path on every setup() call; see ChromaVectorDB in vector_db.py.
"""
import os
import logging
import re
import warnings
from pathlib import Path
from time import perf_counter
from typing import Optional
import pandas as pd
from .lexical import validate_search_mode
# The Cohere SDK is imported lazily, when a Cohere client is first built, so an embedding-free
# setup (#182) loads no provider SDK. Tests replace this name with a fake client class.
_COHERE_CLIENT_UNSET = object()
CohereClient = _COHERE_CLIENT_UNSET  # type: ignore[assignment]
from .errors import (
    EmbeddingProbeError,
    EmbeddingsNotConfiguredError,
    ModelNotFoundError,
    NoDataFoundError,
    ParsingError,
    RagSearchError,
    embeddings_not_configured_message,
    provider_error_message,
)
from .embedding_models import create_embedding_model, infer_embedding_dimension
from .llm_clients import create_llm_client
from .parsers import FallbackParser, LiteParseAdapter, get_parser
from .chunking import ChunkingStrategy, default_unstructured_chunking_strategy
from .reranking import Reranker
from .vector_db import ChromaVectorDB, VectorDB, import_chromadb
from .engine import DEFAULT_MAX_CONTEXT_TOKENS, RagSearchEngine


# File types loaded directly via pandas (no parser dispatch needed)
STRUCTURED_EXTENSIONS = {".csv", ".json", ".parquet", ".pq"}
SUPPORTED_EMBEDDING_PROVIDERS = {"cohere", "openai", "ollama", "sentence_transformers"}
SUPPORTED_LLM_PROVIDERS = {"cohere", "openai", "ollama"}
# Providers that do not authenticate with an API key.
KEYLESS_PROVIDERS = {"ollama", "sentence_transformers"}
logger = logging.getLogger(__name__)


def _normalize_provider_name(provider: str) -> str:
    return provider.strip().lower().replace("-", "_")


def _validate_provider(provider: str, supported: set[str], kind: str) -> str:
    normalized = _normalize_provider_name(provider)
    if normalized not in supported:
        raise ValueError(
            f"Unsupported {kind} provider: {provider}. Supported providers: {', '.join(sorted(supported))}."
        )
    return normalized


def _resolve_embedding_api_key(
    embedding_provider: str,
    llm_provider: Optional[str],
    embedding_api_key: Optional[str],
    llm_api_key: Optional[str],
) -> Optional[str]:
    """Pick the embedding provider's API key without sending one provider's key to another.

    llm_api_key is only reused for embeddings when both providers are the same. ``llm_provider`` is
    None for a retrieval-only engine.
    """
    if embedding_api_key:
        return embedding_api_key
    if embedding_provider in KEYLESS_PROVIDERS:
        return None
    if embedding_provider == llm_provider:
        return llm_api_key
    if llm_provider is None or (llm_provider in KEYLESS_PROVIDERS and not llm_api_key):
        raise ValueError(
            f"embedding_provider '{embedding_provider}' needs an API key: pass embedding_api_key with your "
            f"{embedding_provider} API key."
        )
    if llm_provider in KEYLESS_PROVIDERS:
        # The LLM provider ignores llm_api_key, so it can only have been meant for embeddings.
        warnings.warn(
            f"Using llm_api_key for the '{embedding_provider}' embedding provider because llm_provider "
            f"'{llm_provider}' needs no key. Pass embedding_api_key instead; this fallback will be removed "
            "in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )
        return llm_api_key
    raise ValueError(
        f"embedding_provider '{embedding_provider}' differs from llm_provider '{llm_provider}', so "
        f"llm_api_key (your {llm_provider} key) is not sent to {embedding_provider}. "
        f"Pass embedding_api_key with your {embedding_provider} API key."
    )


def build_vector_backend(*, embedding_dim: int, use_chromadb: bool = False,
                         chromadb_sqlite_path: str = None,
                         chromadb_collection_name: str = None):
    """Build the vector backend setup() selected: FAISS by default, ChromaDB on request."""
    if use_chromadb:
        return ChromaVectorDB(
            sqlite_path=chromadb_sqlite_path,
            collection_name=chromadb_collection_name,
            embedding_dim=embedding_dim,
        )
    return VectorDB(embedding_dim=embedding_dim)


def _load_structured_data(data_path: Path) -> pd.DataFrame:
    if data_path.suffix == '.csv':
        return pd.read_csv(data_path)
    if data_path.suffix == '.json':
        return pd.read_json(data_path)
    if data_path.suffix in ['.parquet', '.pq']:
        return pd.read_parquet(data_path)
    raise ValueError(f"Unsupported file type: {data_path.suffix}")


def _parser_label(parser) -> str:
    if isinstance(parser, LiteParseAdapter):
        return "liteparse"
    if isinstance(parser, FallbackParser):
        return "fallback"
    return parser.__class__.__name__.lower()


# Control characters that parsers can leave in extracted text (pypdf emits NULs for some PDFs).
_LINE_BREAK_CONTROLS = re.compile(r"[\x0b\x0c]")
_OTHER_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")


def _clean_parsed_text(text: str) -> str:
    """Remove control characters from parsed text, keeping tabs, newlines and carriage returns.

    Vertical tabs and form feeds separate lines or pages, so they become newlines.
    """
    return _OTHER_CONTROLS.sub("", _LINE_BREAK_CONTROLS.sub("\n", text))


def _no_data_message(data_path: Path) -> str:
    """Why a parsed file gave no text, with what to do about it where that is known."""
    message = f"No data found in parsed input file: {data_path}"
    if Path(data_path).suffix.lower() == ".pdf":
        message += (
            ". The PDF has no extractable text. If it is a scan or photos of pages, it has no text layer, and "
            "ragsearch does no OCR: run OCR on it first (for example `ocrmypdf scan.pdf scan-ocr.pdf`) and "
            "index the result."
        )
    return message


def _load_unstructured_data(data_path: Path, diagnostics: Optional[dict] = None) -> pd.DataFrame:
    """
    Load unstructured data (text, PDF, DOCX, etc.) by dispatching to parser via get_parser().
    
    Returns DataFrame with columns: text, metadata, source_path, parser_name.
    - text: str, non-empty after stripping whitespace, with control characters removed
    - metadata: dict, defaults to empty dict if parser returns None
    - source_path: str, normalized to string format
    - parser_name: str, identifies which parser was used
    
    Raises:
        NoDataFoundError: If no parseable content found or all content is empty.
        ValueError: If document structure is invalid (bad text or metadata types).
    
    Integration point: parser contract (see docs/adr/ADR-0002-document-parsing-pipeline.md).
    """
    parser = get_parser(data_path)
    if diagnostics is not None:
        diagnostics["selected_parser"] = _parser_label(parser)
    try:
        documents = list(parser.parse(data_path))
    except ParsingError as exc:
        # If LiteParse fails at runtime, attempt supported fallback parsing.
        if isinstance(parser, LiteParseAdapter):
            fallback = FallbackParser()
            if fallback.supports(data_path):
                logger.warning("LiteParse parsing failed; using fallback parser: %s", exc)
                if diagnostics is not None:
                    diagnostics["status"] = "recovered_with_fallback"
                    diagnostics["failure_reason"] = str(exc)
                    diagnostics["selected_parser"] = _parser_label(fallback)
                try:
                    documents = list(fallback.parse(data_path))
                except ParsingError as fallback_exc:
                    raise exc from fallback_exc
            else:
                raise
        else:
            raise
    if not documents:
        raise NoDataFoundError(_no_data_message(data_path))

    rows = []
    for document in documents:
        # Validate and normalize text
        if not isinstance(document.text, (str, type(None))):
            raise ValueError(f"Invalid document.text type: {type(document.text).__name__}")
        text = _clean_parsed_text(document.text).strip() if isinstance(document.text, str) else ""
        if not text:
            continue
        
        # Validate and normalize metadata (ensure dict)
        if document.metadata is not None and not isinstance(document.metadata, dict):
            raise ValueError(f"Invalid document.metadata type: {type(document.metadata).__name__}")
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        
        # Normalize source_path to string
        source_path = str(document.source_path) if document.source_path else ""
        
        # Ensure parser_name is string
        parser_name = document.parser_name or "unknown"
        
        rows.append({
            "text": text,
            "metadata": metadata,
            "source_path": source_path,
            "parser_name": parser_name,
        })

    if not rows:
        raise NoDataFoundError(_no_data_message(data_path))
    return pd.DataFrame(rows)

def setup(data_path: Path,
          llm_api_key: Optional[str] = None,
          use_chromadb: bool = False,
          chromadb_sqlite_path: str = None,
          chromadb_collection_name: str = None,
          embeddings_dir: Optional[str] = None,
          chunking_strategy: Optional[ChunkingStrategy] = None,
          reranker: Optional[Reranker] = None,
          candidate_k: Optional[int] = None,
          observability_max_events: Optional[int] = 1000,
          embedding_provider: Optional[str] = "cohere",
          embedding_model_name: Optional[str] = None,
          embedding_api_key: Optional[str] = None,
          embedding_base_url: Optional[str] = None,
          llm_provider: Optional[str] = "cohere",
          llm_model_name: Optional[str] = None,
          llm_base_url: Optional[str] = None,
          max_context_tokens: Optional[int] = DEFAULT_MAX_CONTEXT_TOKENS,
          search_mode: Optional[str] = None,
          whole_document_context: bool = True):
    """
    Initializes the RAG search engine from structured or unstructured data.

    Data loading strategy:
    - Structured (CSV, JSON, Parquet): Loaded directly via pandas, bypassing parser.
    - Unstructured (.txt, .pdf, .docx, etc.): Parsed with LiteParse, or the fallback parsers.

    Args:
        data_path (Path): The path to the data file (structured or unstructured).
        llm_api_key (str): API key for the LLM provider (Cohere by default). Required for cohere and
            openai; not needed for ollama or when llm_provider is None.
        use_chromadb (bool): Whether to use ChromaDB instead of FAISS (default: False). Needs the
            optional extra: pip install 'ragsearch[chromadb]'. The data is indexed into the named
            collection with the configured embedding provider, and search(), answer(), the agent
            tools and keyword/hybrid modes work as they do with FAISS.
        chromadb_sqlite_path (str): ChromaDB persistence directory, passed to
            chromadb.PersistentClient(path=...) (required if use_chromadb=True).
        chromadb_collection_name (str): ChromaDB collection name (required if use_chromadb=True).
            The collection is replaced with a fresh index of data_path on every setup() call, so
            do not point it at a collection whose contents you want to keep.
        embeddings_dir (str): Optional directory for local embedding manifest/cache files.
        chunking_strategy: Optional text chunking strategy for retrieval indexing. Defaults to
            overlapping word windows for unstructured files (PDF, DOCX, HTML, text) and to one chunk
            per row for structured files (CSV, JSON, Parquet).
        reranker: Optional result reranker applied after retrieval.
        candidate_k (Optional[int]): How many results the reranker is given per search. Default: ``top_k``
            without a reranker, ``max(4 * top_k, 20)`` with one. Never fewer than ``top_k``.
        observability_max_events (Optional[int]): Maximum in-memory observability events retained by engine.
        embedding_provider (str): Embedding provider identifier (default: "cohere"). Pass None (or
            "none") for an embedding-free engine (#182): no embedding model, no API key, no model
            download and no vector index. The file is indexed for keyword (BM25) search and grep
            only, so search() defaults to mode="keyword", the agent tools and the MCP server work,
            and semantic or hybrid search raises EmbeddingsNotConfiguredError. With an LLM provider
            configured, answer() answers from keyword results; with llm_provider=None as well, the
            setup needs no key at all. To add embeddings later, call setup() again on the same file
            with an embedding provider: nothing was cached, so there is no stale index to clear, and
            record ids are unchanged while the file and chunking are.
        embedding_model_name (str): Optional provider-specific model name.
        embedding_api_key (str): Optional API key for the embedding provider. Defaults to llm_api_key only
            when embedding_provider and llm_provider are the same; required when they differ, unless the
            embedding provider needs no key (ollama, sentence_transformers).
        embedding_base_url (str): Optional base URL for provider endpoints (for OpenAI-compatible or Ollama hosts).
        llm_provider (str): LLM provider identifier (default: "cohere"). Pass None (or "none") for a
            retrieval-only engine with no LLM: search() works, and answer() raises
            LLMNotConfiguredError. No LLM key is needed then; the embedding provider's key, if it
            needs one, goes in embedding_api_key.
        llm_model_name (str): Optional provider-specific chat model name.
        llm_base_url (str): Optional base URL for provider endpoints (for OpenAI-compatible or Ollama hosts).
        max_context_tokens (Optional[int]): Cap on the estimated tokens of the sources answer() sends to
            the LLM (default 3000); None disables the cap.
        search_mode (str): What search() and answer() do when no mode is passed: "semantic",
            "keyword" (BM25 over the indexed text, no embedding request per query) or "hybrid" (both,
            fused into one score). None (default) means "semantic", or "keyword" for an
            embedding-free engine. search(query, mode=...) overrides it per call.
        whole_document_context (bool): When True (default), answer() sends the whole source document
            for a chunked result when it fits the remaining context budget, instead of the matched
            chunk only (#120); a document that does not fit falls back to its chunk. Pass False for
            chunk-only context. answer(whole_document_context=...) overrides it per call.
    Returns:
        RagSearchEngine: The initialized RAG search engine.
    Raises:
        TypeError: If data_path is not a Path object.
        FileNotFoundError: If the data path does not exist.
        NoDataFoundError: If no data found:
            - Structured: Empty file
            - Unstructured: Parser returns no documents or all content is empty
        ValueError: If CSV/JSON/Parquet file format is invalid (structured path only), if llm_api_key
            is missing for a provider that needs it, if the embedding provider needs a key and
            embedding_api_key is missing (providers differ, or there is no LLM), or if embedding-free
            setup is combined with options that need embeddings (use_chromadb, embedding_model_name,
            embedding_api_key, embedding_base_url).
        EmbeddingsNotConfiguredError: If search_mode is "semantic" or "hybrid" with
            embedding_provider=None.
        EmbeddingProbeError: If the embedding dimension cannot be determined from a probe embedding.
        RagSearchError: If unstructured parser fails (UnsupportedFileTypeError, ParsingError, etc.).
        RuntimeError: For other data loading, Cohere client, or vector database errors.
    """
    logger.info("Starting setup of the RAG Search Engine...")
    setup_started = perf_counter()

    # A path given as text (or any os.PathLike) is accepted as well as a Path.
    if isinstance(data_path, (str, os.PathLike)) and not isinstance(data_path, Path):
        data_path = Path(data_path)
    if not isinstance(data_path, Path):
        raise TypeError(f"data_path must be a path (str or pathlib.Path), got {type(data_path).__name__}")
    
    # Validate data path exists
    if not data_path.exists():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    # Fail on a wrong mode before any parsing or provider calls.
    if search_mode is not None:
        validate_search_mode(search_mode)

    # embedding_provider=None (or "none") builds an embedding-free engine (#182), mirroring
    # llm_provider=None. Conflicts fail here, before parsing or any provider call, and are never
    # silently ignored.
    if embedding_provider is not None and not isinstance(embedding_provider, str):
        raise ValueError(
            "embedding_provider must be a provider name ('cohere', 'openai', 'ollama', "
            f"'sentence_transformers') or None for embedding-free setup, got {type(embedding_provider).__name__}."
        )
    embedding_free = embedding_provider is None or _normalize_provider_name(embedding_provider) == "none"
    if embedding_free:
        if search_mode is not None and validate_search_mode(search_mode) != "keyword":
            raise EmbeddingsNotConfiguredError(embeddings_not_configured_message(validate_search_mode(search_mode)))
        conflicting = [
            name
            for name, value in (
                ("embedding_model_name", embedding_model_name),
                ("embedding_api_key", embedding_api_key),
                ("embedding_base_url", embedding_base_url),
            )
            if value
        ]
        if use_chromadb:
            conflicting.append("use_chromadb")
        if conflicting:
            raise ValueError(
                "embedding_provider=None builds an embedding-free engine (keyword and grep only), "
                f"so {', '.join(conflicting)} cannot be used with it. Drop the option, or pass an "
                "embedding provider such as 'cohere' or 'sentence_transformers'."
            )

    if use_chromadb:
        # chromadb is an optional extra (#125); fail before any parsing or provider calls.
        import_chromadb()
        if not chromadb_sqlite_path or not chromadb_collection_name:
            raise ValueError("ChromaDB path and collection name must be provided when use_chromadb is True.")

    ingestion_diagnostics = {
        "source_path": str(data_path),
        "selected_parser": "",
        "status": "success",
        "failure_reason": "",
    }

    # Load data with specific error handling
    try:
        if data_path.suffix in STRUCTURED_EXTENSIONS:
            ingestion_diagnostics["selected_parser"] = "structured/pandas"
            data = _load_structured_data(data_path)
        else:
            data = _load_unstructured_data(data_path, diagnostics=ingestion_diagnostics)
    except RagSearchError:
        # Preserve RagSearchError from parser (NoDataFoundError, ParsingError, etc.)
        raise
    except ValueError as e:
        # ValueError from _load_structured_data or invalid document structure
        raise ValueError(f"Failed to load data: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to load data: {e}") from e

    if data.empty:
        raise NoDataFoundError(f"No data found in input file: {data_path}")

    if chunking_strategy is None and data_path.suffix not in STRUCTURED_EXTENSIONS:
        # One chunk per document would send whole documents to the LLM (#77).
        chunking_strategy = default_unstructured_chunking_strategy()

    # Parsed documents are indexed by their text only: the metadata, source path and parser name
    # columns are bookkeeping and are reported in citations, not embedded (#119).
    text_columns = None if data_path.suffix in STRUCTURED_EXTENSIONS else ["text"]

    # Get file name for logging/engine initialization
    file_name = data_path.name

    # llm_provider=None (or "none") builds a retrieval-only engine: no LLM client and no LLM key.
    if llm_provider is None or _normalize_provider_name(llm_provider) == "none":
        llm_provider_name = None
    else:
        try:
            llm_provider_name = _validate_provider(llm_provider, SUPPORTED_LLM_PROVIDERS, "LLM")
        except ValueError as e:
            raise RuntimeError(f"Failed to initialize LLM client: {e}") from e
        if llm_provider_name not in KEYLESS_PROVIDERS and not llm_api_key:
            raise ValueError(
                f"llm_api_key is required for llm_provider '{llm_provider_name}'. Pass the key, or pass "
                "llm_provider=None for a retrieval-only engine (search() works without an LLM)."
            )

    if embedding_free:
        embedding_provider_name = None
        resolved_embedding_api_key = None
    else:
        try:
            embedding_provider_name = _validate_provider(
                embedding_provider, SUPPORTED_EMBEDDING_PROVIDERS, "embedding"
            )
        except ValueError as e:
            raise RuntimeError(f"Failed to initialize embedding model: {e}") from e

        resolved_embedding_api_key = _resolve_embedding_api_key(
            embedding_provider_name, llm_provider_name, embedding_api_key, llm_api_key
        )

    # One Cohere client per distinct key, so the LLM and embeddings each use their own key.
    cohere_clients = {}

    def cohere_client_for(api_key):
        if api_key not in cohere_clients:
            client_class = CohereClient
            if client_class is _COHERE_CLIENT_UNSET:
                try:
                    from cohere import Client as client_class
                except ImportError as e:
                    raise RuntimeError("Cohere SDK is not installed. Install package 'cohere'.") from e
            if client_class is None:
                raise RuntimeError("Cohere SDK is not installed. Install package 'cohere'.")
            try:
                cohere_clients[api_key] = client_class(api_key=api_key)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Cohere client: {e}") from e
        return cohere_clients[api_key]

    llm_cohere_client = cohere_client_for(llm_api_key) if llm_provider_name == "cohere" else None
    embedding_cohere_client = (
        cohere_client_for(resolved_embedding_api_key) if embedding_provider_name == "cohere" else None
    )

    llm_client = None
    if llm_provider_name is not None:
        try:
            llm_client = create_llm_client(
                provider=llm_provider_name,
                api_key=llm_api_key,
                model=llm_model_name,
                base_url=llm_base_url,
                cohere_client=llm_cohere_client,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LLM client: {e}") from e

    if embedding_free:
        # No model, no probe, no vector backend and no cache directory (#182). The engine still
        # builds the keyword index, so search, grep and the agent tools work.
        embedding_model = None
        vector_db = None
    else:
        try:
            embedding_model = create_embedding_model(
                provider=embedding_provider_name,
                api_key=resolved_embedding_api_key,
                model=embedding_model_name,
                base_url=embedding_base_url,
                cohere_client=embedding_cohere_client,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize embedding model: {e}") from e

        # Both backends index the data the same way; only the storage differs (#76).
        try:
            embedding_dim = infer_embedding_dimension(embedding_model)
        except ModelNotFoundError:
            # A wrong model name is a configuration error, not a transient probe failure.
            raise
        except Exception as exc:
            raise EmbeddingProbeError(
                f"Could not determine the embedding dimension: the probe embedding from the "
                f"'{embedding_provider_name}' embedding provider failed "
                f"({type(exc).__name__}: {provider_error_message(exc)}). "
                "Check embedding_provider, embedding_model_name, the embedding API key and network access; "
                "if the error was transient, call setup() again.",
                cause=exc,
            ) from exc
        try:
            vector_db = build_vector_backend(
                embedding_dim=embedding_dim,
                use_chromadb=use_chromadb,
                chromadb_sqlite_path=chromadb_sqlite_path,
                chromadb_collection_name=chromadb_collection_name,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to connect to vector database: {e}")
    engine = RagSearchEngine(
        data=data,
        embedding_model=embedding_model,
        llm_client=llm_client,
        vector_db=vector_db,
        save_dir=embeddings_dir or "embeddings",
        chunking_strategy=chunking_strategy,
        reranker=reranker,
        candidate_k=candidate_k,
        observability_max_events=observability_max_events,
        max_context_tokens=max_context_tokens,
        text_columns=text_columns,
        search_mode=search_mode,
        whole_document_context=whole_document_context,
        file_name=file_name,
        chromadb_sqlite_path=chromadb_sqlite_path if use_chromadb else None,
        chromadb_collection_name=chromadb_collection_name if use_chromadb else None,
    )

    logger.info("Setup complete.")
    setup_latency_ms = round((perf_counter() - setup_started) * 1000.0, 3)
    ingestion_diagnostics["observability"] = {
        "stage": "ingestion",
        "event": "setup_completed",
        "metrics": {
            "setup_latency_ms": setup_latency_ms,
            "loaded_records": int(len(data)),
            "selected_parser": ingestion_diagnostics.get("selected_parser", ""),
            "fallback_recovered": ingestion_diagnostics.get("status") == "recovered_with_fallback",
        },
    }
    ingestion_diagnostics["indexing"] = getattr(engine, "indexing_diagnostics", {})
    engine.ingestion_diagnostics = ingestion_diagnostics
    return engine
