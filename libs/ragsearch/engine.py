"""
This module contains the RAGSearchEngine class,
which is responsible for initializing the RAG Search Engine
"""
import logging
import hashlib
import copy
import fnmatch
import ipaddress
import json
import math
from time import perf_counter
from typing import Any, Dict, List, Optional
import pandas as pd
from .errors import (
    EmbeddingsNotConfiguredError,
    LLMNotConfiguredError,
    NoDataFoundError,
    embeddings_not_configured_message,
)
from .embedding_models import (
    EmbeddingModel,
    embed_queries,
    extract_embeddings,
    resolve_embedding_identity,
    validate_embedding_cache_id,
)
from .llm_clients import LLMClient
from .chunking import ChunkingStrategy, RowChunkingStrategy, describe_chunking_strategy
from .reranking import NoOpReranker, Reranker
from .lexical import BM25Index, evidence_weighted_fusion, validate_search_mode
from .utils import (extract_textual_columns,
                    extract_numeric_columns,
                    preprocess_search_text,
                    preprocess_text,
                    insert_embeddings_to_vector_db,
                    search_vector_db,
                    log_data_summary)
from .vector_backends import VectorBackend
from ._optional import import_flask
import threading
from pathlib import Path, PurePosixPath

# v2 adds the embedding model identity and dimension the cached vectors were produced with;
# v3 adds the chunking strategy and its settings.
EMBEDDING_MANIFEST_VERSION = 3

# Default cap on the estimated tokens of the numbered sources that answer() sends to the LLM.
DEFAULT_MAX_CONTEXT_TOKENS = 3000

# Characters per token used by estimate_tokens(). Measured with Cohere's tokenizer on the claim
# documents and an 80-page NIST PDF at 3.55-4.87 (4.27 overall), so 3.5 errs on the high side.
CHARS_PER_TOKEN = 3.5

# Hybrid search fuses the top candidates of each ranking: HYBRID_CANDIDATE_MULTIPLIER * top_k of
# them, and at least HYBRID_MIN_CANDIDATES, so a record ranked low by one side can still surface.
HYBRID_CANDIDATE_MULTIPLIER = 4
HYBRID_MIN_CANDIDATES = 20
# With a reranker, search() hands it RERANK_CANDIDATE_MULTIPLIER * top_k results, and at least
# RERANK_MIN_CANDIDATES, then returns the first top_k of what it gives back (#116). A reranker that
# only sees top_k results can reorder them but never bring in a better one.
RERANK_CANDIDATE_MULTIPLIER = 4
RERANK_MIN_CANDIDATES = 20


def source_glob_matches(path: str, pattern: str) -> bool:
    """True when a POSIX-style path matches a glob pattern, segment by segment.

    ``*`` stays inside one segment, ``**`` matches any number of segments
    (including none, so ``**/*.pdf`` matches a top-level PDF), and a pattern
    with no slash matches a file name at any depth. ``pathlib`` matching
    differs between Python versions for ``**``, so this is spelled out.
    """
    pattern = pattern.replace("\\", "/").lstrip("./")
    path = path.replace("\\", "/")
    if "/" not in pattern:
        return fnmatch.fnmatchcase(PurePosixPath(path).name, pattern)
    pattern_parts = pattern.split("/")
    path_parts = path.split("/")

    def match(pattern_index: int, path_index: int) -> bool:
        if pattern_index == len(pattern_parts):
            return path_index == len(path_parts)
        part = pattern_parts[pattern_index]
        if part == "**":
            return any(
                match(pattern_index + 1, skip) for skip in range(path_index, len(path_parts) + 1)
            )
        if path_index >= len(path_parts):
            return False
        return fnmatch.fnmatchcase(path_parts[path_index], part) and match(
            pattern_index + 1, path_index + 1
        )

    return match(0, 0)


def estimate_tokens(text: str) -> int:
    """Approximate token count of ``text``, erring on the high side (no tokenizer dependency)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _is_loopback_host(host: str) -> bool:
    """True for localhost and loopback addresses (127.0.0.0/8, ::1)."""
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


class RagSearchEngine:
    @staticmethod
    def _normalize_optional_text(value) -> str:
        """Normalize optional metadata text fields to stable API strings."""
        if value is None:
            return ""
        # pd.isna on list/array values is element-wise, so stringify non-scalars directly.
        if not pd.api.types.is_scalar(value):
            return str(value).strip()
        # Handle pandas missing markers without introducing stringified 'nan'.
        if pd.isna(value):
            return ""
        text = str(value).strip()
        if text.lower() in {"none", "nan"}:
            return ""
        return text

    def __init__(self,
                 data: pd.DataFrame,
                 embedding_model: Optional[EmbeddingModel],
                 llm_client: Optional[LLMClient],
                 vector_db: VectorBackend = None,
                 batch_size: int = 100,
                 save_dir: str = "embeddings",
                 file_name: str = "data.csv",
                 chunking_strategy: Optional[ChunkingStrategy] = None,
                 reranker: Optional[Reranker] = None,
                 observability_max_events: Optional[int] = 1000,
                 chromadb_sqlite_path: str = None,
                 chromadb_collection_name: str = None,
                 max_context_tokens: Optional[int] = DEFAULT_MAX_CONTEXT_TOKENS,
                 text_columns: Optional[List[str]] = None,
                 search_mode: Optional[str] = None,
                 candidate_k: Optional[int] = None,
                 whole_document_context: bool = True,
                 prebuilt_index_data: Optional[pd.DataFrame] = None,
                 prebuilt_lexical_index: Optional[BM25Index] = None,
                 prebuilt_embeddings: Any = None,
                 sources: Optional[List[Dict[str, Any]]] = None,
                 tables: Optional[Dict[str, pd.DataFrame]] = None,
                 table_rows_single_chunk: bool = False,
                 embedding_cache_id: Optional[str] = None):
        """
        Initializes the RAG Search Engine with data, an LLM client, and a vector database.

        Args:
            data (pd.DataFrame): The input data containing structured information.
            embedding_model (EmbeddingModel): Embedding provider implementing the embedding contract,
                or None for an embedding-free engine (#182): the data is indexed for keyword (BM25)
                search and grep only, with no embedding model, no vector index and no embedding
                cache. Semantic and hybrid search then raise EmbeddingsNotConfiguredError.
            llm_client (LLMClient): Baseline generation client implementing the LLM contract, or None
                for a retrieval-only engine: search() works, answer() raises
                LLMNotConfiguredError.
            vector_db (VectorDB): The vector database for storing and querying embeddings.
            batch_size (int): Number of rows to process in each batch.
            save_dir (str): Directory to save intermediate embeddings.
            text_columns (list[str]): Columns whose text is embedded and searched. Defaults to every
                text (object dtype) column. setup() passes ["text"] for parsed documents, so their
                metadata, source path and parser name stay out of the indexed text (#119).
            search_mode (str): What search() and answer() do when no mode is passed: "semantic"
                (embeddings only), "keyword" (BM25 only, no embedding request) or "hybrid"
                (both, fused; see search()). None (default) means "semantic", or "keyword" for an
                embedding-free engine. Asking an embedding-free engine for "semantic" or "hybrid"
                as its default raises EmbeddingsNotConfiguredError here, at construction.
            candidate_k (int): How many results the reranker is given per search (#116).
                Default: top_k without a reranker, max(4 * top_k, 20) with one.
            whole_document_context (bool): When True (default), answer() sends the whole source
                document for a chunked result when it fits the remaining context budget, instead
                of the matched chunk only (#120). When it does not fit, the chunk is sent as
                before. answer(whole_document_context=...) overrides this per call.
            prebuilt_index_data, prebuilt_lexical_index, prebuilt_embeddings: A restored index
                from the persistent index cache (ADR-0017), passed by setup(cache_dir=...) on a
                cache hit. The chunked records, BM25 postings and embedding vectors are used
                as given, so nothing is parsed, chunked, tokenized or embedded again. The
                caller is responsible for them matching ``data``, the chunking strategy and
                the embedding model; setup() checks that through the cache fingerprint.
            sources: For a multi-source index (ADR-0019), one dict per source file with
                ``source`` (display path), ``kind`` (``document`` or ``table``), ``records``
                and, for a table, ``table_name`` and ``columns``. Empty for a single file,
                a folder or a list of documents, whose behaviour is unchanged.
            tables: The table frames behind the index, by SQL table name (ADR-0019):
                ``{"data": frame}`` for one table, the named tables for several, empty
                when the index holds documents only. ``query_table`` reads these, so a
                join sees each table's own columns, not the unified search frame.
            table_rows_single_chunk: In a multi-source index with the default chunking,
                document records are chunked and table rows stay whole (one record per
                row, as a single table behaves). A chunking strategy the caller chose
                applies to every record instead, so setup() leaves this False then.
            embedding_cache_id (str): Explicit identity for the embedding cache, overriding
                the one derived from the model (its class name plus a string ``model_name``
                or ``model`` attribute). Pass it for a custom embedding model with neither
                attribute, whose derived identity is its class name alone: two models behind
                one class would otherwise share cached vectors whenever their dimensions
                match. Cached embeddings are reused only while the identity is unchanged, so
                keep it stable for one vector space and change it whenever the model, its
                weights or the text preprocessing change. None (default) derives the identity
                as before, so existing caches keep matching. It cannot be combined with an
                embedding-free engine (``embedding_model=None``).
        """
        logging.info("Initializing RAG Search Engine...")
        self.data = data
        self.embedding_model = embedding_model
        self.llm_client = llm_client
        self.vector_db = vector_db
        self.batch_size = batch_size
        self.save_dir = Path(save_dir)
        self.file_name = file_name
        self.chunking_strategy = chunking_strategy or RowChunkingStrategy()
        self.chunking_id = describe_chunking_strategy(self.chunking_strategy)
        if table_rows_single_chunk:
            # The same strategy chunks table rows differently, so the
            # embedding manifest identity must say so (ADR-0019).
            self.chunking_id += "+table_rows_single_chunk"
        if max_context_tokens is not None and max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be > 0 when provided")
        self.max_context_tokens = max_context_tokens
        self.reranker = reranker or NoOpReranker()
        if candidate_k is not None and (isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k < 1):
            raise ValueError("candidate_k must be a positive integer when provided")
        self.candidate_k = candidate_k
        # Embedding-free (#182): no model and no vector backend, but the keyword index below is
        # still built, so keyword search, grep and the agent tools work with no key and no model.
        self.embedding_free = embedding_model is None
        if self.embedding_free and vector_db is not None:
            raise ValueError(
                "An embedding-free engine (embedding_model=None) has no vector index, so vector_db "
                "must be None too. Pass an embedding model to use a vector backend, or drop the "
                "backend for keyword and grep search only."
            )
        self.search_mode = validate_search_mode(
            ("keyword" if self.embedding_free else "semantic") if search_mode is None else search_mode
        )
        if self.embedding_free and self.search_mode != "keyword":
            raise EmbeddingsNotConfiguredError(embeddings_not_configured_message(self.search_mode))
        if not isinstance(whole_document_context, bool):
            raise ValueError("whole_document_context must be a bool")
        self.whole_document_context = whole_document_context
        # Multi-source index (ADR-0019): the source list and the table frames
        # by SQL name. Both empty for the historical single-source engines.
        self.sources: List[Dict[str, Any]] = [dict(source) for source in (sources or [])]
        self.tables: Dict[str, pd.DataFrame] = dict(tables or {})
        self.table_rows_single_chunk = bool(table_rows_single_chunk)
        # BM25 index over index_data["combined_text"]; built below when a backend indexes the data.
        self.lexical_index: Optional[BM25Index] = None
        if vector_db is None and not self.embedding_free and self.search_mode != "semantic":
            raise ValueError(
                f"search_mode={self.search_mode!r} needs an indexed vector backend; "
                "this engine was built without one (vector_db=None), so no keyword index exists. "
                "Build the engine with setup() (FAISS by default, or ChromaDB with use_chromadb=True), "
                "or with embedding_provider=None for keyword and grep search only."
            )
        if observability_max_events is not None and observability_max_events <= 0:
            raise ValueError("observability_max_events must be > 0 when provided")
        self.observability_max_events = observability_max_events
        self.chromadb_sqlite_path = chromadb_sqlite_path
        self.chromadb_collection_name = chromadb_collection_name
        # Set by setup(cache_dir=...) to the index cache outcome; None when no cache was asked for.
        self.index_cache_diagnostics: Optional[Dict[str, Any]] = None
        self.index_data = data
        self.observability_events: List[Dict[str, Any]] = []
        # The identity the embedding manifest is validated against (#96, #97). An explicit
        # embedding_cache_id replaces the derived identity verbatim; without one nothing
        # changes, so caches written before this option existed keep matching.
        self.embedding_cache_id = validate_embedding_cache_id(embedding_cache_id)
        if self.embedding_free and self.embedding_cache_id is not None:
            raise ValueError(
                "embedding_cache_id names an embedding model, so it cannot be used with an "
                "embedding-free engine (embedding_model=None). Drop it, or pass an embedding model."
            )
        self.embedding_model_id = resolve_embedding_identity(embedding_model, self.embedding_cache_id)
        self.indexing_diagnostics = {
            "manifest_version": EMBEDDING_MANIFEST_VERSION,
            "manifest_path": "",
            "total_records": 0,
            "embedded_records": 0,
            "reused_records": 0,
            "new_records": 0,
            "changed_records": 0,
            "cache_invalidated_reason": "",
        }

        if self.data.empty:
            raise NoDataFoundError("No data found in the provided DataFrame.")

        # Ensure the embeddings directory exists. An embedding-free engine writes no cache, so it
        # creates no directory: a first run leaves nothing behind.
        if not self.embedding_free:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        # Log data summary
        log_data_summary(self.data)

        # Columns whose text is embedded: the caller's choice, or every textual column.
        if text_columns is None:
            textual_columns = extract_textual_columns(data)
        else:
            textual_columns = list(text_columns)
            missing = [column for column in textual_columns if column not in data.columns]
            if not textual_columns or missing:
                raise ValueError(
                    "text_columns must name at least one column of the data"
                    + (f"; not found: {', '.join(map(str, missing))}" if missing else "")
                )
        # Numeric columns are indexed as 'column: value' pairs (#78), unless the caller chose the columns.
        numeric_columns = extract_numeric_columns(data) if text_columns is None else []

        # A restored index (ADR-0017) arrives already chunked, tokenized and embedded.
        if prebuilt_lexical_index is not None and prebuilt_index_data is None:
            raise ValueError("prebuilt_lexical_index needs prebuilt_index_data to match it")
        if prebuilt_embeddings is not None and prebuilt_index_data is None:
            raise ValueError("prebuilt_embeddings needs prebuilt_index_data to match it")
        if prebuilt_index_data is not None:
            if "combined_text" not in prebuilt_index_data.columns or prebuilt_index_data.empty:
                raise ValueError("prebuilt_index_data must hold records with a combined_text column")
            if prebuilt_lexical_index is not None and len(prebuilt_lexical_index) != len(prebuilt_index_data):
                raise ValueError(
                    f"prebuilt_lexical_index holds {len(prebuilt_lexical_index)} records, "
                    f"prebuilt_index_data holds {len(prebuilt_index_data)}"
                )
            if prebuilt_embeddings is not None:
                if self.embedding_free or self.vector_db is None:
                    raise ValueError(
                        "prebuilt_embeddings needs an embedding model and a vector backend; "
                        "an embedding-free engine has no vectors to restore"
                    )
                if len(prebuilt_embeddings) != len(prebuilt_index_data):
                    raise ValueError(
                        f"prebuilt_embeddings holds {len(prebuilt_embeddings)} vectors, "
                        f"prebuilt_index_data holds {len(prebuilt_index_data)} records"
                    )

        # Build index rows before embedding so chunking strategy can expand records. An
        # embedding-free engine builds the same rows: they are what keyword search, grep,
        # get_record and describe_index read, so record ids match an embedded engine over the
        # same file and chunking.
        if prebuilt_index_data is not None:
            self.index_data = prebuilt_index_data
        elif self.vector_db is not None or self.embedding_free:
            self.index_data = self._build_index_data(textual_columns, numeric_columns)

        # Index the data into whichever backend was provided (FAISS or ChromaDB).
        if self.vector_db is not None and prebuilt_embeddings is not None:
            self._restore_embeddings(prebuilt_embeddings)
        elif self.vector_db is not None:
            self._process_and_store_embeddings()
        if prebuilt_lexical_index is not None:
            self.lexical_index = prebuilt_lexical_index
        elif self.vector_db is not None or self.embedding_free:
            # Same rows, same order as the vectors: position i here is record_id i in FAISS. It is
            # built from index_data, not from the embedding cache, so cached runs index the same text.
            self.lexical_index = BM25Index(self.index_data["combined_text"].astype(str))
        if self.embedding_free and prebuilt_index_data is not None:
            self.indexing_diagnostics = {
                **self.indexing_diagnostics,
                "total_records": int(len(self.index_data)),
                "reused_records": int(len(self.index_data)),
                "embedding_free": True,
            }
            self._emit_observability_event(
                stage="indexing",
                event="indexing_completed",
                payload=self.indexing_diagnostics,
            )
        elif self.embedding_free:
            self.indexing_diagnostics = {
                **self.indexing_diagnostics,
                "total_records": int(len(self.index_data)),
                "embedding_free": True,
            }
            self._emit_observability_event(
                stage="indexing",
                event="indexing_completed",
                payload=self.indexing_diagnostics,
            )

        logging.info("RAG Search Engine initialized successfully.")
    def chromadb_search(self, query: str, top_k: int = 5):
        """
        Query the ChromaDB collection directly and return ChromaDB's raw result dict.

        The query is embedded with this engine's configured embedding model,
        the same provider that indexed the collection, so the vectors are
        comparable and no ChromaDB embedding function (or model download) is
        involved. Prefer search() for ragsearch results with citations; this
        is the raw-collection escape hatch. It only works for collections
        indexed by ragsearch: a collection created outside ragsearch with
        its own embedding function should be queried with chromadb directly
        (or ragsearch.vector_db.query_chromadb with query_text).
        """
        from .vector_db import query_chromadb

        if self.embedding_free:
            raise EmbeddingsNotConfiguredError(embeddings_not_configured_message("semantic"))
        if not self.chromadb_sqlite_path or not self.chromadb_collection_name:
            raise ValueError("ChromaDB path and collection name must be set for chromadb_search.")
        query_response = embed_queries(self.embedding_model, [preprocess_search_text(query)])
        query_embedding = extract_embeddings(query_response)[0]
        query_raw = getattr(self.vector_db, "query_raw", None)
        if callable(query_raw):
            return query_raw(query_embedding, top_k=top_k)
        return query_chromadb(
            self.chromadb_sqlite_path,
            self.chromadb_collection_name,
            n_results=top_k,
            query_embedding=query_embedding,
        )

    def _restore_embeddings(self, embeddings) -> None:
        """Insert restored vectors (ADR-0017) into the backend, embedding nothing."""
        metadatas = self.index_data.drop(columns=["embedding"], errors="ignore").to_dict("records")
        insert_many = getattr(self.vector_db, "insert_many", None)
        if callable(insert_many):
            try:
                insert_many(embeddings, metadatas, already_normalized=True)
            except TypeError:
                # A backend whose insert_many predates the keyword (ChromaDB
                # renormalizes, which is harmless for stored unit vectors).
                insert_many(embeddings, metadatas)
        else:
            for embedding, metadata in zip(embeddings, metadatas):
                self.vector_db.insert(embedding=list(embedding), metadata=metadata)
        total = int(len(self.index_data))
        self.indexing_diagnostics = {
            "manifest_version": EMBEDDING_MANIFEST_VERSION,
            "manifest_path": "",
            "total_records": total,
            "embedded_records": 0,
            "reused_records": total,
            "new_records": 0,
            "changed_records": 0,
            "cache_invalidated_reason": "",
        }
        self._emit_observability_event(
            stage="indexing",
            event="indexing_completed",
            payload=self.indexing_diagnostics,
        )

    def _process_and_store_embeddings(self):
        """
        Processes and stores embeddings in batches, saving to the vector database incrementally.

        Args:
            textual_columns (list): The list of columns to combine for text embeddings.
        """
        manifest_path = self.save_dir / f"{self.file_name}.embedding_manifest.json"
        manifest = self._load_embedding_manifest(manifest_path)
        expected_dim = getattr(self.vector_db, "embedding_dim", None)
        cache_invalidated_reason = self._embedding_cache_mismatch(manifest, expected_dim)
        if cache_invalidated_reason:
            logging.warning(
                "Embedding cache %s does not match the current embedding model (%s). "
                "One-time re-embedding of %d records; later runs reuse the rebuilt cache.",
                manifest_path,
                cache_invalidated_reason,
                len(self.index_data),
            )
            manifest["records"] = {}
        manifest["version"] = EMBEDDING_MANIFEST_VERSION
        manifest["embedding_model"] = self.embedding_model_id
        manifest["embedding_dim"] = expected_dim
        manifest["chunking"] = self.chunking_id

        total_records = len(self.index_data)
        # Cache keys count records within their source file, not across the whole
        # index, so adding a file to a folder does not shift every later file's
        # keys and re-embed it (ADR-0016). A new record of a file starts at
        # chunk 0; row-chunked documents have no chunk_index and count per row.
        # Column lists, not iterrows(): building a pandas Series per record
        # was a measurable share of setup time on a 10,000-record table.
        combined_texts = self.index_data["combined_text"].tolist()
        source_paths = (
            self.index_data["source_path"].tolist()
            if "source_path" in self.index_data.columns else [""] * total_records
        )
        parser_names = (
            self.index_data["parser_name"].tolist()
            if "parser_name" in self.index_data.columns else [""] * total_records
        )
        chunk_indexes = (
            self.index_data["chunk_index"].tolist()
            if "chunk_index" in self.index_data.columns else [0] * total_records
        )
        source_record_ids = (
            self.index_data["source_record_id"].tolist()
            if "source_record_id" in self.index_data.columns
            else list(self.index_data.index)
        )
        cache_keys = []
        source_ordinals: Dict[str, int] = {}
        for position in range(total_records):
            source_path = str(source_paths[position]).strip()
            chunk_index = int(chunk_indexes[position])
            if source_path:
                if chunk_index == 0:
                    source_ordinals[source_path] = source_ordinals.get(source_path, -1) + 1
                cache_keys.append(self._cache_key(
                    source_path, str(parser_names[position]).strip(), chunk_index,
                    source_ordinals.get(source_path, 0),
                ))
            else:
                cache_keys.append(self._cache_key(
                    "", "", chunk_index, int(source_record_ids[position]),
                ))

        embedded_records = 0
        reused_records = 0
        new_records = 0
        changed_records = 0

        # Split data into batches
        batches = [
            (self.index_data.iloc[i:i + self.batch_size], cache_keys[i:i + self.batch_size])
            for i in range(0, len(self.index_data), self.batch_size)
        ]
        logging.info(f"Data split into {len(batches)} batches (batch size: {self.batch_size})")

        batch_errors = []
        metadata_columns = self.index_data.columns.difference(["embedding"]).tolist()
        for batch_idx, (batch, batch_keys) in enumerate(batches):
            try:
                logging.info(f"Processing batch {batch_idx + 1} with {len(batch)} records...")

                resolved_embeddings = []
                pending_positions = []
                pending_texts = []
                pending_keys = []
                pending_hashes = []

                batch_start = batch_idx * self.batch_size
                for offset, record_key in enumerate(batch_keys):
                    text = str(combined_texts[batch_start + offset])
                    content_hash = self._content_hash(text)
                    cached = manifest["records"].get(record_key)

                    if (
                        cached
                        and cached.get("content_hash") == content_hash
                        and (expected_dim is None or len(cached["embedding"]) == expected_dim)
                    ):
                        reused_records += 1
                        resolved_embeddings.append(cached.get("embedding", []))
                        continue

                    pending_positions.append(len(resolved_embeddings))
                    pending_texts.append(text)
                    pending_keys.append(record_key)
                    pending_hashes.append(content_hash)
                    if cached:
                        changed_records += 1
                    else:
                        new_records += 1
                    resolved_embeddings.append(None)

                if pending_texts:
                    response = self.embedding_model.embed(texts=pending_texts)
                    new_embeddings = extract_embeddings(response)
                    embedded_records += len(new_embeddings)
                    if manifest["embedding_dim"] is None and new_embeddings:
                        manifest["embedding_dim"] = len(new_embeddings[0])

                    for offset, embedding in enumerate(new_embeddings):
                        position = pending_positions[offset]
                        resolved_embeddings[position] = embedding
                        manifest["records"][pending_keys[offset]] = {
                            "content_hash": pending_hashes[offset],
                            "embedding": list(map(float, embedding)),
                        }

                # Add embeddings to the batch DataFrame
                batch = batch.copy()
                batch["embedding"] = resolved_embeddings

                # Insert embeddings and metadata into the vector database
                insert_embeddings_to_vector_db(self.vector_db, batch, metadata_columns)

                logging.info(f"Batch {batch_idx + 1} successfully stored in the vector database.")
            except Exception as e:
                logging.error(f"Failed to process batch {batch_idx + 1}: {e}")
                batch_errors.append((batch_idx + 1, e))

        if batch_errors:
            failed = ", ".join(f"batch {i}" for i, _ in batch_errors)
            raise RuntimeError(
                f"Embedding indexing failed for {len(batch_errors)} batch(es): {failed}. "
                f"First error: {batch_errors[0][1]}"
            ) from batch_errors[0][1]

        self._save_embedding_manifest(manifest_path, manifest)
        self.indexing_diagnostics = {
            "manifest_version": int(manifest.get("version", 1)),
            "manifest_path": str(manifest_path),
            "total_records": int(total_records),
            "embedded_records": int(embedded_records),
            "reused_records": int(reused_records),
            "new_records": int(new_records),
            "changed_records": int(changed_records),
            "cache_invalidated_reason": cache_invalidated_reason,
        }
        self._emit_observability_event(
            stage="indexing",
            event="indexing_completed",
            payload=self.indexing_diagnostics,
        )

    def _emit_observability_event(self, stage: str, event: str, payload: Dict[str, Any]):
        record = {
            "stage": stage,
            "event": event,
            # Snapshot payload to keep historical events immutable for callers.
            "payload": copy.deepcopy(payload),
        }
        self.observability_events.append(record)
        if self.observability_max_events is not None and len(self.observability_events) > self.observability_max_events:
            self.observability_events = self.observability_events[-self.observability_max_events:]
        logging.info("OBSERVABILITY %s", json.dumps(record, sort_keys=True))

    def _build_index_data(self, textual_columns: list, numeric_columns: Optional[list] = None) -> pd.DataFrame:
        rows = []
        is_default_chunking = isinstance(self.chunking_strategy, RowChunkingStrategy)
        numeric_columns = numeric_columns or []

        # to_dict("records") instead of iterrows(): a Series per row was the
        # largest single cost of building the index on a 10,000-record table.
        for source_record_id, row in zip(self.data.index, self.data.to_dict("records")):
            combined_text = preprocess_text(row, textual_columns, numeric_columns)
            if self.table_rows_single_chunk and row.get("source_kind") == "table":
                # A table row is one record, as in a single-table index; the
                # document chunking beside it must not split rows (ADR-0019).
                chunks = [combined_text]
            else:
                chunks = self.chunking_strategy.chunk_text(combined_text)
            if not isinstance(chunks, list):
                raise ValueError("chunking strategy must return a list of text chunks")

            normalized_chunks = [str(chunk).strip() for chunk in chunks if str(chunk).strip()]
            if not normalized_chunks:
                normalized_chunks = [combined_text]

            for chunk_index, chunk_text in enumerate(normalized_chunks):
                payload = dict(row)
                payload["combined_text"] = chunk_text
                if not is_default_chunking:
                    payload["source_record_id"] = int(source_record_id)
                    payload["chunk_index"] = int(chunk_index)
                rows.append(payload)

        if not rows:
            raise NoDataFoundError("No indexable text chunks generated from input data")
        return pd.DataFrame(rows)

    @staticmethod
    def _content_hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _cache_key(source_path: str, parser_name: str, chunk_index: int, record_id: int) -> str:
        if source_path:
            # Position within the source file, so a folder cache survives
            # files being added or removed around this one.
            return f"{source_path}::{parser_name}::{record_id}::{chunk_index}"
        return f"row::{record_id}::{chunk_index}"

    @staticmethod
    def _record_cache_key(row: pd.Series, source_ordinal: Optional[int] = None) -> str:
        source_path = str(row.get("source_path", "")).strip()
        parser_name = str(row.get("parser_name", "")).strip()
        chunk_index = int(row.get("chunk_index", 0))
        if source_path:
            record_id = source_ordinal if source_ordinal is not None else int(
                row.get("source_record_id", row.name)
            )
        else:
            record_id = int(row.get("source_record_id", row.name))
        return RagSearchEngine._cache_key(source_path, parser_name, chunk_index, record_id)

    def _embedding_cache_mismatch(self, manifest: Dict[str, Any], expected_dim: Optional[int]) -> str:
        """Return why cached embeddings cannot be reused with the current model, or "" if they can."""
        if not manifest["records"]:
            return ""
        cached_model = manifest.get("embedding_model")
        if not cached_model:
            return (
                "the cache has no embedding model metadata (written by ragsearch 0.1.5 or earlier); "
                f"current model is {self.embedding_model_id}"
            )
        if cached_model != self.embedding_model_id:
            return f"embedding model changed from {cached_model} to {self.embedding_model_id}"
        cached_dim = manifest.get("embedding_dim")
        if expected_dim is not None and cached_dim is not None and cached_dim != expected_dim:
            return f"embedding dimension changed from {cached_dim} to {expected_dim}"
        # Manifests written before chunking was recorded always used row-level chunking.
        cached_chunking = manifest.get("chunking") or describe_chunking_strategy(RowChunkingStrategy())
        if cached_chunking != self.chunking_id:
            return f"chunking changed from {cached_chunking} to {self.chunking_id}"
        return ""

    @staticmethod
    def _load_embedding_manifest(manifest_path: Path) -> Dict[str, Any]:
        if not manifest_path.exists():
            return {"version": 1, "records": {}}

        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {"version": 1, "records": {}}

        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, dict):
            records = {}

        normalized_records: Dict[str, Dict[str, Any]] = {}
        for key, value in records.items():
            if not isinstance(value, dict):
                continue
            content_hash = value.get("content_hash")
            embedding = value.get("embedding")
            if not isinstance(content_hash, str) or not isinstance(embedding, list):
                continue
            try:
                normalized_embedding = list(map(float, embedding))
            except (TypeError, ValueError):
                continue
            normalized_records[str(key)] = {
                "content_hash": content_hash,
                "embedding": normalized_embedding,
            }

        version = payload.get("version", 1) if isinstance(payload, dict) else 1
        embedding_model = payload.get("embedding_model") if isinstance(payload, dict) else None
        embedding_dim = payload.get("embedding_dim") if isinstance(payload, dict) else None
        chunking = payload.get("chunking") if isinstance(payload, dict) else None
        return {
            "version": int(version),
            "embedding_model": embedding_model if isinstance(embedding_model, str) else None,
            "embedding_dim": embedding_dim if isinstance(embedding_dim, int) else None,
            "chunking": chunking if isinstance(chunking, str) else None,
            "records": normalized_records,
        }

    @staticmethod
    def _save_embedding_manifest(manifest_path: Path, manifest: Dict[str, Any]):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        # Compact, not indented: indenting forces json onto its pure-Python
        # encoder, which was the single largest cost of embedded setup on a
        # 10,000-record table (millions of floats). The manifest is a cache,
        # not a document; older indented manifests still load.
        manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

    def source_paths(self) -> List[str]:
        """The distinct source files in the index, in indexing order (ADR-0016).

        For a folder these are paths relative to the folder; for a list of
        document paths, the paths as given; for one document, that document.
        A multi-source list (ADR-0019) reports paths relative to the sources'
        common parent folder, tables included. A single table has no
        per-record source, so the list is empty.
        """
        frame = self.index_data if (self.vector_db is not None or self.embedding_free) else self.data
        if "source_path" not in frame.columns:
            return []
        seen = []
        known = set()
        for value in frame["source_path"].tolist():
            source = self._normalize_optional_text(value)
            if source and source not in known:
                known.add(source)
                seen.append(source)
        return seen

    def _source_record_ids(self, source: Optional[str]) -> Optional[set]:
        """Record ids whose source matches ``source`` (a path or a glob), or None for all.

        An unknown source is an error naming the files there are, so a typo
        cannot read as "nothing matched" (ADR-0016).
        """
        if source is None:
            return None
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string: a file path or a glob such as 'contracts/*.pdf'")
        source = source.strip()
        sources = self.source_paths()
        if not sources:
            raise ValueError(
                "source= narrows a document index to one file; this index has no per-record "
                "source files (it is a table, or was built without source paths)."
            )
        def matches(candidate: str) -> bool:
            return candidate == source or source_glob_matches(candidate, source)
        matched = [candidate for candidate in sources if matches(candidate)]
        if not matched:
            shown = ", ".join(sources[:10]) + (f", and {len(sources) - 10} more" if len(sources) > 10 else "")
            raise ValueError(f"No source file matches {source!r}. Files in this index: {shown}.")
        frame = self.index_data if (self.vector_db is not None or self.embedding_free) else self.data
        wanted = set(matched)
        return {
            index
            for index, value in enumerate(frame["source_path"].tolist())
            if self._normalize_optional_text(value) in wanted
        }

    def _dense_candidates(self, query: str, top_k: int, allowed: Optional[set] = None) -> List[tuple]:
        """Embed the query and return ``(record_id, cosine similarity)`` pairs, best first.

        With ``allowed`` (a source filter), the whole index is ranked and then
        narrowed, so the best matches inside the chosen files are returned
        however low they rank overall.
        """
        if self.embedding_free:
            raise EmbeddingsNotConfiguredError(embeddings_not_configured_message("semantic"))
        if self.vector_db is None:
            raise ValueError(
                "This engine has no vector index, so semantic and hybrid search are not available. "
                "It was built without a vector backend (vector_db=None); build it with setup() "
                "(FAISS by default, or ChromaDB with use_chromadb=True), or with "
                "embedding_provider=None for keyword and grep search only."
            )
        # A model that embeds queries differently from records (Cohere) defines embed_query (#92).
        query_response = embed_queries(self.embedding_model, [preprocess_search_text(query)])
        query_embedding = extract_embeddings(query_response)[0]
        depth = len(self.index_data) if allowed is not None else top_k
        results = search_vector_db(self.vector_db, query_embedding, top_k=depth)
        pairs = [(int(result["index"]), float(result.get("similarity", 0.0))) for result in results]
        if allowed is not None:
            pairs = [pair for pair in pairs if pair[0] in allowed][:top_k]
        return pairs

    def _keyword_candidates(self, query: str, top_k: int, allowed: Optional[set] = None) -> List[tuple]:
        """Return ``(record_id, BM25 score)`` pairs for records that contain a query term, best first."""
        if self.lexical_index is None:
            raise ValueError(
                "This engine has no keyword index, so mode='keyword' and mode='hybrid' are not available. "
                "It was built without a vector backend (vector_db=None), so nothing was indexed; "
                "build the engine with setup() (FAISS by default, ChromaDB with use_chromadb=True, or "
                "embedding_provider=None for keyword and grep search only)."
            )
        if allowed is None:
            return self.lexical_index.search(query, top_k=top_k)
        pairs = self.lexical_index.search(query, top_k=len(self.index_data))
        return [pair for pair in pairs if pair[0] in allowed][:top_k]

    def _candidate_pool(self, top_k: int) -> int:
        """How many results the reranker is given for a ``top_k`` search. Never fewer than ``top_k``."""
        top_k = max(int(top_k), 0)
        if self.candidate_k is not None:
            return max(self.candidate_k, top_k)
        if top_k == 0 or isinstance(self.reranker, NoOpReranker):
            return top_k
        return max(top_k * RERANK_CANDIDATE_MULTIPLIER, RERANK_MIN_CANDIDATES)

    def search(self, query: str, top_k: int = 5, mode: Optional[str] = None,
               source: Optional[str] = None) -> List[Dict]:
        """
        Searches the index for the top-k most relevant results for a given query.

        Args:
            query (str): The search query.
            top_k (int): The number of top results to return.
            mode (str): "semantic", "keyword" or "hybrid". None (default) uses the engine's
                ``search_mode``, which is "semantic" unless set at construction, and "keyword" for
                an embedding-free engine. On an embedding-free engine, "semantic" and "hybrid"
                raise EmbeddingsNotConfiguredError, which says how to enable embeddings; they never
                fall back to keyword silently.
            source (str): Only search this file: a source path as reported in citations
                (relative to the folder for a folder index), or a glob such as
                ``"contracts/*.pdf"``. None (default) searches every file. An unknown
                source raises ValueError listing the files in the index (ADR-0016).

        Modes:
            - "semantic": nearest embeddings (one embedding request). Best for questions about meaning.
            - "keyword": BM25 over the indexed text (``ragsearch.lexical``). No embedding request.
              Best for exact identifiers and names. Returns only records that contain a query term,
              so it can return fewer than ``top_k`` results, or none.
            - "hybrid": both. Half of the score is the similarity (rescaled over the candidates), half
              is how much of the query the record contains; a record that holds an identifier from
              the query comes first. One embedding request.

        Returns:
            List[Dict]: Results, best first, each with ``metadata`` (the row, without the embedding)
            and ``citation``. The score fields depend on the mode:

            - semantic: ``similarity`` (cosine similarity). Nothing else: the same shape as before
              modes existed.
            - keyword: ``keyword_score`` (BM25, unbounded, comparable only within one query) and
              ``matched_by == ["keyword"]``. No ``similarity``.
            - hybrid: ``fusion_score`` (the fused score that orders the results), ``matched_by`` (a
              list holding "semantic", "keyword" or both), ``similarity`` when the record was among
              the semantic candidates and ``keyword_score`` when it was among the keyword candidates.

            ``similarity`` always means cosine similarity; it is absent when none was computed.
            The reranker, if any, runs on these results after fusion. It is given a wider pool than
            ``top_k`` (``candidate_k``, or ``max(4 * top_k, 20)`` by default), so that it can bring in
            a result the first ranking placed lower; the first ``top_k`` of its answer are returned.
            Without a reranker exactly ``top_k`` results are retrieved, as before.
        """
        search_started = perf_counter()
        try:
            mode = validate_search_mode(self.search_mode if mode is None else mode)
            if self.embedding_free and mode != "keyword":
                raise EmbeddingsNotConfiguredError(embeddings_not_configured_message(mode))
            # Checked before embedding, so an unknown source spends nothing.
            allowed = self._source_record_ids(source)
            logging.info(f"Processing search query: '{query}' (mode: {mode})")

            similarities: Dict[int, float] = {}
            keyword_scores: Dict[int, float] = {}
            fusion_scores: Dict[int, float] = {}
            # The reranker may be given more than top_k results; the first top_k of its answer are returned.
            pool = self._candidate_pool(top_k)
            if mode == "semantic":
                dense = self._dense_candidates(query, pool) if allowed is None else self._dense_candidates(query, pool, allowed)
                similarities = dict(dense)
                ranked_ids = [record_id for record_id, _ in dense]
            elif mode == "keyword":
                lexical = self._keyword_candidates(query, pool) if allowed is None else self._keyword_candidates(query, pool, allowed)
                keyword_scores = dict(lexical)
                ranked_ids = [record_id for record_id, _ in lexical]
            else:
                depth = max(int(top_k) * HYBRID_CANDIDATE_MULTIPLIER, HYBRID_MIN_CANDIDATES, pool)
                # Checked before embedding, so an engine without a keyword index spends nothing.
                lexical = self._keyword_candidates(query, depth) if allowed is None else self._keyword_candidates(query, depth, allowed)
                dense = self._dense_candidates(query, depth) if allowed is None else self._dense_candidates(query, depth, allowed)
                similarities = dict(dense)
                keyword_scores = dict(lexical)
                # A keyword hit counts by how much of the query the record contains (#169). On equal
                # fused scores the keyword hit comes first.
                keyword_ids = [record_id for record_id, _ in lexical]
                fused = evidence_weighted_fusion(
                    keyword_ids,
                    dense,
                    self.lexical_index.query_evidence(query, keyword_ids),
                    self.lexical_index.identifier_matches(query, keyword_ids),
                )
                fusion_scores = dict(fused)
                ranked_ids = [record_id for record_id, _ in fused][:pool]
            logging.info(f"Search completed. Found {len(ranked_ids)} results.")

            # Map indices to metadata and include the scores, excluding 'embedding'
            enriched_results = []
            index_frame = self.index_data if (self.vector_db is not None or self.embedding_free) else self.data

            for index in ranked_ids:
                metadata = index_frame.iloc[index].to_dict()

                # Remove the embedding from metadata if it exists
                if "embedding" in metadata:
                    del metadata["embedding"]

                source_path = self._normalize_optional_text(metadata.get("source_path", ""))
                parser_name = self._normalize_optional_text(metadata.get("parser_name", ""))

                # Excerpt is a short display snippet; answer context uses the full chunk text.
                excerpt = self._result_text(metadata)[:200]

                citation = {
                    "record_id": int(index),
                    "source_path": source_path,
                    "parser_name": parser_name,
                    "excerpt": excerpt,
                }
                if self.sources:
                    # Multi-source (ADR-0019): say which kind of source, and
                    # for a table row its SQL table name, so a citation is
                    # unambiguous even when two files share a name.
                    citation["source_kind"] = self._normalize_optional_text(
                        metadata.get("source_kind", "")
                    )
                    table_name = self._normalize_optional_text(metadata.get("table_name", ""))
                    if table_name:
                        citation["table_name"] = table_name
                # Page-level citations (#102): a parser that reads page by
                # page (LiteParse) puts the 1-based page in the record
                # metadata; surface it on the citation itself.
                record_metadata = metadata.get("metadata")
                if isinstance(record_metadata, dict):
                    page = record_metadata.get("page")
                    if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
                        citation["page"] = page

                enriched = {"metadata": metadata, "citation": citation}
                if index in similarities:
                    enriched["similarity"] = float(similarities[index])
                if mode != "semantic":
                    if index in keyword_scores:
                        enriched["keyword_score"] = float(keyword_scores[index])
                    if mode == "hybrid":
                        enriched["fusion_score"] = float(fusion_scores[index])
                    enriched["matched_by"] = [
                        name
                        for name, scores in (("semantic", similarities), ("keyword", keyword_scores))
                        if index in scores
                    ]
                enriched_results.append(enriched)

            reranked = self.reranker.rerank(query, enriched_results)
            if not isinstance(reranked, list):
                raise ValueError("reranker must return a list of retrieval results")

            latency_ms = round((perf_counter() - search_started) * 1000.0, 3)
            self._emit_observability_event(
                stage="retrieval",
                event="search_completed",
                payload={
                    "query": query,
                    "top_k": int(top_k),
                    "mode": mode,
                    "results_count": int(len(reranked[:top_k])),
                    "candidates_count": int(len(enriched_results)),
                    "latency_ms": latency_ms,
                },
            )

            logging.info(f"Found {len(reranked)} results for the query after reranking.")
            return reranked[:top_k]
        except Exception as e:
            logging.error(f"Search failed: {e}")
            raise

    @staticmethod
    def _serialize_query_results(results: List[Dict], include_details: bool = False) -> List[Dict]:
        """
        Serialize search results for API consumers.

        Backward compatibility:
        - Default returns metadata-only entries (legacy behavior).
        - When include_details=True, returns full enriched results including citation and similarity.
        """
        if include_details:
            return results
        return [res.get("metadata", {}) for res in results]

    @staticmethod
    def _result_text(metadata: Dict) -> str:
        """Return the full indexed text for a retrieval result.

        Chunked rows carry the chunk in ``combined_text`` while ``text`` still holds the
        whole source document, so prefer the chunk whenever the row was chunked.
        """
        if "chunk_index" in metadata:
            candidates = (metadata.get("combined_text"), metadata.get("text"))
        else:
            candidates = (metadata.get("text"), metadata.get("combined_text"))
        for candidate in candidates:
            text = RagSearchEngine._normalize_optional_text(candidate)
            if text:
                return text
        return ""

    @staticmethod
    def _whole_document_text(metadata: Dict) -> str:
        """Return the whole source document behind a chunked result, or "".

        Only chunked document rows qualify: they carry ``chunk_index``, the chunk in
        ``combined_text`` and the full document in ``text``. The chunk must appear in the
        document (whitespace aside), which keeps a chunked table row, whose combined text
        joins several columns, from being mistaken for a document.
        """
        if "chunk_index" not in metadata:
            return ""
        whole = RagSearchEngine._normalize_optional_text(metadata.get("text"))
        chunk = RagSearchEngine._normalize_optional_text(metadata.get("combined_text"))
        if not whole or not chunk or len(whole) <= len(chunk):
            return ""
        if " ".join(chunk.split()) not in " ".join(whole.split()):
            return ""
        return whole

    @staticmethod
    def _whole_document_key(result: Dict, whole_text: str) -> tuple:
        """Identity of a result's source document, so its chunks expand only once."""
        metadata = result.get("metadata", {})
        citation = result.get("citation", {})
        return (
            str(citation.get("source_path", "")),
            str(metadata.get("source_record_id", "")),
            hashlib.sha256(whole_text.encode("utf-8")).hexdigest(),
        )

    @staticmethod
    def _answer_context_block(result: Dict, position: int, text: str = None,
                              whole_document: bool = False) -> str:
        citation = result.get("citation", {})
        metadata = result.get("metadata", {})
        excerpt = text if text is not None else (
            RagSearchEngine._result_text(metadata) or citation.get("excerpt") or ""
        )
        # Semantic results (and results of custom engines without score fields) keep the
        # 'similarity' line; a keyword-only hit has no similarity, so it shows its BM25 score.
        if "similarity" in result or "keyword_score" not in result:
            score_line = f"similarity: {result.get('similarity', 0.0):.4f}"
        else:
            score_line = f"keyword_score: {result['keyword_score']:.4f}"
        lines = [
            f"[{position}] source_path: {citation.get('source_path', '')}",
            f"parser_name: {citation.get('parser_name', '')}",
            score_line,
        ]
        if whole_document:
            lines.append("scope: full document")
        lines.append(f"excerpt: {excerpt}")
        return "\n".join(lines)

    @staticmethod
    def _build_answer_context(results: List[Dict], whole_document_context: bool = False) -> str:
        """Build a numbered retrieval context block for answer generation.

        With ``whole_document_context``, a chunked result whose whole document is known is
        shown as that document, once per source document. The default keeps the historical
        chunk-only block for direct callers; answer() passes its resolved setting.
        """
        if not results:
            return ""
        blocks = []
        seen_documents = set()
        for result in results:
            whole_text = (
                RagSearchEngine._whole_document_text(result.get("metadata", {}))
                if whole_document_context else ""
            )
            if whole_text:
                key = RagSearchEngine._whole_document_key(result, whole_text)
                if key in seen_documents:
                    continue
                seen_documents.add(key)
                blocks.append(RagSearchEngine._answer_context_block(
                    result, len(blocks) + 1, text=whole_text, whole_document=True))
            else:
                blocks.append(RagSearchEngine._answer_context_block(result, len(blocks) + 1))
        return "\n\n".join(blocks)

    @staticmethod
    def _assemble_budgeted_context(results: List[Dict], max_context_tokens: Optional[int],
                                   whole_document_context: bool = True) -> tuple:
        """Build the numbered sources block within a token budget.

        Sources are added in score order until the next one would exceed the budget. With
        ``whole_document_context``, a chunked source is first tried as its whole document
        (#120): if that fits the remaining budget it is sent, once per source document, and
        later chunks of the same document add nothing. If the whole document does not fit,
        the matched chunk is tried instead, so a long document behaves exactly as before.
        If even the first chunk does not fit, a prefix of it is used so the model still gets
        context. Returns ``(context, citations, truncated, whole_documents)`` where citations
        are the sources actually sent, in block order.
        """
        max_chars = None if max_context_tokens is None else int(max_context_tokens * CHARS_PER_TOKEN)
        context = ""
        citations = []
        seen_documents = set()
        whole_documents = 0
        truncated = False
        for result in results:
            whole_text = (
                RagSearchEngine._whole_document_text(result.get("metadata", {}))
                if whole_document_context else ""
            )
            whole_key = RagSearchEngine._whole_document_key(result, whole_text) if whole_text else None
            if whole_key is not None and whole_key in seen_documents:
                continue
            position = len(citations) + 1
            candidates = []
            if whole_text:
                candidates.append((RagSearchEngine._answer_context_block(
                    result, position, text=whole_text, whole_document=True), True))
            candidates.append((RagSearchEngine._answer_context_block(result, position), False))
            placed = False
            for block, is_whole in candidates:
                candidate = f"{context}\n\n{block}" if context else block
                if max_chars is None or len(candidate) <= max_chars:
                    context = candidate
                    citations.append(result.get("citation", {}))
                    if is_whole:
                        seen_documents.add(whole_key)
                        whole_documents += 1
                    placed = True
                    break
            if placed:
                continue
            if not citations:
                # First source alone is too big: send a truncated prefix of its chunk.
                marker = " [truncated]"
                block = candidates[-1][0]
                context = block[: max(0, max_chars - len(marker))] + marker
                context = context[:max_chars]
                citations.append(result.get("citation", {}))
            truncated = True
            break
        return context, citations, truncated, whole_documents

    @staticmethod
    def _build_answer_prompt(query: str, results: List[Dict], context: Optional[str] = None) -> str:
        """Construct a deterministic prompt for answer generation."""
        if context is None:
            context = RagSearchEngine._build_answer_context(results)
        return "\n".join(
            [
                "You are a retrieval-augmented assistant.",
                "Answer only from the provided sources.",
                "If the sources are insufficient, say you do not know.",
                "Cite sources inline using bracketed numbers like [1] or [1][2].",
                "Keep the answer concise and grounded in the sources.",
                "",
                f"Question: {query}",
                "",
                "Sources:",
                context or "(no sources retrieved)",
            ]
        )

    def answer(self, query: str, top_k: int = 5, max_context_tokens: Optional[int] = None,
               whole_document_context: Optional[bool] = None) -> Dict[str, Any]:
        """Generate a grounded answer with preserved retrieval citations.

        The numbered sources sent to the LLM are capped at ``max_context_tokens`` estimated tokens
        (default: the engine's ``max_context_tokens``; ``None`` on the engine means no cap). Sources
        are added in score order; ``context_truncated`` reports whether any were left out or cut,
        and ``citations`` lists only the sources the LLM actually received.

        ``whole_document_context`` (default: the engine's setting, itself True unless changed)
        sends the whole source document for a chunked result when it fits the remaining budget,
        once per document, instead of the matched chunk only (#120). A document that does not
        fit falls back to its matched chunk. ``context_whole_documents`` in the result counts
        how many sources were expanded, and ``context_sources`` counts the blocks sent, which
        can be fewer than the results when several chunks share one expanded document.

        Retrieval uses the engine's ``search_mode`` (see ``search()``). An embedding-free engine
        with an LLM answers from keyword results; without an LLM it raises LLMNotConfiguredError.
        """
        if self.llm_client is None:
            # Checked before searching, so a retrieval-only engine spends nothing on a call that cannot finish.
            raise LLMNotConfiguredError(
                "This engine has no LLM (it was built with llm_provider=None), so answer() is not available. "
                "search() still works. To generate answers, call setup() with llm_provider and, "
                "for cohere or openai, llm_api_key."
            )
        generation_started = perf_counter()
        results = self.search(query, top_k=top_k)
        budget = self.max_context_tokens if max_context_tokens is None else max_context_tokens
        if budget is not None and budget <= 0:
            raise ValueError("max_context_tokens must be > 0 when provided")
        whole = self.whole_document_context if whole_document_context is None else whole_document_context
        if not isinstance(whole, bool):
            raise ValueError("whole_document_context must be a bool")
        context, citations, truncated, whole_documents = self._assemble_budgeted_context(
            results, budget, whole_document_context=whole
        )
        sources_used = len(citations)
        prompt = self._build_answer_prompt(query, results, context=context)
        answer_text = self.llm_client.generate(prompt)
        latency_ms = round((perf_counter() - generation_started) * 1000.0, 3)

        self._emit_observability_event(
            stage="generation",
            event="answer_completed",
            payload={
                "query": query,
                "top_k": int(top_k),
                "results_count": int(len(results)),
                "citations_count": int(sources_used),
                "context_truncated": bool(truncated),
                "context_whole_documents": int(whole_documents),
                "latency_ms": latency_ms,
            },
        )

        return {
            "question": query,
            "answer": answer_text,
            "results": results,
            "citations": citations,
            "context": context,
            "context_sources": int(sources_used),
            "context_truncated": bool(truncated),
            "context_whole_documents": int(whole_documents),
            "whole_document_context": bool(whole),
            "context_tokens_estimate": estimate_tokens(context),
        }

    def as_tools(self, **options):
        """Return a ``RagSearchToolkit``: this engine as tools an LLM agent can call.

        The toolkit gives tool definitions in Anthropic and OpenAI formats, a dispatcher that returns
        JSON-safe results and structured errors, per-call and per-session budgets, and usage totals.
        ``options`` are passed to ``ragsearch.tools.RagSearchToolkit``.
        """
        from .tools import RagSearchToolkit

        return RagSearchToolkit(self, **options)

    @staticmethod
    def _validate_web_port(port):
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError(f"port must be an integer between 1 and 65535, got {port!r}")

    @staticmethod
    def _warn_if_serving_beyond_localhost(host, port):
        if not _is_loopback_host(host):
            logging.warning(
                "Serving on %s:%s with no authentication: anyone who can reach this port can spend "
                "your API credits and read the indexed data. Bind 127.0.0.1 unless you need network "
                "access, and put an authenticating proxy in front if you do.",
                host,
                port,
            )

    def create_app(self):
        """
        Build the Flask app for the browser search interface and HTTP API, without serving it.

        Returns a ``flask.Flask`` app with routes ``/``, ``GET /data-info``, ``POST /query`` and
        ``POST /answer``, bound to this engine. No socket is opened and no thread is started, so
        the app can be handed to a production WSGI server (for example gunicorn or waitress),
        mounted in a larger Flask application, or exercised with Flask's test client. Each call
        builds a new app; ``run()`` and ``serve()`` are thin wrappers around this method.

        The app has no authentication: anyone who can reach it can spend your LLM/embedding API
        credits and read the indexed data. Whoever serves it chooses the bind address, so keep it
        on 127.0.0.1 or put an authenticating proxy in front. Flask is an optional extra:
        pip install 'ragsearch[web]'. Without it, create_app() raises
        MissingOptionalDependencyError naming that command; nothing else in ragsearch needs it.
        """
        # Imported here, not at module level, so importing ragsearch never needs Flask.
        Flask, jsonify, render_template, request = import_flask()

        app = Flask(__name__, template_folder="templates")

        # Route for the index page
        @app.route('/')
        def index():
            return render_template('index.html')  # Serves the HTML web interface

        @app.route('/data-info', methods=['GET'])
        def data_info():
            num_records = len(self.data)
            columns = list(self.data.columns)
            return jsonify({
                "file_name": self.file_name,
                "num_records": num_records,
                "columns": columns
            })

        # Route for handling search queries
        @app.route('/query', methods=['POST'])
        def query():
            request_data = request.get_json()
            query = request_data.get('query')
            if not query:
                return jsonify({"error": "Query parameter is required"}), 400  # Return error if query is missing

            top_k = int(request_data.get('top_k', 5))
            include_details_raw = request_data.get('include_details', False)
            if isinstance(include_details_raw, str):
                include_details = include_details_raw.strip().lower() in {'1', 'true', 'yes', 'on'}
            else:
                include_details = bool(include_details_raw)
            results = self.search(query, top_k=top_k)
            serialized = self._serialize_query_results(results, include_details=include_details)
            return jsonify({"results": serialized})

        @app.route('/answer', methods=['POST'])
        def answer():
            request_data = request.get_json()
            query = request_data.get('query')
            if not query:
                return jsonify({"error": "Query parameter is required"}), 400

            top_k = int(request_data.get('top_k', 5))
            try:
                return jsonify(self.answer(query, top_k=top_k))
            except LLMNotConfiguredError as error:
                return jsonify({"error": error.message}), 501

        return app

    def serve(self, host: str = "127.0.0.1", port: int = 8080):
        """
        Serves the browser search interface and HTTP API (/query, /answer), blocking until stopped.

        This is the entry point for scripts: unlike ``run()``, it does not return while the server
        is up, so a script whose last line is ``serve()`` keeps the interpreter alive and requests
        keep working (with ``run()`` as the last line, interpreter shutdown can make /query and
        /answer fail with HTTP 500). Press Ctrl+C to stop.

        Args:
            host: Interface to listen on. Defaults to 127.0.0.1 (this machine only). The server has
                no authentication: binding another interface (e.g. "0.0.0.0") lets anyone who can
                reach the port spend your LLM/embedding API credits and read the indexed data.
            port: TCP port (default 8080).

        This uses Flask's development server, which is meant for local use, not production. For
        production, serve ``create_app()`` with a WSGI server such as gunicorn or waitress.
        Flask is an optional extra: pip install 'ragsearch[web]'. Without it, serve() raises
        MissingOptionalDependencyError naming that command; nothing else in ragsearch needs it.
        """
        self._validate_web_port(port)
        app = self.create_app()
        self._warn_if_serving_beyond_localhost(host, port)
        logging.info("Launching browser-based search interface on http://%s:%s/ ...", host, port)
        app.run(host=host, port=port, use_reloader=False)

    def run(self, host: str = "127.0.0.1", port: int = 8080):
        """
        Launches the browser search interface and HTTP API (/query, /answer) in a background thread.

        Args:
            host: Interface to listen on. Defaults to 127.0.0.1 (this machine only). The server has
                no authentication: binding another interface (e.g. "0.0.0.0") lets anyone who can
                reach the port spend your LLM/embedding API credits and read the indexed data.
            port: TCP port (default 8080).

        This returns immediately, which suits notebooks and interactive sessions. In a script, use
        ``serve()`` instead: if the script ends right after ``run()``, interpreter shutdown can
        make /query and /answer fail with HTTP 500 while the server thread still accepts
        connections. This uses Flask's development server, which is meant for local use, not
        production; for production, serve ``create_app()`` with a WSGI server such as gunicorn or
        waitress. Flask is an optional extra: pip install 'ragsearch[web]'. Without it, run()
        raises MissingOptionalDependencyError naming that command; nothing else in ragsearch
        needs it.
        """
        self._validate_web_port(port)
        app = self.create_app()
        self._warn_if_serving_beyond_localhost(host, port)
        logging.info("Launching browser-based search interface on http://%s:%s/ ...", host, port)

        # Run the Flask app on a separate thread
        threading.Thread(target=app.run, kwargs={"host": host, "port": port, "use_reloader": False}).start()
