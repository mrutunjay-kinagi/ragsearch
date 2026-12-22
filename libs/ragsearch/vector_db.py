"""
Vector storage backends: the default in-memory FAISS index (VectorDB) and
the optional persistent ChromaDB index (ChromaVectorDB, #76).

Both implement the VectorBackend protocol (``insert`` / ``search``), so the
engine indexes and searches the same way whichever backend setup() built.
chromadb itself is an optional extra (#125) and is only imported inside
ChromaDB mode, never at module import time. FAISS is imported the same way,
when a VectorDB is built, so importing this module (as setup() does) loads
neither FAISS nor NumPy: an embedding-free engine (#182) never touches them.
"""
import math
import logging

from .errors import MissingOptionalDependencyError, NoDataFoundError

logger = logging.getLogger(__name__)


def _import_faiss():
    """Import FAISS, only when a vector index is actually built (#182)."""
    import faiss

    return faiss


def _import_numpy():
    """Import NumPy, only when vectors are normalized or searched (#182)."""
    import numpy

    return numpy

class VectorDB:
    def __init__(self, embedding_dim: int = 1024):
        """
        Initializes the FAISS vector database with an in-memory index.

        Args:
            embedding_dim (int): The dimension of the embeddings to be stored.
        Raises:
            ValueError: If the embedding dimension is not a positive integer
        """
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        # Use IndexFlatIP for cosine similarity (requires normalized embeddings)
        self.embedding_dim = embedding_dim
        self.index = _import_faiss().IndexFlatIP(embedding_dim)
        self.metadata_store = {}  # Dictionary to store metadata
        self.current_id = 0  # Incremental ID to track embeddings
        logger.info(f"FAISS VectorDB initialized with dimension: {embedding_dim}")

    def insert(self, embedding: list, metadata: dict) -> None:
        """
        Inserts an embedding and its associated metadata into the FAISS index.

        Args:
            embedding (list): The embedding vector to insert.
            metadata (dict): Metadata associated with the embedding.
        """
        self.insert_many([embedding], [metadata])

    def insert_many(self, embeddings: list, metadatas: list) -> None:
        """Insert a batch of embeddings with one FAISS add.

        Normalising and adding one record at a time was a measurable share of
        setup time on a 10,000-record table. The batch is validated before
        anything is added, so a zero vector or a wrong dimension leaves the
        index unchanged instead of half inserted.
        """
        if len(embeddings) != len(metadatas):
            raise ValueError(
                f"embeddings and metadatas must have the same length, got {len(embeddings)} and {len(metadatas)}"
            )
        if not embeddings:
            return
        np = _import_numpy()
        vectors = np.array(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.embedding_dim:
            raise ValueError(
                f"embedding dimension {vectors.shape[1] if vectors.ndim == 2 else 'unknown'} "
                f"does not match the FAISS index dimension {self.embedding_dim}"
            )
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError("Cannot normalize a zero vector.")
        self.index.add(vectors / norms[:, None])
        for metadata in metadatas:
            self.metadata_store[self.current_id] = metadata
            self.current_id += 1

    def insert_many(self, embeddings, metadatas: list, already_normalized: bool = False) -> None:
        """Insert a batch of embeddings in one FAISS add, like ChromaVectorDB.insert_many.

        Restoring a persistent index cache (ADR-0017) inserts every vector at
        once; ``already_normalized`` skips renormalizing vectors that were
        stored normalized, so the restored index holds the exact float32
        values the cold build searched.
        """
        if len(embeddings) != len(metadatas):
            raise ValueError(
                f"embeddings and metadatas must have the same length, got {len(embeddings)} and {len(metadatas)}"
            )
        if not len(embeddings):
            return
        np = _import_numpy()
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.embedding_dim:
            raise ValueError(
                f"embeddings must be a 2-D array of dimension {self.embedding_dim}, got shape {array.shape}"
            )
        if not already_normalized:
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            if not norms.all():
                raise ValueError("Cannot normalize a zero vector.")
            array = array / norms
        self.index.add(array)
        for metadata in metadatas:
            self.metadata_store[self.current_id] = metadata
            self.current_id += 1

    def stored_vectors(self):
        """The indexed vectors as a float32 array, in record order (ADR-0017).

        FAISS IndexFlatIP keeps the exact vectors it was given, normalized at
        insert, so this is what a persistent index cache saves and restores.
        """
        if self.index.ntotal == 0:
            np = _import_numpy()
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        return self.index.reconstruct_n(0, self.index.ntotal)

    @staticmethod
    def _normalize_embedding(embedding: list):
        """
        Normalizes the embedding to a unit vector.

        Args:
            embedding (list): The embedding to normalize.
        Returns:
            np.ndarray: The normalized embedding.
        """
        np = _import_numpy()
        embedding = np.array(embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise ValueError("Cannot normalize a zero vector.")
        return embedding / norm

    def search(self, query_embedding: list, top_k: int = 5) -> list:
        """
        Searches for the top-k most similar embeddings in the FAISS index.

        Args:
            query_embedding (list): The query embedding to search for.
            top_k (int): The number of top results to return.

        Returns:
            list: A list of dictionaries containing the results with similarity scores and metadata.
        """
        try:
            if self.index.ntotal == 0:
                raise NoDataFoundError("The FAISS index is empty. Add embeddings before searching.")

            # Normalize the query embedding
            normalized_query = self._normalize_embedding(query_embedding)
            np = _import_numpy()
            normalized_query = np.array([normalized_query], dtype=np.float32)

            # Perform the search
            distances, indices = self.index.search(normalized_query, top_k)

            # Map indices to metadata
            results = []
            for idx, dist in zip(indices[0], distances[0]):
                if idx != -1:  # Check if a valid result is returned
                    metadata = self.metadata_store.get(idx, {})
                    results.append({"index": idx, "similarity": dist, "metadata": metadata})

            logger.info(f"Search completed. Found {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Failed to search in vector database: {e}")
            raise


def import_chromadb():
    """Import chromadb, which is an optional extra (#125); raise a clear error if it is missing."""
    try:
        import chromadb
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "ChromaDB mode needs the optional 'chromadb' extra, which is not installed. "
            "Install it with: pip install 'ragsearch[chromadb]'",
            cause=exc,
        ) from exc
    return chromadb


def _chromadb_client(sqlite_path: str):
    """Open the embedded ChromaDB client at ``sqlite_path``.

    No custom settings are passed: chromadb caches one client per path per
    process and refuses a second client for the same path with different
    settings, so forcing settings here would break any user code (or the
    samples) that opened the same store with chromadb defaults. Telemetry
    therefore follows chromadb's own default; set the
    ANONYMIZED_TELEMETRY=False environment variable to turn it off.
    """
    chromadb = import_chromadb()
    return chromadb.PersistentClient(path=str(sqlite_path))


def _chroma_metadata(metadata: dict, index: int) -> dict:
    """Reduce engine metadata to the scalar values ChromaDB accepts.

    ChromaDB metadata values must be str, int, float or bool, and the dict
    must not be empty. The engine's metadata can hold dicts (parsed-document
    metadata), None and NaN (missing table cells) and numpy scalars, so:
    scalars pass through, numpy scalars are unwrapped, None and non-finite
    floats are dropped, and anything else is stored as its string form. The
    record index is always stored, which also keeps the dict non-empty. The
    engine reads result metadata from its own index frame, so this stored
    copy is for inspecting the collection outside ragsearch.
    """
    cleaned = {}
    for key, value in (metadata or {}).items():
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        if value is None:
            continue
        if isinstance(value, bool) or isinstance(value, (str, int)):
            cleaned[str(key)] = value
        elif isinstance(value, float):
            if math.isfinite(value):
                cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    cleaned["ragsearch_index"] = int(index)
    return cleaned


class ChromaVectorDB:
    """Persistent ChromaDB backend implementing the VectorBackend protocol (#76).

    The collection is owned by the ragsearch index: constructing this
    backend deletes any existing collection of the same name at
    ``sqlite_path`` and creates a fresh one, mirroring the FAISS backend,
    which also starts empty on every setup(). The records setup() then
    indexes are stored with the embeddings from the configured embedding
    provider (no ChromaDB embedding function is attached, so nothing is
    downloaded and the query embedding always comes from the same provider
    as the document embeddings). The collection uses cosine space, and
    ``search`` reports ``similarity`` as cosine similarity, the same
    meaning as the FAISS backend.

    Because the collection is replaced, do not point ragsearch at a
    collection whose existing contents you want to keep, and note that a
    setup() that fails after this point leaves the new collection empty or
    partly indexed rather than restoring the old one.
    """

    # ChromaDB caps one add() call (client.get_max_batch_size()); stay well under it.
    _ADD_CHUNK_SIZE = 1000

    def __init__(self, sqlite_path: str, collection_name: str, embedding_dim: int = 1024):
        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not sqlite_path or not collection_name:
            raise ValueError("ChromaDB path and collection name must be provided for ChromaDB mode.")
        self.sqlite_path = str(sqlite_path)
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.current_id = 0
        self.client = _chromadb_client(self.sqlite_path)
        existing = {collection.name for collection in self.client.list_collections()}
        if collection_name in existing:
            self.client.delete_collection(collection_name)
        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB VectorDB initialized at %s (collection %r, dimension: %d)",
            self.sqlite_path,
            collection_name,
            embedding_dim,
        )

    def insert(self, embedding: list, metadata: dict) -> None:
        """Insert one embedding and its metadata, like VectorDB.insert."""
        self.insert_many([embedding], [metadata])

    def insert_many(self, embeddings: list, metadatas: list) -> None:
        """Insert a batch of embeddings in chunked collection.add() calls."""
        if len(embeddings) != len(metadatas):
            raise ValueError(
                f"embeddings and metadatas must have the same length, got {len(embeddings)} and {len(metadatas)}"
            )
        for start in range(0, len(embeddings), self._ADD_CHUNK_SIZE):
            chunk_embeddings = embeddings[start:start + self._ADD_CHUNK_SIZE]
            chunk_metadatas = metadatas[start:start + self._ADD_CHUNK_SIZE]
            ids = []
            vectors = []
            documents = []
            stored_metadatas = []
            for offset, (embedding, metadata) in enumerate(zip(chunk_embeddings, chunk_metadatas)):
                if len(embedding) != self.embedding_dim:
                    raise ValueError(
                        f"embedding dimension {len(embedding)} does not match the ChromaDB "
                        f"collection dimension {self.embedding_dim}"
                    )
                index = self.current_id + offset
                ids.append(str(index))
                vectors.append(VectorDB._normalize_embedding(embedding).tolist())
                text = ""
                if isinstance(metadata, dict):
                    text = metadata.get("combined_text") or metadata.get("text") or ""
                documents.append(str(text))
                stored_metadatas.append(_chroma_metadata(metadata, index))
            self.collection.add(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=stored_metadatas,
            )
            self.current_id += len(ids)

    def search(self, query_embedding: list, top_k: int = 5) -> list:
        """Return the top-k records as ``{"index", "similarity", "metadata"}``, best first.

        ``index`` is the record's position in the indexed data, the same
        contract as the FAISS backend, and ``similarity`` is cosine
        similarity (ChromaDB cosine distance is 1 minus the similarity).
        """
        if top_k <= 0:
            return []
        if len(query_embedding) != self.embedding_dim:
            raise ValueError(
                f"query embedding dimension {len(query_embedding)} does not match the ChromaDB "
                f"collection dimension {self.embedding_dim}"
            )
        count = self.collection.count()
        if count == 0:
            raise NoDataFoundError("The ChromaDB collection is empty. Add embeddings before searching.")
        normalized_query = VectorDB._normalize_embedding(query_embedding).tolist()
        results = self.collection.query(
            query_embeddings=[normalized_query],
            n_results=min(int(top_k), count),
            include=["metadatas", "distances"],
        )
        found = []
        for record_id, distance, metadata in zip(
            results["ids"][0], results["distances"][0], results["metadatas"][0]
        ):
            metadata = dict(metadata or {})
            index = metadata.get("ragsearch_index", record_id)
            found.append(
                {
                    "index": int(index),
                    "similarity": 1.0 - float(distance),
                    "metadata": metadata,
                }
            )
        logger.info("ChromaDB search completed. Found %d results.", len(found))
        return found

    def query_raw(self, query_embedding: list, top_k: int = 5) -> dict:
        """Query the collection by embedding and return ChromaDB's raw result dict."""
        normalized_query = VectorDB._normalize_embedding(query_embedding).tolist()
        return self.collection.query(
            query_embeddings=[normalized_query],
            n_results=max(int(top_k), 1),
        )


def get_chromadb_collection(sqlite_path: str, collection_name: str):
    """Return the named collection from the ChromaDB store at ``sqlite_path``."""
    return _chromadb_client(sqlite_path).get_collection(collection_name)


def query_chromadb(sqlite_path: str, collection_name: str, query_text: str = None,
                   n_results: int = 5, query_embedding: list = None):
    """Query a ChromaDB collection and return ChromaDB's raw result dict.

    With ``query_embedding``, the collection is queried by vector, which is
    how collections indexed by ragsearch must be queried (they carry no
    ChromaDB embedding function). With only ``query_text``, the
    collection's own embedding function embeds the query, which suits
    collections created outside ragsearch with one attached.
    """
    collection = get_chromadb_collection(sqlite_path, collection_name)
    if query_embedding is not None:
        return collection.query(query_embeddings=[list(query_embedding)], n_results=n_results)
    if query_text is None:
        raise ValueError("query_chromadb needs query_text or query_embedding.")
    return collection.query(query_texts=[query_text], n_results=n_results)
