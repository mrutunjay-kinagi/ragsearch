"""
Persistent index cache: save a built index to disk and reload it (ADR-0017).

Opt-in through ``setup(..., cache_dir=...)``. Without it nothing here runs and
setup() behaves exactly as before. With it, a cold setup() writes the parsed
records, the chunked index records, the BM25 postings and (for an embedded
engine) the embedding vectors into the cache directory, and a later setup()
over unchanged sources reloads them instead of parsing, chunking, tokenizing
and embedding again. That is the MCP server restart case: the same folder,
served again, should not pay the full indexing cost every time.

A cache entry is two files in the cache directory, named after the source
identity (one slot per source set):

- ``<label>-<digest>.json``: the versioned manifest, two JSON lines. The
  header line holds the format version, the source fingerprint (each
  candidate file's path, size and modification time), the indexing
  configuration that produced the index, and a SHA-256 checksum of the
  payload line. The payload line holds the ingestion diagnostics, the parsed
  frame, the chunked index frame and the BM25 state. A stale check reads
  only the header, so it never parses the stored records to discover the
  sources changed.
- ``<label>-<digest>.vectors.npy``: the embedding vectors, float32, only for
  an embedded engine. A NumPy file rather than JSON floats, which would be
  several times larger and slower to parse at Cohere dimensions. It is loaded
  with ``allow_pickle=False``.

No pickle anywhere: a cache directory can be shared or copied, and loading it
must never execute code. The manifest carries a SHA-256 checksum over its
payload and over the vectors file, so a truncated, tampered or half-replaced
entry is detected and rebuilt rather than served. Writes go to a temporary
file in the same directory and are moved into place with ``os.replace``,
vectors first and the manifest last, so the manifest is the commit point: a
crash mid-save leaves either the old entry or a checksum mismatch, both of
which rebuild cleanly.

Invalidation is by fingerprint, not by age. Any candidate file added,
removed, resized or touched (modification time changed), any skipped file
added or removed, and any indexing configuration change (chunking, embedding
provider or model, include/exclude, on_error, parser environment, ragsearch
version) is a miss with a named reason in the ingestion diagnostics, and the
index is rebuilt and the entry overwritten. The known limit of a size and
modification-time fingerprint: an edit that preserves both (for example
``touch -r`` after editing, or a filesystem with coarse timestamps) is not
detected. Delete the cache entry to force a rebuild.

A cache problem never fails setup(): a corrupt entry, an unwritable cache
directory or a frame the JSON format cannot represent all fall back to a
normal cold build, with the reason logged and reported in
``engine.ingestion_diagnostics["index_cache"]``.
"""

import base64
import hashlib
import json
import logging
import math
import os
import re
import secrets
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .lexical import BM25Index

logger = logging.getLogger(__name__)

# Bump when the stored shape changes. An entry written by another version is
# a miss with a named reason, never a best-effort read. Version 2 adds the
# multi-source source list and each named table's own frame (ADR-0019), so a
# cache hit restores query_table's tables with their columns and dtypes, not
# a reconstruction from the unified search frame. Version 1 entries are a
# named miss and are rebuilt and overwritten in place.
INDEX_CACHE_FORMAT_VERSION = 2


class IndexCacheError(Exception):
    """The index cache cannot be read or written; setup() falls back to a cold build."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key_stem(label: str, kind: str, identity_paths: Sequence[Path]) -> str:
    """The file stem for one source set's cache entry.

    The identity is the kind plus the resolved source paths in order (the
    folder itself, the listed files, or the one file), so two corpora sharing
    a cache directory get separate entries, and the same corpus reached by a
    relative and an absolute path gets one. Indexing configuration is not
    part of the identity: a configuration change overwrites the same slot,
    so stale entries do not accumulate.
    """
    identity = {"kind": kind, "paths": [str(Path(path).resolve()) for path in identity_paths]}
    digest = _sha256_text(_canonical_json(identity))[:24]
    safe_label = re.sub(r"[^A-Za-z0-9._-]+", "-", str(label)).strip("-.")[:40] or "index"
    return f"{safe_label}-{digest}"


def fingerprint_files(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    """Each candidate file's absolute path, size and modification time.

    Paths arrive absolute (the caller resolves the folder or file once, not
    every candidate). Raises OSError when a file cannot be stat'ed (it
    vanished mid-setup); the caller treats that as no cache and lets the
    cold path report it.
    """
    fingerprint = []
    for path in paths:
        stat = Path(path).stat()
        fingerprint.append(
            {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        )
    return fingerprint


def fingerprint_digest(files: Sequence[Dict[str, Any]], skipped: Sequence, config: Dict[str, Any]) -> str:
    """One digest over the source fingerprint and the indexing configuration."""
    return _sha256_text(_canonical_json({"files": list(files), "skipped": list(skipped), "config": config}))


# --- Frame codec -------------------------------------------------------------------------------
# A frame is stored as columns, dtype names, index labels and rows of JSON values. Values JSON
# cannot hold natively (NaN, timestamps, bytes, nested metadata) are tagged dicts. Anything else
# raises IndexCacheError at save time, so an exotic frame is simply not cached instead of being
# restored wrong.

_TAG = "$ragsearch_type"


def _encode_value(value: Any, column: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {_TAG: "float", "value": "nan"}
        if math.isinf(value):
            return {_TAG: "float", "value": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, dict):
        return {str(key): _encode_value(item, column) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item, column) for item in value]
    # NumPy and pandas scalars unwrap to Python scalars.
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (str, bytes)):
        try:
            return _encode_value(item(), column)
        except (TypeError, ValueError):
            pass
    if isinstance(value, datetime):
        return {_TAG: "timestamp", "value": value.isoformat()}
    if isinstance(value, date):
        return {_TAG: "date", "value": value.isoformat()}
    if isinstance(value, (bytes, bytearray)):
        return {_TAG: "bytes", "value": base64.b64encode(bytes(value)).decode("ascii")}
    # pandas missing markers (NaT, NA) have no JSON form; NaN is the closest restore.
    if value is pd.NaT or value is pd.NA:
        return {_TAG: "float", "value": "nan"}
    raise IndexCacheError(
        f"column {column!r} holds a {type(value).__name__} value, which the index cache "
        "cannot store; the index was built but not cached"
    )


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        tag = value.get(_TAG)
        if tag == "float":
            return float(value["value"])
        if tag == "timestamp":
            return pd.Timestamp(value["value"])
        if tag == "date":
            return date.fromisoformat(value["value"])
        if tag == "bytes":
            return base64.b64decode(value["value"].encode("ascii"))
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def encode_frame(frame: pd.DataFrame) -> Dict[str, Any]:
    columns = [str(column) for column in frame.columns]
    rows = [
        [_encode_value(value, column) for value, column in zip(row, columns)]
        for row in frame.itertuples(index=False, name=None)
    ]
    return {
        "columns": columns,
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "index": [_encode_value(label, "<index>") for label in frame.index.tolist()],
        "rows": rows,
    }


def decode_frame(payload: Any, name: str) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise IndexCacheError(f"the cached {name} frame is not an object")
    columns = payload.get("columns")
    dtypes = payload.get("dtypes")
    rows = payload.get("rows")
    index = payload.get("index")
    if (
        not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
        or not isinstance(dtypes, list)
        or len(dtypes) != len(columns)
        or not isinstance(rows, list)
        or not isinstance(index, list)
        or len(index) != len(rows)
    ):
        raise IndexCacheError(f"the cached {name} frame has an unexpected shape")
    decoded_rows = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise IndexCacheError(f"the cached {name} frame has a row of the wrong width")
        decoded_rows.append([_decode_value(value) for value in row])
    frame = pd.DataFrame(decoded_rows, columns=columns)
    frame.index = pd.Index([_decode_value(label) for label in index])
    for column, dtype in zip(columns, dtypes):
        if dtype == "object":
            continue
        try:
            frame[column] = frame[column].astype(dtype)
        except (TypeError, ValueError) as exc:
            raise IndexCacheError(
                f"the cached {name} column {column!r} cannot be restored as {dtype}: {exc}"
            ) from exc
    return frame


# --- Save and load -----------------------------------------------------------------------------


def _dedupe_index_text(data: pd.DataFrame, index_data: pd.DataFrame):
    """Drop the whole-document text repeated on every chunk record, when provably identical.

    A chunked document index carries the full document in ``text`` on each of
    its chunk rows (whole-document context reads it there), which multiplies
    the cache size by the chunks per document. When every chunk row's text
    equals its source record's text in the parsed frame, the stored index
    frame omits the column and load puts it back. Returns
    ``(frame_to_store, text_column_position)`` with position -1 when the
    column is stored as-is.
    """
    if not {"text", "source_record_id"} <= set(index_data.columns) or "text" not in data.columns:
        return index_data, -1
    if not data.index.is_unique:
        return index_data, -1
    source_text = dict(zip(data.index.tolist(), data["text"].tolist()))
    for record_id, text in zip(index_data["source_record_id"].tolist(), index_data["text"].tolist()):
        if source_text.get(record_id) != text:
            return index_data, -1
    position = list(index_data.columns).index("text")
    return index_data.drop(columns=["text"]), position


def _restore_index_text(data: pd.DataFrame, index_data: pd.DataFrame, position: int) -> pd.DataFrame:
    if position < 0:
        return index_data
    if "source_record_id" not in index_data.columns or "text" not in data.columns:
        raise IndexCacheError("the cached index records cannot restore their document text")
    source_text = dict(zip(data.index.tolist(), data["text"].tolist()))
    try:
        texts = [source_text[record_id] for record_id in index_data["source_record_id"].tolist()]
    except KeyError as exc:
        raise IndexCacheError(
            f"the cached index records name source record {exc.args[0]!r}, which the cached data does not hold"
        ) from exc
    restored = index_data.copy()
    restored.insert(min(position, len(restored.columns)), "text", texts)
    return restored


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_index_cache(
    cache_dir: Path,
    stem: str,
    *,
    files: List[Dict[str, Any]],
    skipped: List,
    config: Dict[str, Any],
    file_name: str,
    is_structured: bool,
    ingestion_diagnostics: Dict[str, Any],
    data: pd.DataFrame,
    index_data: pd.DataFrame,
    lexical_index: BM25Index,
    vectors: Optional[Any],
    sources: Optional[List[Dict[str, Any]]] = None,
    tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[Path, int]:
    """Write one cache entry; return ``(manifest_path, total_bytes)``.

    ``vectors`` is a 2-D NumPy array (one row per index record) or None for an
    embedding-free engine. Raises IndexCacheError or OSError when the entry
    cannot be written; the caller logs it and keeps the built engine.
    """
    stored_index_data, text_position = _dedupe_index_text(data, index_data)
    payload: Dict[str, Any] = {
        "file_name": file_name,
        "is_structured": bool(is_structured),
        "ingestion_diagnostics": ingestion_diagnostics,
        "data": encode_frame(data),
        "index_data": encode_frame(stored_index_data),
        "index_text_position": text_position,
        "bm25": lexical_index.to_state(),
        "sources": sources or [],
        "tables": {
            name: encode_frame(frame) for name, frame in (tables or {}).items()
        },
        "embedding_dim": None,
        "vectors_file": None,
        "vectors_sha256": None,
    }
    total_bytes = 0
    if vectors is not None:
        import io

        import numpy as np

        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(index_data):
            raise IndexCacheError(
                f"the embedding vectors have shape {array.shape}, which does not match "
                f"{len(index_data)} index records; the index was built but not cached"
            )
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        vectors_bytes = buffer.getvalue()
        vectors_name = f"{stem}.vectors.npy"
        # Vectors first, manifest last: the manifest is the commit point, and its
        # checksum covers the vectors, so a crash between the two is detected.
        _atomic_write_bytes(cache_dir / vectors_name, vectors_bytes)
        total_bytes += len(vectors_bytes)
        payload["embedding_dim"] = int(array.shape[1])
        payload["vectors_file"] = vectors_name
        payload["vectors_sha256"] = hashlib.sha256(vectors_bytes).hexdigest()
    payload_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header = {
        "format_version": INDEX_CACHE_FORMAT_VERSION,
        "fingerprint": {
            "files": files,
            "skipped": skipped,
            "config": config,
            "digest": fingerprint_digest(files, skipped, config),
        },
        "checksum": hashlib.sha256(payload_bytes).hexdigest(),
    }
    manifest_bytes = (
        json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        + b"\n"
        + payload_bytes
    )
    manifest_path = cache_dir / f"{stem}.json"
    _atomic_write_bytes(manifest_path, manifest_bytes)
    total_bytes += len(manifest_bytes)
    return manifest_path, total_bytes


def _load_vectors(cache_dir: Path, payload: Dict[str, Any], expected_records: int):
    vectors_name = payload.get("vectors_file")
    if vectors_name is None:
        return None
    if not isinstance(vectors_name, str) or Path(vectors_name).name != vectors_name:
        raise IndexCacheError("the cached vectors file name is not a plain file name")
    vectors_path = cache_dir / vectors_name
    try:
        vectors_bytes = vectors_path.read_bytes()
    except OSError as exc:
        raise IndexCacheError(f"the cached vectors file cannot be read: {exc}") from exc
    if hashlib.sha256(vectors_bytes).hexdigest() != payload.get("vectors_sha256"):
        raise IndexCacheError("the cached vectors file does not match its checksum")
    import io

    import numpy as np

    try:
        array = np.load(io.BytesIO(vectors_bytes), allow_pickle=False)
    except Exception as exc:
        raise IndexCacheError(f"the cached vectors file is corrupt: {exc}") from exc
    embedding_dim = payload.get("embedding_dim")
    if (
        array.ndim != 2
        or array.shape[0] != expected_records
        or not isinstance(embedding_dim, int)
        or array.shape[1] != embedding_dim
        or embedding_dim < 1
    ):
        raise IndexCacheError(
            f"the cached vectors have shape {array.shape}, which does not match "
            f"{expected_records} index records of dimension {embedding_dim}"
        )
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all() or not np.linalg.norm(array, axis=1).all():
        raise IndexCacheError("the cached vectors hold a non-finite or zero vector")
    return array


def load_index_cache(
    cache_dir: Path,
    stem: str,
    *,
    files: List[Dict[str, Any]],
    skipped: List,
    config: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], str, Path]:
    """Load a cache entry when it matches the current sources and configuration.

    Returns ``(entry, reason, manifest_path)``. ``entry`` is None on a miss,
    with ``reason`` naming why (no entry, sources changed, configuration
    changed, corrupt, unsupported format version); on a hit ``reason`` is
    empty and the entry holds the restored frames, BM25 index, vectors (or
    None) and the stored diagnostics. Never raises for a bad entry: a cache
    problem is a rebuild, not a failed setup().
    """
    manifest_path = cache_dir / f"{stem}.json"
    try:
        raw = manifest_path.read_bytes()
    except FileNotFoundError:
        return None, "no cache entry for these sources", manifest_path
    except OSError as exc:
        return None, f"the cache entry cannot be read ({exc})", manifest_path
    header_bytes, separator, payload_bytes = raw.partition(b"\n")
    if not separator or not payload_bytes:
        return None, "the cache entry is corrupt (no header and payload lines)", manifest_path
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"the cache entry is corrupt (header is not valid JSON: {exc})", manifest_path
    if not isinstance(header, dict):
        return None, "the cache entry is corrupt (header is not a JSON object)", manifest_path
    version = header.get("format_version")
    if version != INDEX_CACHE_FORMAT_VERSION:
        return (
            None,
            f"the cache entry format version {version!r} is not supported by this "
            f"ragsearch (version {INDEX_CACHE_FORMAT_VERSION}); it will be rebuilt",
            manifest_path,
        )
    fingerprint = header.get("fingerprint")
    if not isinstance(fingerprint, dict):
        return None, "the cache entry is corrupt (no fingerprint)", manifest_path
    changed = []
    if fingerprint.get("files") != files or fingerprint.get("skipped") != skipped:
        changed.append("the source files changed since the index was cached")
    if fingerprint.get("config") != config:
        changed.append("the indexing configuration changed since the index was cached")
    if changed:
        return None, " and ".join(changed), manifest_path
    if header.get("checksum") != hashlib.sha256(payload_bytes).hexdigest():
        return None, "the cache entry is corrupt (checksum mismatch)", manifest_path
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"the cache entry is corrupt (payload is not valid JSON: {exc})", manifest_path
    if not isinstance(payload, dict):
        return None, "the cache entry is corrupt (payload is not a JSON object)", manifest_path
    try:
        data = decode_frame(payload.get("data"), "data")
        index_data = _restore_index_text(
            data,
            decode_frame(payload.get("index_data"), "index"),
            payload.get("index_text_position", -1)
            if isinstance(payload.get("index_text_position", -1), int)
            else -1,
        )
        if data.empty or index_data.empty:
            raise IndexCacheError("the cached index holds no records")
        if "combined_text" not in index_data.columns:
            raise IndexCacheError("the cached index records have no combined_text column")
        lexical_index = BM25Index.from_state(payload.get("bm25"))
        if len(lexical_index) != len(index_data):
            raise IndexCacheError(
                f"the cached keyword index holds {len(lexical_index)} records, "
                f"the cached index holds {len(index_data)}"
            )
        vectors = _load_vectors(cache_dir, payload, len(index_data))
        embedded = config.get("embedding") is not None
        if embedded and vectors is None:
            raise IndexCacheError("the cache entry holds no embedding vectors")
        if not embedded and vectors is not None:
            raise IndexCacheError("the cache entry holds embedding vectors for an embedding-free index")
        diagnostics = payload.get("ingestion_diagnostics")
        if not isinstance(diagnostics, dict):
            raise IndexCacheError("the cached ingestion diagnostics are missing")
        sources = payload.get("sources") or []
        if not isinstance(sources, list) or not all(isinstance(item, dict) for item in sources):
            raise IndexCacheError("the cached source list is malformed")
        stored_tables = payload.get("tables") or {}
        if not isinstance(stored_tables, dict):
            raise IndexCacheError("the cached tables are malformed")
        tables = {
            str(name): decode_frame(frame, f"table {name}")
            for name, frame in stored_tables.items()
        }
    except IndexCacheError as exc:
        return None, f"the cache entry is corrupt ({exc})", manifest_path
    except Exception as exc:  # a malformed entry must rebuild, never fail setup()
        return None, f"the cache entry is corrupt ({type(exc).__name__}: {exc})", manifest_path
    entry = {
        "data": data,
        "index_data": index_data,
        "lexical_index": lexical_index,
        "vectors": vectors,
        "embedding_dim": payload.get("embedding_dim"),
        "file_name": payload.get("file_name") or "",
        "is_structured": bool(payload.get("is_structured")),
        "ingestion_diagnostics": diagnostics,
        "sources": sources,
        "tables": tables,
        "fingerprint_digest": fingerprint.get("digest", ""),
    }
    return entry, "", manifest_path
