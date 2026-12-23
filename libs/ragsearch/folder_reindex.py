"""
Folder re-indexing with change detection: re-parse only what changed.

``setup(folder)`` already reuses cached embeddings for unchanged records
(ADR-0006, ADR-0016), but it re-parses every file on every call. This module
is the standalone layer above that: fingerprint the folder, diff it against
the previous manifest, and build the new engine from reused records plus
freshly parsed added or changed files.

    from ragsearch.folder_reindex import reindex_folder

    first = reindex_folder("contracts/", manifest_path="contracts.manifest.json",
                           llm_provider=None, embedding_provider=None)
    # ... files change ...
    second = reindex_folder("contracts/", manifest_path="contracts.manifest.json",
                            previous_engine=first.engine,
                            llm_provider=None, embedding_provider=None)
    print(second.changes.changed, second.diagnostics["parsed_files"])

The manifest is plain JSON: one entry per file with its SHA-256, size,
modification time, index status and record count. It holds fingerprints,
never document text, so it is safe to keep beside the folder or in version
control. Detection needs only the manifest. Reusing the parsed records of
unchanged files needs a record store: by default the previous engine in the
same process (``previous_engine=...``), or any object with
``load_records(source_path, fingerprint) -> list[dict] | None`` (a plain
callable with that signature works too). Without a store the change set is
still exact, but every candidate file is parsed again and the diagnostics
say so (``mode="full"``, ``reason="no_record_store"``) instead of pretending
the re-index was incremental.

That record store is the seam for a persistent index: when one lands, it
supplies records (and later vectors) by fingerprint from disk, and this
module's scan, diff and diagnostics plug in unchanged. The engine itself is
built through the same internal builder ``setup()`` uses, so provider
handling, chunking, the embedding cache and diagnostics match a plain
``setup(folder)`` call. Renamed files keep their parsed records; note their
embeddings are regenerated, because the embedding cache key includes the
source path (a persistent index keyed by content hash can drop that cost).

Limits, stated plainly: every candidate file is hashed on every scan, so a
folder of tiny text files may see little total speedup (hashing plus the
in-memory keyword index rebuild dominate); the win grows with parse cost
(PDF, DOCX) and embedding cost. There is no file watching. A parser change
(for example enabling LiteParse) is not detected: delete the manifest to
force a full re-parse. Record ids are positions in the whole index and
change when files are added or removed, as with ``setup(folder)``.
"""

import copy
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import pandas as pd

from .errors import NoDataFoundError
from .setup import (
    DOCUMENT_EXTENSIONS,
    _discover_folder_files,
    _finish_setup,
    _load_unstructured_data,
    _validate_glob_patterns,
    _validate_setup_options,
    import_chromadb,
)

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
MANIFEST_KIND = "ragsearch-folder-manifest"

_INDEXABLE_STATUSES = {"candidate", "success", "recovered_with_fallback"}
_KNOWN_STATUSES = _INDEXABLE_STATUSES | {"skipped"}
_KNOWN_SKIP_KINDS = {"", "discovery", "parse"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RECORD_COLUMNS = ["text", "metadata", "source_path", "parser_name"]

# setup() options reindex_folder() forwards to the engine builder. data_path,
# include, exclude and on_error are explicit parameters here, not options.
_SETUP_OPTION_NAMES = {
    "llm_api_key", "use_chromadb", "chromadb_sqlite_path", "chromadb_collection_name",
    "embeddings_dir", "chunking_strategy", "reranker", "candidate_k",
    "observability_max_events", "embedding_provider", "embedding_model_name",
    "embedding_api_key", "embedding_base_url", "embedding_cache_id",
    "llm_provider", "llm_model_name",
    "llm_base_url", "max_context_tokens", "search_mode", "whole_document_context",
    "max_embedding_tokens",
}


@dataclass(frozen=True)
class FolderChangeSet:
    """What changed between two folder manifests, from the index's point of view.

    Paths are folder-relative POSIX paths, sorted. ``added`` and ``removed``
    are index membership changes: a file that becomes hidden or filtered out
    is ``removed`` even though it still exists, and a previously skipped file
    that becomes a candidate is ``added``. A rename is a removed and an added
    path with identical content, paired deterministically; a rename plus an
    edit is an addition and a removal, because the content differs.
    ``touched`` files changed modification time but not content and are a
    subset of ``unchanged``. ``skipped`` lists every file the current scan
    skips (hidden, filtered, table, unsupported, or a carried parse
    failure); a file that fails parsing during a re-index is in that run's
    diagnostics ``skipped_files`` and in the next run's
    ``unchanged_skipped``.
    """

    added: Tuple[str, ...] = ()
    changed: Tuple[str, ...] = ()
    removed: Tuple[str, ...] = ()
    renamed: Tuple[Tuple[str, str], ...] = ()
    unchanged: Tuple[str, ...] = ()
    touched: Tuple[str, ...] = ()
    skipped: Tuple[str, ...] = ()
    unchanged_skipped: Tuple[str, ...] = ()
    removed_skipped: Tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        """True when the indexed content or membership changed."""
        return bool(self.added or self.changed or self.removed or self.renamed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "added": list(self.added),
            "changed": list(self.changed),
            "removed": list(self.removed),
            "renamed": [{"from": old, "to": new} for old, new in self.renamed],
            "unchanged": list(self.unchanged),
            "touched": list(self.touched),
            "skipped": list(self.skipped),
            "unchanged_skipped": list(self.unchanged_skipped),
            "removed_skipped": list(self.removed_skipped),
            "has_changes": self.has_changes,
        }

    def counts(self) -> Dict[str, int]:
        return {
            "added": len(self.added),
            "changed": len(self.changed),
            "removed": len(self.removed),
            "renamed": len(self.renamed),
            "unchanged": len(self.unchanged),
            "touched": len(self.touched),
            "skipped": len(self.skipped),
        }


@dataclass
class FolderReindexResult:
    """The new engine, the manifest to keep for next time, and what happened."""

    engine: Any
    manifest: Dict[str, Any]
    changes: FolderChangeSet
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class FolderRecordStore(Protocol):
    """Where reused records come from. The persistent-index seam.

    ``load_records`` returns the parsed records previously produced for
    ``source_path`` (dicts with text, metadata, source_path and parser_name,
    as in ``engine.data``), or None when the store has none. The fingerprint
    is the previous manifest entry for that path, so a store can key by
    content hash instead of by path.
    """

    def load_records(self, source_path: str, fingerprint: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        ...


class EngineRecordStore:
    """A record store backed by a previous engine's parsed records, in memory."""

    def __init__(self, engine):
        self._records: Dict[str, List[Dict[str, Any]]] = {}
        data = getattr(engine, "data", None)
        if data is None or not set(_RECORD_COLUMNS).issubset(getattr(data, "columns", [])):
            return
        for _, row in data.iterrows():
            record = {column: copy.deepcopy(row[column]) for column in _RECORD_COLUMNS}
            self._records.setdefault(str(record["source_path"]), []).append(record)

    def load_records(self, source_path, fingerprint=None):
        records = self._records.get(str(source_path))
        return copy.deepcopy(records) if records else None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _folder_path(folder) -> Path:
    if isinstance(folder, (str, os.PathLike)) and not isinstance(folder, Path):
        folder = Path(folder)
    if not isinstance(folder, Path):
        raise TypeError(f"folder must be a path (str or pathlib.Path), got {type(folder).__name__}")
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder: pass a folder of documents, or use setup() for one file")
    return folder


def scan_folder(folder, include=None, exclude=None) -> Dict[str, Any]:
    """Fingerprint a folder into a manifest dict, without parsing anything.

    Discovery matches ``setup(folder)`` exactly (recursive, hidden files
    skipped, include/exclude globs, documents only). Candidate files are
    hashed with SHA-256; files already known to be skipped are recorded with
    size and modification time only, so a large unsupported file in the
    folder is never read. The scan happens before any parsing in
    ``reindex_folder``, so a file changed mid-run is detected next time
    rather than recorded as indexed when it was not.
    """
    folder = _folder_path(folder)
    include_patterns = _validate_glob_patterns(include, "include")
    exclude_patterns = _validate_glob_patterns(exclude, "exclude")
    candidates, skipped = _discover_folder_files(folder, include_patterns, exclude_patterns)

    files: Dict[str, Dict[str, Any]] = {}
    for path, relative_posix in candidates:
        entry: Dict[str, Any] = {
            "sha256": None,
            "size": None,
            "mtime_ns": None,
            "status": "candidate",
            "skip_kind": "",
            "records": None,
            "selected_parser": "",
            "failure_reason": "",
        }
        try:
            stat = path.stat()
            entry["size"] = int(stat.st_size)
            entry["mtime_ns"] = int(stat.st_mtime_ns)
            entry["sha256"] = _hash_file(path)
        except OSError as exc:
            # Unreadable now; recorded as a parse-stage skip so a later scan
            # retries it once it can be hashed (the hash appearing is a change).
            entry["status"] = "skipped"
            entry["skip_kind"] = "parse"
            entry["failure_reason"] = f"{type(exc).__name__}: {exc}".replace(str(path), relative_posix)
        files[relative_posix] = entry
    for item in skipped:
        relative_posix = item["source_path"]
        entry = {
            "sha256": None,
            "size": None,
            "mtime_ns": None,
            "status": "skipped",
            "skip_kind": "discovery",
            "records": 0,
            "selected_parser": "",
            "failure_reason": item["failure_reason"],
        }
        try:
            stat = (folder / relative_posix).stat()
            entry["size"] = int(stat.st_size)
            entry["mtime_ns"] = int(stat.st_mtime_ns)
        except OSError:
            pass
        files[relative_posix] = entry

    return {
        "version": MANIFEST_VERSION,
        "kind": MANIFEST_KIND,
        "folder_name": folder.resolve().name or "folder",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "include": include_patterns,
        "exclude": exclude_patterns,
        "files": {path: files[path] for path in sorted(files)},
    }


def _validate_manifest(manifest, source: str = "manifest") -> Dict[str, Any]:
    """Check a manifest dict and return a normalized copy with defaults filled."""
    if not isinstance(manifest, dict):
        raise ValueError(f"Folder {source} must be a JSON object, got {type(manifest).__name__}")
    version = manifest.get("version")
    if version != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported folder {source} version: {version!r} (this ragsearch reads version "
            f"{MANIFEST_VERSION}). Delete the manifest to force a full re-index."
        )
    kind = manifest.get("kind")
    if kind is not None and kind != MANIFEST_KIND:
        raise ValueError(f"Folder {source} kind is {kind!r}, not {MANIFEST_KIND!r}; refusing to use it")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise ValueError(f"Folder {source} must carry a 'files' object mapping relative paths to fingerprints")
    files: Dict[str, Dict[str, Any]] = {}
    for path, entry in raw_files.items():
        if not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError(f"Folder {source} has an invalid file path: {path!r} (paths are folder-relative)")
        if not isinstance(entry, dict):
            raise ValueError(f"Folder {source} entry for {path!r} must be an object")
        sha256 = entry.get("sha256")
        if sha256 is not None and not (isinstance(sha256, str) and _SHA256_RE.match(sha256)):
            raise ValueError(f"Folder {source} entry for {path!r} has an invalid sha256: {sha256!r}")
        status = entry.get("status", "candidate")
        if status not in _KNOWN_STATUSES:
            raise ValueError(f"Folder {source} entry for {path!r} has an unknown status: {status!r}")
        skip_kind = entry.get("skip_kind", "discovery" if status == "skipped" else "")
        if skip_kind not in _KNOWN_SKIP_KINDS:
            raise ValueError(f"Folder {source} entry for {path!r} has an unknown skip_kind: {skip_kind!r}")
        for name in ("size", "mtime_ns", "records"):
            value = entry.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"Folder {source} entry for {path!r} has an invalid {name}: {value!r}")
        for name in ("selected_parser", "failure_reason"):
            if not isinstance(entry.get(name, ""), str):
                raise ValueError(f"Folder {source} entry for {path!r} has an invalid {name}")
        files[path] = {
            "sha256": sha256,
            "size": entry.get("size"),
            "mtime_ns": entry.get("mtime_ns"),
            "status": status,
            "skip_kind": skip_kind,
            "records": entry.get("records"),
            "selected_parser": entry.get("selected_parser", ""),
            "failure_reason": entry.get("failure_reason", ""),
        }
    normalized = dict(manifest)
    normalized["files"] = {path: files[path] for path in sorted(files)}
    return normalized


def _coerce_manifest(previous_manifest) -> Optional[Dict[str, Any]]:
    """A previous manifest as a dict, a path to a JSON file, or JSON text."""
    if previous_manifest is None:
        return None
    if isinstance(previous_manifest, dict):
        return _validate_manifest(previous_manifest, source="manifest")
    if isinstance(previous_manifest, (str, os.PathLike)):
        text = str(previous_manifest)
        if text.lstrip().startswith("{"):
            try:
                return _validate_manifest(json.loads(text), source="manifest")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Previous manifest is not valid JSON: {exc}") from exc
        return load_manifest(Path(previous_manifest))
    raise TypeError(
        "previous_manifest must be a manifest dict, a path to a manifest JSON file, or JSON text, "
        f"got {type(previous_manifest).__name__}"
    )


def load_manifest(path) -> Dict[str, Any]:
    """Load and validate a folder manifest JSON file. Corrupt input raises."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read folder manifest {path}: {exc}. Fix it, or delete it to force a full re-index."
        ) from exc
    return _validate_manifest(payload, source=f"manifest {path}")


def save_manifest(manifest: Dict[str, Any], path) -> Path:
    """Write a manifest as JSON, atomically, creating parent folders."""
    manifest = _validate_manifest(manifest, source="manifest")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def _is_indexable(entry: Dict[str, Any]) -> bool:
    return entry["status"] in _INDEXABLE_STATUSES


def _same_content(old: Dict[str, Any], new: Dict[str, Any]) -> bool:
    return old["sha256"] is not None and old["sha256"] == new["sha256"] and old["size"] == new["size"]


def diff_folder_manifests(previous: Dict[str, Any], current: Dict[str, Any]) -> FolderChangeSet:
    """Diff two manifests into added, changed, removed, renamed and unchanged.

    Pure and deterministic: no filesystem access, so it is exactly what
    ``reindex_folder`` acts on and what a persistent index would act on.
    Content identity is the SHA-256 (plus size); a modification-time change
    alone is ``touched``, not ``changed``, so copying a folder or touching
    files does not re-parse anything.
    """
    previous = _validate_manifest(previous, source="previous manifest")
    current = _validate_manifest(current, source="current manifest")
    old_files, new_files = previous["files"], current["files"]

    added: List[str] = []
    changed: List[str] = []
    removed: List[str] = []
    unchanged: List[str] = []
    touched: List[str] = []
    unchanged_skipped: List[str] = []
    removed_skipped: List[str] = []

    for path in sorted(set(old_files) | set(new_files)):
        old, new = old_files.get(path), new_files.get(path)
        if old is None:
            if _is_indexable(new):
                added.append(path)
            continue
        if new is None:
            if _is_indexable(old):
                removed.append(path)
            else:
                removed_skipped.append(path)
            continue
        if _is_indexable(old) and _is_indexable(new):
            if _same_content(old, new):
                unchanged.append(path)
                if old["mtime_ns"] != new["mtime_ns"]:
                    touched.append(path)
            else:
                changed.append(path)
        elif not _is_indexable(old) and _is_indexable(new):
            # A parse failure carried forward: same content, still skipped,
            # do not re-parse it every run. New content retries the parse.
            if old["skip_kind"] == "parse" and (
                _same_content(old, new) or (old["sha256"] is None and new["sha256"] is None)
            ):
                unchanged_skipped.append(path)
            elif old["skip_kind"] == "parse":
                changed.append(path)
            else:
                added.append(path)
        elif _is_indexable(old) and not _is_indexable(new):
            removed.append(path)
        else:
            unchanged_skipped.append(path)

    # Renames: a removed path and an added path with identical content.
    # Pair deterministically in path order; identical duplicates pair in
    # sorted order, which is arbitrary but stable and record-equivalent.
    renamed: List[Tuple[str, str]] = []
    removed_by_content: Dict[Tuple[str, Any], List[str]] = {}
    for path in removed:
        entry = old_files[path]
        if path not in new_files and entry["sha256"] is not None:
            removed_by_content.setdefault((entry["sha256"], entry["size"]), []).append(path)
    paired_removed, paired_added = set(), set()
    for path in added:
        entry = new_files[path]
        if path in old_files or entry["sha256"] is None:
            continue
        partners = removed_by_content.get((entry["sha256"], entry["size"]), [])
        while partners and partners[0] in paired_removed:
            partners.pop(0)
        if partners:
            old_path = partners.pop(0)
            renamed.append((old_path, path))
            paired_removed.add(old_path)
            paired_added.add(path)
    added = [path for path in added if path not in paired_added]
    removed = [path for path in removed if path not in paired_removed]

    skipped = sorted(
        {path for path, entry in new_files.items() if not _is_indexable(entry)}
        | set(unchanged_skipped)
    )
    return FolderChangeSet(
        added=tuple(sorted(added)),
        changed=tuple(sorted(changed)),
        removed=tuple(sorted(removed)),
        renamed=tuple(sorted(renamed)),
        unchanged=tuple(sorted(unchanged)),
        touched=tuple(sorted(touched)),
        skipped=tuple(skipped),
        unchanged_skipped=tuple(sorted(unchanged_skipped)),
        removed_skipped=tuple(sorted(removed_skipped)),
    )


def _empty_manifest() -> Dict[str, Any]:
    return {"version": MANIFEST_VERSION, "kind": MANIFEST_KIND, "files": {}}


def reindex_folder(folder, previous_manifest=None, *, previous_engine=None, record_store=None,
                   manifest_path=None, include=None, exclude=None, on_error="skip",
                   **setup_options) -> FolderReindexResult:
    """Index a folder, re-parsing only added or changed files when possible.

    Args:
        folder: Folder of documents, as in ``setup(folder)``.
        previous_manifest: The manifest from the last run, as a dict, a path
            to its JSON file, or JSON text. None means a first, full index.
        previous_engine: The engine from the last run; its parsed records are
            reused for unchanged, renamed and content-identical files.
        record_store: Alternative record source (see FolderRecordStore); a
            plain callable ``(source_path, fingerprint) -> records | None``
            also works. Takes precedence over ``previous_engine``. This is
            the seam a persistent index plugs into.
        manifest_path: When given and the file exists and
            ``previous_manifest`` is None, the previous manifest is loaded
            from it; after a successful index the new manifest is written
            there atomically. A failed index never overwrites it.
        include, exclude, on_error: As in ``setup(folder)``.
        **setup_options: The remaining ``setup()`` options (providers,
            embeddings_dir, chunking_strategy, max_embedding_tokens, and so
            on). ``max_embedding_tokens`` estimates over the whole indexed
            text, reused records included, exactly as ``setup(folder)`` does
            with a warm embedding cache.

    Returns:
        FolderReindexResult with the engine, the new manifest, the change
        set and diagnostics. The same diagnostics are attached to
        ``engine.ingestion_diagnostics["reindex"]``, and per-file entries to
        ``engine.ingestion_diagnostics["files"]``, matching ``setup(folder)``.

    Raises:
        NoDataFoundError: When no file gives any text, as in ``setup(folder)``.
        ValueError: For a corrupt or unsupported previous manifest, wrong
            options, or an unknown setup option.
    """
    total_started = perf_counter()
    folder = _folder_path(folder)
    unknown = sorted(set(setup_options) - _SETUP_OPTION_NAMES)
    if unknown:
        raise TypeError(
            f"reindex_folder() got unknown setup option(s): {', '.join(unknown)}. "
            f"Supported options: {', '.join(sorted(_SETUP_OPTION_NAMES))}."
        )
    # Fail on wrong options before hashing or parsing anything.
    _validate_setup_options(
        search_mode=setup_options.get("search_mode"),
        on_error=on_error,
        max_embedding_tokens=setup_options.get("max_embedding_tokens"),
        embedding_provider=setup_options.get("embedding_provider", "cohere"),
        embedding_model_name=setup_options.get("embedding_model_name"),
        embedding_api_key=setup_options.get("embedding_api_key"),
        embedding_base_url=setup_options.get("embedding_base_url"),
        use_chromadb=setup_options.get("use_chromadb", False),
        embedding_cache_id=setup_options.get("embedding_cache_id"),
    )

    if setup_options.get("use_chromadb"):
        # As in setup(): fail before hashing or parsing when the optional
        # extra or its required options are missing.
        import_chromadb()
        if not setup_options.get("chromadb_sqlite_path") or not setup_options.get("chromadb_collection_name"):
            raise ValueError("ChromaDB path and collection name must be provided when use_chromadb is True.")

    previous = _coerce_manifest(previous_manifest)
    if previous is None and manifest_path is not None and Path(manifest_path).exists():
        previous = load_manifest(manifest_path)

    scan_started = perf_counter()
    current = scan_folder(folder, include=include, exclude=exclude)
    scan_ms = (perf_counter() - scan_started) * 1000.0
    changes = diff_folder_manifests(previous if previous is not None else _empty_manifest(), current)

    store = record_store
    if store is None and previous_engine is not None:
        store = EngineRecordStore(previous_engine)
    if previous is None:
        mode, reason = "full", "no_previous_manifest"
    elif store is None:
        mode, reason = "full", "no_record_store"
    else:
        mode, reason = "incremental", ""

    # Content-addressed reuse: any candidate whose exact content (same hash,
    # size and suffix, so the same parser would read it) was indexed before
    # can reuse those records. That covers unchanged and renamed files, a
    # copy of an existing file, and an edit that makes a file identical to
    # another. Prefer the same path, then the rename source, then sorted order.
    reusable_by_content: Dict[Tuple[str, Any, str], List[str]] = {}
    if previous is not None and store is not None:
        for path in sorted(previous["files"]):
            entry = previous["files"][path]
            if _is_indexable(entry) and entry["sha256"] is not None:
                key = (entry["sha256"], entry["size"], PurePosixPath(path).suffix.lower())
                reusable_by_content.setdefault(key, []).append(path)
    rename_source = {new: old for old, new in changes.renamed}
    carried_skips = set(changes.unchanged_skipped)

    rows: List[Dict[str, Any]] = []
    file_diagnostics: List[Dict[str, Any]] = []
    parsed_files: List[str] = []
    reused_files: List[str] = []
    store_misses: List[str] = []
    reused_records = 0
    parsed_records = 0
    parse_ms = 0.0
    manifest_files = copy.deepcopy(current["files"])

    candidates = sorted(
        path for path, entry in current["files"].items() if _is_indexable(entry)
    )
    for relative_posix in candidates:
        entry = current["files"][relative_posix]
        if relative_posix in carried_skips:
            # Same content failed to parse last time; carry the failure
            # forward instead of paying the parse (and the warning) again.
            old = previous["files"][relative_posix]
            manifest_files[relative_posix].update(
                status="skipped", skip_kind="parse", records=0,
                selected_parser=old["selected_parser"], failure_reason=old["failure_reason"],
            )
            file_diagnostics.append({
                "source_path": relative_posix, "status": "skipped",
                "selected_parser": old["selected_parser"], "records": 0,
                "failure_reason": old["failure_reason"],
            })
            continue

        records = None
        reuse_source = None
        if store is not None and entry["sha256"] is not None:
            key = (entry["sha256"], entry["size"], PurePosixPath(relative_posix).suffix.lower())
            sources = list(reusable_by_content.get(key, []))
            sources.sort(key=lambda path: (path != relative_posix, path != rename_source.get(relative_posix), path))
            for source_path in sources:
                load = getattr(store, "load_records", None)
                loaded = load(source_path, previous["files"][source_path]) if load else store(
                    source_path, previous["files"][source_path]
                )
                if loaded:
                    for record in loaded:
                        if not isinstance(record, dict) or not set(_RECORD_COLUMNS).issubset(record):
                            raise ValueError(
                                f"Record store returned a malformed record for {source_path!r}: "
                                f"records need {', '.join(_RECORD_COLUMNS)}"
                            )
                    records = [
                        {column: copy.deepcopy(record[column]) for column in _RECORD_COLUMNS}
                        | {"source_path": relative_posix}
                        for record in loaded
                    ]
                    reuse_source = source_path
                    break
            if sources and records is None:
                store_misses.append(relative_posix)

        if records is not None:
            reused_files.append(relative_posix)
            reused_records += len(records)
            rows.extend(records)
            old_parser = previous["files"][reuse_source]["selected_parser"] if reuse_source else ""
            manifest_files[relative_posix].update(
                status="success", skip_kind="", records=len(records),
                selected_parser=old_parser, failure_reason="",
            )
            file_diagnostics.append({
                "source_path": relative_posix, "status": "success",
                "selected_parser": old_parser, "records": len(records), "failure_reason": "",
            })
            continue

        parsed_files.append(relative_posix)
        path = folder / relative_posix
        per_file = {"selected_parser": "", "status": "success", "failure_reason": ""}
        parse_started = perf_counter()
        try:
            frame = _load_unstructured_data(path, diagnostics=per_file)
        except Exception as exc:
            parse_ms += (perf_counter() - parse_started) * 1000.0
            if on_error == "raise":
                raise
            failure = f"{type(exc).__name__}: {exc}".replace(str(path), relative_posix)
            manifest_files[relative_posix].update(
                status="skipped", skip_kind="parse", records=0,
                selected_parser=per_file.get("selected_parser", ""), failure_reason=failure,
            )
            file_diagnostics.append({
                "source_path": relative_posix, "status": "skipped",
                "selected_parser": per_file.get("selected_parser", ""), "records": 0,
                "failure_reason": failure,
            })
            logger.warning("Skipping %s: %s", relative_posix, failure)
            continue
        parse_ms += (perf_counter() - parse_started) * 1000.0
        frame = frame.copy()
        frame["source_path"] = relative_posix
        frame_records = frame.to_dict("records")
        parsed_records += len(frame_records)
        rows.extend(frame_records)
        manifest_files[relative_posix].update(
            status=per_file.get("status", "success"), skip_kind="", records=len(frame_records),
            selected_parser=per_file.get("selected_parser", ""),
            failure_reason=per_file.get("failure_reason", ""),
        )
        file_diagnostics.append({
            "source_path": relative_posix,
            "status": per_file.get("status", "success"),
            "selected_parser": per_file.get("selected_parser", ""),
            "records": len(frame_records),
            "failure_reason": per_file.get("failure_reason", ""),
        })

    for relative_posix, entry in current["files"].items():
        if not _is_indexable(entry):
            file_diagnostics.append({
                "source_path": relative_posix, "status": "skipped",
                "selected_parser": entry["selected_parser"], "records": 0,
                "failure_reason": entry["failure_reason"],
            })
    file_diagnostics.sort(key=lambda item: item["source_path"])

    if not rows:
        if not current["files"]:
            raise NoDataFoundError(
                f"No documents found in folder: {folder} (the folder is empty). "
                "Pass a folder holding documents ("
                + ", ".join(sorted(DOCUMENT_EXTENSIONS))
                + "), or one file."
            )
        skipped = [item for item in file_diagnostics if item["status"] == "skipped"]
        shown = "; ".join(f"{item['source_path']} ({item['failure_reason']})" for item in skipped[:5])
        if len(skipped) > 5:
            shown += f"; and {len(skipped) - 5} more"
        raise NoDataFoundError(
            f"No documents could be indexed from {folder}: every file was skipped. {shown}. "
            "See ADR-0016: a folder index holds documents only, and hidden files are skipped."
        )

    data = pd.DataFrame(rows, columns=_RECORD_COLUMNS)
    skipped_count = sum(1 for item in file_diagnostics if item["status"] == "skipped")
    ingestion_diagnostics: Dict[str, Any] = {
        "source_path": str(folder),
        "selected_parser": ", ".join(sorted(
            {item["selected_parser"] for item in file_diagnostics if item["selected_parser"]}
        )),
        "status": "success_with_skips" if skipped_count else "success",
        "failure_reason": (
            f"{skipped_count} file(s) skipped; see ingestion_diagnostics['files']" if skipped_count else ""
        ),
        "kind": "folder",
        "files": file_diagnostics,
    }

    build_started = perf_counter()
    engine = _finish_setup(
        data,
        is_structured=False,
        file_name=folder.resolve().name or "folder",
        ingestion_diagnostics=ingestion_diagnostics,
        setup_started=total_started,
        on_error=on_error,
        **setup_options,
    )
    build_ms = (perf_counter() - build_started) * 1000.0

    manifest = dict(current)
    manifest["files"] = {path: manifest_files[path] for path in sorted(manifest_files)}
    manifest = _validate_manifest(manifest, source="manifest")
    if manifest_path is not None:
        save_manifest(manifest, manifest_path)

    diagnostics: Dict[str, Any] = {
        "mode": mode,
        "reason": reason,
        "changes": changes.to_dict(),
        "skipped_files": sorted(
            item["source_path"] for item in file_diagnostics if item["status"] == "skipped"
        ),
        "counts": {
            **changes.counts(),
            # Final skipped count, including files that failed parsing in
            # this run and so were candidates at scan time.
            "skipped": skipped_count,
            "candidates": len(candidates),
            "parsed_files": len(parsed_files),
            "reused_files": len(reused_files),
            "store_misses": len(store_misses),
        },
        "parsed_files": sorted(parsed_files),
        "reused_files": sorted(reused_files),
        "store_misses": sorted(store_misses),
        "records": {
            "total": int(len(data)),
            "reused": int(reused_records),
            "parsed": int(parsed_records),
        },
        "timings_ms": {
            "scan": round(scan_ms, 3),
            "parse": round(parse_ms, 3),
            "build": round(build_ms, 3),
            "total": round((perf_counter() - total_started) * 1000.0, 3),
        },
        "manifest_path": str(manifest_path) if manifest_path is not None else "",
    }
    engine.ingestion_diagnostics["reindex"] = diagnostics
    logger.info(
        "Folder re-index (%s): %d parsed, %d reused, %d added, %d changed, %d removed, %d renamed",
        mode, len(parsed_files), len(reused_files),
        len(changes.added), len(changes.changed), len(changes.removed), len(changes.renamed),
    )
    return FolderReindexResult(engine=engine, manifest=manifest, changes=changes, diagnostics=diagnostics)


__all__ = [
    "MANIFEST_KIND",
    "MANIFEST_VERSION",
    "EngineRecordStore",
    "FolderChangeSet",
    "FolderRecordStore",
    "FolderReindexResult",
    "diff_folder_manifests",
    "load_manifest",
    "reindex_folder",
    "save_manifest",
    "scan_folder",
]
