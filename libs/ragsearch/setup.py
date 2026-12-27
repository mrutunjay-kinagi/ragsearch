"""
This module contains the setup function for the RAG search engine.

Supports both FAISS and ChromaDB as vector database backends.

Example usage (FAISS, default):
    from ragsearch import setup
    engine = setup(data_path, llm_api_key)

Example usage (embedding-free, keyword and grep only, no key and no model):
    engine = setup(data_path, llm_provider=None, embedding_provider=None)

The default embedding and LLM provider is Cohere, whose SDK is an optional
extra: pip install 'ragsearch[cohere]'. Without it, a default setup() call
raises MissingOptionalDependencyError naming that command; the embedding-free
mode above and the other providers (openai, ollama, sentence_transformers
embeddings) do not need it.

Example usage (ChromaDB):
    engine = setup(
        data_path,
        llm_api_key,
        use_chromadb=True,
        chromadb_sqlite_path="chroma_data",
        chromadb_collection_name="your_collection_name"
    )

A folder of documents, or a list of document paths, builds one engine over
all of them (ADR-0016): ``setup("contracts/")`` or
``setup(["a.pdf", "b.docx"])``. A list can also mix documents, folders and
tables (ADR-0019): ``setup(["contracts/", "claims.csv", "regions.csv"])``
puts several tables behind one engine and tool set, joinable by SQL name.
Tables inside a folder alone are still skipped and reported; name the table
in the list to index it.

With ``cache_dir=...`` the built index is saved to that directory and reloaded
on a later setup() over unchanged sources, skipping parsing, chunking,
tokenizing and embedding (ADR-0017). It is opt-in: without it, nothing is
written except the embedding manifest an embedded engine already keeps.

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
from typing import Optional, Sequence, Union
import pandas as pd
from .engine import DEFAULT_MAX_CONTEXT_TOKENS, RagSearchEngine, estimate_tokens, source_glob_matches
from .lexical import validate_search_mode
from ._optional import import_cohere_client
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
from .embedding_models import (
    create_embedding_model,
    infer_embedding_dimension,
    validate_embedding_cache_id,
)
from .llm_clients import create_llm_client
from .parsers import FallbackParser, LiteParseAdapter, get_parser
from .chunking import (
    ChunkingStrategy,
    RowChunkingStrategy,
    default_unstructured_chunking_strategy,
    describe_chunking_strategy,
)
from .index_cache import (
    INDEX_CACHE_FORMAT_VERSION,
    IndexCacheError,
    cache_key_stem,
    fingerprint_digest,
    fingerprint_files,
    load_index_cache,
    save_index_cache,
)
from .reranking import Reranker
from .vector_db import ChromaVectorDB, VectorDB, import_chromadb

# Injection point for tests and the offline packaging check, which replace this
# with a fake client class. None (the normal case) means: import the real Cohere
# SDK lazily, only when a Cohere provider is actually selected, so importing
# ragsearch never needs the optional 'cohere' extra.
CohereClient = None


# File types loaded directly via pandas (no parser dispatch needed)
STRUCTURED_EXTENSIONS = {".csv", ".json", ".parquet", ".pq"}
# Document types a folder or a list of paths may hold (ADR-0016): what the
# built-in parser reads, plus the extra types LiteParse reads when a lit
# executable is available (without one they are skipped with that reason).
DOCUMENT_EXTENSIONS = frozenset(FallbackParser.SUPPORTED_SUFFIXES | LiteParseAdapter.SUPPORTED_SUFFIXES)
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
            ". The PDF has no extractable text. If it is a scan or photos of pages, it has no text layer. "
            "Install LiteParse (`npm i -g @llamaindex/liteparse@2.15.0`) so ragsearch can OCR it, "
            "or run OCR on it first (for example `ocrmypdf scan.pdf scan-ocr.pdf`) and index the result."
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


# --- A folder of documents, or a list of paths, as one index (ADR-0016) -----------------------------

PathInput = Union[str, os.PathLike]


def _validate_glob_patterns(patterns, name: str) -> list:
    """``include``/``exclude`` as a list of glob pattern strings (one string is one pattern)."""
    if patterns is None:
        return []
    if isinstance(patterns, str):
        patterns = [patterns]
    try:
        patterns = list(patterns)
    except TypeError:
        raise TypeError(f"{name} must be a glob pattern or a list of glob patterns") from None
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{name} patterns must be non-empty strings, got {pattern!r}")
    return patterns


def _glob_matches(relative_path: str, pattern: str) -> bool:
    """True when a folder-relative POSIX path matches a glob pattern.

    ``**/*.pdf`` matches at any depth, ``*.pdf`` at the top level only, and a
    pattern with no slash also matches a file name at any depth, so
    ``include=["*.pdf"]`` reads as "the PDFs" rather than "the top-level PDFs".
    Matching is case-insensitive on the suffix, like the parser dispatch.
    """
    return source_glob_matches(relative_path.lower(), pattern.lower())


def _is_hidden(relative_path: Path) -> bool:
    return any(part.startswith(".") for part in relative_path.parts)


def _discover_folder_files(folder: Path, include: list, exclude: list, skip_dir=None) -> tuple:
    """Every file under ``folder``, recursively, in a deterministic order.

    Returns ``(candidates, skipped)``: candidate ``(path, relative_path)``
    pairs to try to index, and diagnostics entries for files already known
    to be skipped (hidden, filtered out, a table, or an unsupported type).
    Symlinked directories are not followed, so a link cannot pull in a tree
    outside the folder or loop forever.
    """
    candidates = []
    skipped = []
    found = []
    # The persistent index cache (ADR-0017) may live inside the indexed folder
    # (contracts/.ragsearch-cache); its files are not documents and must not
    # enter the index, the diagnostics or the cache fingerprint, or the cache
    # would invalidate itself on every save.
    skip_resolved = Path(skip_dir).resolve() if skip_dir is not None else None
    folder_text = str(folder)
    for root, dir_names, file_names in os.walk(folder, followlinks=False):
        if skip_resolved is not None:
            dir_names[:] = [
                name for name in dir_names if (Path(root) / name).resolve() != skip_resolved
            ]
        dir_names.sort()
        # The relative directory as a POSIX prefix, from the walk root string:
        # Path.relative_to per file was a measurable share of folder startup.
        relative_dir = root[len(folder_text):].strip(os.sep).replace(os.sep, "/")
        for file_name in sorted(file_names):
            relative_posix = f"{relative_dir}/{file_name}" if relative_dir else file_name
            found.append((relative_posix, Path(root) / file_name))
    # Deterministic ordering by relative path, whatever the filesystem gave.
    found.sort(key=lambda item: item[0])
    for relative_posix, path in found:
        relative = Path(relative_posix)
        reason = ""
        if _is_hidden(relative):
            reason = "hidden file or directory"
        elif include and not any(_glob_matches(relative_posix, pattern) for pattern in include):
            reason = "does not match include"
        elif any(_glob_matches(relative_posix, pattern) for pattern in exclude):
            reason = "matches exclude"
        elif path.suffix.lower() in STRUCTURED_EXTENSIONS:
            reason = (
                "table file: a folder index holds documents only; name the table "
                "in a list with the folder to index both: setup([folder, table])"
            )
        elif path.suffix.lower() not in DOCUMENT_EXTENSIONS:
            reason = f"unsupported file type: {path.suffix or '(no extension)'}"
        if reason:
            skipped.append({
                "source_path": relative_posix,
                "status": "skipped",
                "selected_parser": "",
                "records": 0,
                "failure_reason": reason,
            })
        else:
            candidates.append((path, relative_posix))
    return candidates, skipped


# SQL table names a multi-source index must not hand out as a file's own name:
# "data" is the single-table name and the alias when exactly one table sits
# beside documents (ADR-0019), so a data.csv in a multi-source list becomes
# data_2 rather than shadowing the alias rule.
_RESERVED_TABLE_NAMES = {"data"}
# DuckDB reserved words that would need quoting as a table name; a file with
# one of these stems gets a _table suffix instead (order.csv -> order_table).
# Kept small and explicit: the full DuckDB list lives behind the sql extra,
# and setup() must name tables without it.
_SQL_RESERVED_WORDS = frozenset({
    "all", "analyse", "analyze", "and", "any", "array", "as", "asymmetric",
    "authorization", "binary", "both", "case", "cast", "check", "collate",
    "collation", "column", "constraint", "create", "cross", "current_catalog",
    "current_date", "current_role", "current_time", "current_timestamp",
    "current_user", "default", "deferrable", "do", "else", "end", "except",
    "false", "fetch", "for", "foreign", "freeze", "from", "full", "grant",
    "group", "having", "ilike", "in", "initially", "inner", "intersect",
    "into", "is", "isnull", "join", "lateral", "leading", "left", "like",
    "limit", "localtime", "localtimestamp", "natural", "not", "notnull",
    "null", "offset", "on", "only", "or", "order", "outer", "overlaps",
    "placing", "primary", "references", "returning", "right", "select",
    "session_user", "similar", "some", "symmetric", "table", "tablesample",
    "then", "to", "trailing", "true", "union", "unique", "user", "using",
    "variadic", "verbose", "when", "where", "window", "with",
})


def _table_name_for(path: Path, taken: set) -> str:
    """The deterministic SQL table name for one table file (ADR-0019).

    The file stem, lower-cased, with every run of characters outside
    ``[a-z0-9_]`` folded to one underscore. A stem that starts with a digit
    gets a ``t_`` prefix, an empty stem becomes ``table``, a reserved word
    (or ``data``) gets a ``_table`` or ``_2`` suffix, and a name already
    taken by an earlier table in the list gets ``_2``, ``_3`` and so on in
    list order, skipping names other files already claimed. The same list
    therefore always names its tables the same way.
    """
    stem = re.sub(r"[^a-z0-9_]+", "_", path.stem.lower()).strip("_")
    stem = re.sub(r"_+", "_", stem)[:60].strip("_")
    if not stem:
        stem = "table"
    if stem[0].isdigit():
        stem = f"t_{stem}"
    if stem in _SQL_RESERVED_WORDS:
        stem = f"{stem}_table"
    name = stem
    suffix = 2
    while name in taken or name in _RESERVED_TABLE_NAMES:
        name = f"{stem}_{suffix}"
        suffix += 1
    taken.add(name)
    return name


def _display_base(entries: Sequence[Path]) -> Optional[Path]:
    """The folder multi-source display paths are relative to (ADR-0019).

    The common parent of the explicit entries: a file contributes its parent
    folder, a folder contributes its parent too, so the folder's own name
    stays in its files' display paths (``contracts/a.txt`` beside
    ``claims.csv``). Relative to that base every source is unambiguous,
    including two files with the same name in different folders, without
    printing the whole local path. None when the entries share no base
    (different Windows drives); display paths then fall back to the paths
    as given.
    """
    parents = [str(entry.resolve().parent) for entry in entries]
    try:
        return Path(os.path.commonpath(parents))
    except ValueError:
        return None


def _display_path(path: Path, base: Optional[Path]) -> str:
    if base is None:
        return str(path)
    return path.resolve().relative_to(base).as_posix()


def _candidate(path: Path, display: str, kind: str = "document", table_name: str = "") -> dict:
    return {"path": path, "display": display, "kind": kind, "table_name": table_name}


def _resolve_document_inputs(data_path, include: list, exclude: list, skip_dir=None,
                             on_error: str = "skip") -> Optional[dict]:
    """Classify ``data_path``: None for a single file, else the multi-file plan.

    A directory, or a list/tuple of paths, is a collection. The historical
    shapes keep their exact behaviour (ADR-0016): a folder of documents, and
    a list of document paths reported as given, where a missing, unsupported
    or duplicated entry raises. A list that names a folder or a table is a
    multi-source index (ADR-0019): documents, folders and tables mix, display
    paths are relative to the entries' common parent, tables get SQL names,
    and a missing or unsupported explicit entry follows ``on_error`` (skipped
    and reported, or raised). The plan carries the candidate files in
    indexing order, the files already known to be skipped, and the label the
    engine and its embedding cache are named after. A single file keeps the
    historical path through setup() untouched.
    """
    if isinstance(data_path, (list, tuple)):
        return _resolve_list_inputs(data_path, include, exclude, skip_dir, on_error)
    if isinstance(data_path, Path) and data_path.is_dir():
        candidates, skipped = _discover_folder_files(data_path, include, exclude, skip_dir=skip_dir)
        return {
            "kind": "folder",
            "source_path": str(data_path),
            "label": data_path.resolve().name or "folder",
            "candidates": [_candidate(path, relative) for path, relative in candidates],
            "skipped": skipped,
            "identity_paths": [data_path],
            "sources": [],
            "has_documents": True,
            "has_tables": False,
            "explicit_folders": [data_path],
        }
    if include or exclude:
        raise ValueError(
            "include and exclude filter a folder; they do not apply to a single file"
        )
    return None


def _resolve_list_inputs(entries, include: list, exclude: list, skip_dir, on_error: str) -> dict:
    if not entries:
        raise ValueError(
            "data_path is an empty list: pass a folder, a list of paths, or one file"
        )
    paths = []
    for entry in entries:
        if isinstance(entry, (str, os.PathLike)) and not isinstance(entry, Path):
            entry = Path(entry)
        if not isinstance(entry, Path):
            raise TypeError(
                "every path in data_path must be a path (str or pathlib.Path), "
                f"got {type(entry).__name__}"
            )
        paths.append(entry)

    # A list is multi-source when it names a folder or a table (ADR-0019).
    # Anything else is the historical list of documents, errors included.
    multi = any(
        (path.exists() and path.is_dir()) or path.suffix.lower() in STRUCTURED_EXTENSIONS
        for path in paths
    )
    if not multi:
        if include or exclude:
            raise ValueError(
                "include and exclude filter a folder; with a list of paths, list the files you want"
            )
        candidates = []
        seen = {}
        for entry in paths:
            if not entry.exists():
                raise FileNotFoundError(f"Data path does not exist: {entry}")
            if entry.suffix.lower() not in DOCUMENT_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file type: {entry.suffix or '(no extension)'} for {entry}. "
                    "A list of paths holds documents and tables ("
                    + ", ".join(sorted(DOCUMENT_EXTENSIONS | STRUCTURED_EXTENSIONS))
                    + "), or a folder of documents."
                )
            key = str(entry.resolve())
            if key in seen:
                raise ValueError(f"{entry} is listed twice in data_path; list each file once")
            seen[key] = entry
            candidates.append(_candidate(entry, str(entry)))
        return {
            "kind": "list",
            "source_path": ", ".join(str(candidate["path"]) for candidate in candidates),
            "label": _collection_label([candidate["path"] for candidate in candidates]),
            "candidates": candidates,
            "skipped": [],
            "identity_paths": [candidate["path"] for candidate in candidates],
            "sources": [],
            "has_documents": True,
            "has_tables": False,
            "explicit_folders": [],
        }

    # Multi-source (ADR-0019). include/exclude filter the folder entries.
    if (include or exclude) and not any(path.exists() and path.is_dir() for path in paths):
        raise ValueError(
            "include and exclude filter a folder; with a list of paths, list the files you want"
        )
    base = _display_base(paths)
    candidates = []
    skipped = []
    sources = []
    taken_table_names: set = set()
    seen_files: dict = {}
    explicit_folders = []

    def claim(path: Path, display: str) -> None:
        key = str(path.resolve())
        if key in seen_files:
            raise ValueError(
                f"{display} is listed twice in data_path (already indexed as "
                f"{seen_files[key]}); list each file once"
            )
        seen_files[key] = display

    for entry in paths:
        if not entry.exists():
            if on_error == "raise":
                raise FileNotFoundError(f"Data path does not exist: {entry}")
            display = _display_path(entry, base) if base is not None else str(entry)
            skipped.append({
                "source_path": display,
                "status": "skipped",
                "selected_parser": "",
                "records": 0,
                "failure_reason": f"FileNotFoundError: Data path does not exist: {entry}",
            })
            logger.warning("Skipping %s: it does not exist", display)
            continue
        if entry.is_dir():
            explicit_folders.append(entry)
            folder_candidates, folder_skipped = _discover_folder_files(
                entry, include, exclude, skip_dir=skip_dir
            )
            for path, relative in folder_candidates:
                display = _display_path(path, base)
                claim(path, display)
                candidates.append(_candidate(path, display))
                sources.append({"source": display, "kind": "document"})
            for item in folder_skipped:
                # A table inside the folder that is also named explicitly is
                # indexed through the explicit entry; reporting it as skipped
                # as well would contradict the source list.
                skipped_path = entry / item["source_path"]
                if str(skipped_path.resolve()) in {
                    str(other.resolve()) for other in paths if other.exists() and not other.is_dir()
                }:
                    continue
                item = dict(item)
                item["source_path"] = _display_path(skipped_path, base)
                skipped.append(item)
            continue
        suffix = entry.suffix.lower()
        if suffix in STRUCTURED_EXTENSIONS:
            display = _display_path(entry, base)
            claim(entry, display)
            table_name = _table_name_for(entry, taken_table_names)
            candidates.append(_candidate(entry, display, "table", table_name))
            sources.append({"source": display, "kind": "table", "table_name": table_name})
        elif suffix in DOCUMENT_EXTENSIONS:
            display = _display_path(entry, base)
            claim(entry, display)
            candidates.append(_candidate(entry, display))
            sources.append({"source": display, "kind": "document"})
        else:
            if on_error == "raise":
                raise ValueError(
                    f"Unsupported file type: {suffix or '(no extension)'} for {entry}. "
                    "A list of paths holds documents and tables ("
                    + ", ".join(sorted(DOCUMENT_EXTENSIONS | STRUCTURED_EXTENSIONS))
                    + "), or a folder of documents."
                )
            display = _display_path(entry, base)
            skipped.append({
                "source_path": display,
                "status": "skipped",
                "selected_parser": "",
                "records": 0,
                "failure_reason": f"unsupported file type: {suffix or '(no extension)'}",
            })
            logger.warning("Skipping %s: unsupported file type", display)
    return {
        "kind": "multi_source",
        "source_path": ", ".join(str(path) for path in paths),
        "label": _collection_label(paths),
        "candidates": candidates,
        "skipped": skipped,
        "identity_paths": list(paths),
        "sources": sources,
        "has_documents": any(source["kind"] == "document" for source in sources),
        "has_tables": any(source["kind"] == "table" for source in sources),
        "explicit_folders": explicit_folders,
    }


def _collection_label(paths: Sequence[Path]) -> str:
    """A short name for a list of sources: the common parent folder, or the first file."""
    try:
        common = Path(os.path.commonpath([str(path.resolve().parent) for path in paths]))
        if common.name:
            return common.name
    except ValueError:
        pass
    return paths[0].stem if paths else "documents"


def _table_text_columns(frame: pd.DataFrame) -> tuple:
    """The columns a table row's search text is built from, as a single-table index picks them."""
    from .utils import extract_numeric_columns, extract_textual_columns

    return extract_textual_columns(frame), extract_numeric_columns(frame)


def _load_document_collection(plan: dict, on_error: str) -> tuple:
    """Load every candidate file; one bad file does not stop the rest.

    Returns ``(data, file_diagnostics, tables, sources)``. ``data`` is the
    concatenated record frame in candidate order, with ``source_path``
    rewritten to the display path (relative to the folder, so duplicate
    names in different subfolders stay distinct; relative to the common
    parent for a multi-source list, ADR-0019). A multi-source frame also
    carries ``source_kind`` and ``table_name`` per record, a table row's
    ``text`` is its rendered search text and its ``metadata`` the row's
    fields; ``tables`` holds each table's own frame by SQL name and
    ``sources`` the per-source record counts. The historical folder and
    document-list frames keep their exact columns, and empty ``tables`` and
    ``sources``. Raises NoDataFoundError when no file gave any record, and
    re-raises the first failure when ``on_error="raise"``.
    """
    multi = plan["kind"] == "multi_source"
    frames = []
    diagnostics = list(plan["skipped"])
    tables: dict = {}
    loaded_sources: dict = {}
    for candidate in plan["candidates"]:
        path = candidate["path"]
        display_path = candidate["display"]
        entry = {
            "source_path": display_path,
            "status": "success",
            "selected_parser": "",
            "records": 0,
            "failure_reason": "",
        }
        if multi:
            entry["kind"] = candidate["kind"]
            if candidate["table_name"]:
                entry["table_name"] = candidate["table_name"]
        per_file = {"selected_parser": "", "status": "success", "failure_reason": ""}
        try:
            if candidate["kind"] == "table":
                table = _load_structured_data(path)
                if table.empty:
                    raise NoDataFoundError(f"No data found in input file: {path}")
                from .utils import preprocess_text

                textual_columns, numeric_columns = _table_text_columns(table)
                rows = []
                for row in table.to_dict("records"):
                    rows.append({
                        "text": preprocess_text(row, textual_columns, numeric_columns),
                        "metadata": {str(key): value for key, value in row.items()},
                        "source_path": display_path,
                        "parser_name": "structured/pandas",
                        "source_kind": "table",
                        "table_name": candidate["table_name"],
                    })
                frame = pd.DataFrame(rows)
                tables[candidate["table_name"]] = table
                per_file["selected_parser"] = "structured/pandas"
            else:
                frame = _load_unstructured_data(path, diagnostics=per_file)
                frame = frame.copy()
                frame["source_path"] = display_path
                if multi:
                    frame["source_kind"] = "document"
                    frame["table_name"] = ""
        except Exception as exc:
            if on_error == "raise":
                raise
            entry["status"] = "skipped"
            entry["selected_parser"] = per_file.get("selected_parser", "")
            entry["failure_reason"] = f"{type(exc).__name__}: {exc}".replace(str(path), display_path)
            diagnostics.append(entry)
            logger.warning("Skipping %s: %s", display_path, entry["failure_reason"])
            continue
        entry["status"] = per_file.get("status", "success")
        entry["selected_parser"] = per_file.get("selected_parser", "")
        entry["failure_reason"] = per_file.get("failure_reason", "")
        entry["records"] = int(len(frame))
        diagnostics.append(entry)
        frames.append(frame)
        if multi:
            source = {"source": display_path, "kind": candidate["kind"], "records": int(len(frame))}
            if candidate["kind"] == "table":
                source["table_name"] = candidate["table_name"]
                source["columns"] = [str(column) for column in tables[candidate["table_name"]].columns]
            loaded_sources[display_path] = source
    # One report in indexing order, whatever order skips were discovered in.
    diagnostics.sort(key=lambda item: item["source_path"])
    if not frames:
        if plan["kind"] == "folder" and not plan["candidates"] and not plan["skipped"]:
            raise NoDataFoundError(
                f"No documents found in folder: {plan['source_path']} (the folder is empty). "
                "Pass a folder holding documents ("
                + ", ".join(sorted(DOCUMENT_EXTENSIONS))
                + "), or one file."
            )
        skipped = [item for item in diagnostics if item["status"] == "skipped"]
        shown = "; ".join(
            f"{item['source_path']} ({item['failure_reason']})" for item in skipped[:5]
        )
        if len(skipped) > 5:
            shown += f"; and {len(skipped) - 5} more"
        if not multi:
            raise NoDataFoundError(
                f"No documents could be indexed from {plan['source_path']}: "
                f"every file was skipped. {shown}. "
                "See ADR-0016: a folder index holds documents only, and hidden files are skipped."
            )
        raise NoDataFoundError(
            f"No records could be indexed from {plan['source_path']}: "
            f"every file was skipped. {shown}. "
            "See ADR-0016 and ADR-0019: a folder holds documents, and tables "
            "join an index when named in a list."
        )
    data = pd.concat(frames, ignore_index=True)
    # Sources in candidate order, only the ones that loaded.
    sources = [
        loaded_sources[candidate["display"]]
        for candidate in plan["candidates"]
        if candidate["display"] in loaded_sources
    ] if multi else []
    if multi and len(tables) == 1:
        # One table beside documents also answers to the single-table name,
        # so existing FROM data queries keep working (ADR-0019). With
        # several tables there is no data alias: it would be ambiguous.
        tables = {**tables, "data": next(iter(tables.values()))}
    return data, diagnostics, tables, sources


def _ragsearch_version() -> str:
    """The installed ragsearch version for the index cache fingerprint.

    A version change invalidates the cache, so a parser, chunking or provider
    default change in a new release rebuilds once instead of serving an index
    built by the old code. An uninstalled source tree reports "unknown".
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ragsearch")
    except PackageNotFoundError:
        return "unknown"


def _index_cache_plan(data_path, collection, include_patterns, exclude_patterns, on_error,
                      chunking_strategy, embedding_free, embedding_provider,
                      embedding_model_name, embedding_base_url, embedding_cache_id=None):
    """The cache identity, fingerprint inputs and configuration for one setup() call.

    Computed before parsing, from the source paths and the options that decide
    what the index holds. Options that only change how results are served
    (search_mode, reranker, candidate_k, the LLM, whole_document_context) are
    deliberately absent: changing them must not invalidate the index.
    """
    if collection is not None:
        kind = collection["kind"]
        if kind == "folder":
            # Resolve the folder once; candidate paths under it are then
            # absolute without resolving every file.
            folder_resolved = Path(data_path).resolve()
            candidate_paths = [
                folder_resolved / candidate["display"] for candidate in collection["candidates"]
            ]
        else:
            candidate_paths = [candidate["path"].resolve() for candidate in collection["candidates"]]
        # The identity is the explicit entries (the folder itself, the listed
        # paths), so a file added inside a listed folder invalidates the same
        # cache slot instead of minting a new one (ADR-0019).
        identity_paths = collection["identity_paths"]
        label = collection["label"]
        skipped = [
            [item["source_path"], item["failure_reason"]]
            for item in collection["skipped"]
            if not _is_hidden(Path(item["source_path"]))
        ]
        is_structured = False
    else:
        kind = "file"
        candidate_paths = [Path(data_path).resolve()]
        identity_paths = [data_path]
        label = data_path.stem
        skipped = []
        is_structured = data_path.suffix in STRUCTURED_EXTENSIONS
    has_documents = collection["has_documents"] if collection is not None else not is_structured
    has_tables = collection["has_tables"] if collection is not None else is_structured
    resolved_chunking = chunking_strategy
    if resolved_chunking is None and has_documents:
        resolved_chunking = default_unstructured_chunking_strategy()
    # Default chunking beside documents keeps table rows whole; a strategy
    # the caller chose applies to every record (ADR-0019).
    table_rows_single_chunk = bool(
        collection is not None
        and collection["kind"] == "multi_source"
        and chunking_strategy is None
        and has_documents
        and has_tables
    )
    config = {
        "ragsearch_version": _ragsearch_version(),
        "kind": kind,
        "structured": is_structured,
        "chunking": describe_chunking_strategy(resolved_chunking)
        if resolved_chunking is not None
        else "RowChunkingStrategy",
        "embedding": None
        if embedding_free
        else {
            "provider": _normalize_provider_name(embedding_provider),
            "model_name": embedding_model_name,
            "base_url": embedding_base_url,
            # Only when set (#96): an entry saved before this option existed has no
            # cache_id key, and adding one unconditionally would make every existing
            # persistent index miss once on upgrade. When set, a different identity
            # is a configuration change, so two custom models never share an entry.
            **(
                {"cache_id": validate_embedding_cache_id(embedding_cache_id)}
                if embedding_cache_id is not None
                else {}
            ),
        },
        # Which parser would read the documents; tables do not use one.
        # The resolved lit executable (env override or PATH), so installing or
        # removing LiteParse invalidates a cached index instead of serving
        # text parsed the other way. Tables do not use a parser.
        "liteparse_cli": (LiteParseAdapter.resolve_cli() or "") if has_documents else "",
    }
    if collection is not None:
        config["on_error"] = on_error
    if kind == "folder" or (collection is not None and collection["explicit_folders"]):
        config["include"] = list(include_patterns)
        config["exclude"] = list(exclude_patterns)
    if collection is not None and collection["kind"] == "multi_source":
        # Source kinds and SQL table names decide what the restored index
        # means; a naming change must rebuild, not serve stale names.
        config["sources"] = [
            [source["source"], source["kind"], source.get("table_name", "")]
            for source in collection["sources"]
        ]
        config["table_rows_single_chunk"] = table_rows_single_chunk
    return {
        "stem": cache_key_stem(label, kind, identity_paths),
        "candidate_paths": candidate_paths,
        "skipped": skipped,
        "config": config,
        "is_structured": is_structured,
        "table_rows_single_chunk": table_rows_single_chunk,
    }

def _validate_setup_options(*, search_mode, on_error, max_embedding_tokens, embedding_provider,
                            embedding_model_name, embedding_api_key, embedding_base_url,
                            use_chromadb, embedding_cache_id=None) -> bool:
    """Validate setup() options that must fail before parsing or provider calls.

    Returns True for an embedding-free engine (embedding_provider=None or
    "none", #182). Shared by setup() and folder re-indexing
    (ragsearch.folder_reindex), which assembles records itself and then
    builds the engine through _finish_setup() below, so both paths reject
    the same wrong options with the same messages. Conflicts are never
    silently ignored.
    """
    # None means the default for the engine being built (semantic, or keyword
    # when embedding-free), resolved in _finish_setup() and in the engine.
    if search_mode is not None:
        validate_search_mode(search_mode)
    if on_error not in ("skip", "raise"):
        raise ValueError(f'on_error must be "skip" or "raise", got {on_error!r}')
    if max_embedding_tokens is not None and (
        isinstance(max_embedding_tokens, bool)
        or not isinstance(max_embedding_tokens, int)
        or max_embedding_tokens < 1
    ):
        raise ValueError("max_embedding_tokens must be a positive integer when provided")
    # embedding_provider=None (or "none") builds an embedding-free engine (#182),
    # mirroring llm_provider=None.
    if embedding_provider is not None and not isinstance(embedding_provider, str):
        raise ValueError(
            "embedding_provider must be a provider name ('cohere', 'openai', 'ollama', "
            f"'sentence_transformers') or None for embedding-free setup, got {type(embedding_provider).__name__}."
        )
    # Validated here so a bad identity fails before parsing or provider calls,
    # on the setup() and folder re-index paths alike (#96).
    validate_embedding_cache_id(embedding_cache_id)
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
                ("embedding_cache_id", embedding_cache_id),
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
    return embedding_free


def setup(data_path: Union[PathInput, Sequence[PathInput]],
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
          whole_document_context: bool = True,
          include: Optional[Union[str, Sequence[str]]] = None,
          exclude: Optional[Union[str, Sequence[str]]] = None,
          on_error: str = "skip",
          max_embedding_tokens: Optional[int] = None,
          cache_dir: Optional[Union[str, os.PathLike]] = None,
          embedding_cache_id: Optional[str] = None):
    """
    Initializes the RAG search engine from structured or unstructured data.

    Data loading strategy:

    - Structured (CSV, JSON, Parquet): Loaded directly via pandas, bypassing parser.
    - Unstructured (.txt, .pdf, .docx, etc.): Parsed with LiteParse, or the fallback parsers.
    - A folder, or a list of document paths: one engine over all the documents in it
      (ADR-0016). The folder is read recursively, hidden files are skipped, files are
      ordered by path, and every result names its file by a path relative to the folder.
      Tables and unsupported files in the folder are skipped and reported in
      ``engine.ingestion_diagnostics["files"]``.
    - A list mixing documents, folders and tables (ADR-0019), or several tables:
      one multi-source engine. Results name their file by a path relative to the
      entries' common parent folder, citations carry ``source_kind`` and a table
      row's ``table_name``, ``engine.sources`` lists every source with its kind and
      record count, and ``engine.tables`` holds each table's own frame by its SQL
      name (the file stem, sanitised, collisions numbered in list order; one table
      beside documents also answers to ``data``, several tables have no ``data``
      alias). ``as_tools(include_sql=True)`` then offers ``query_table`` over all
      of them, joins included.

    Args:
        data_path: The path to one data file (structured or unstructured), a folder of
            documents, a list of document paths, or a list mixing documents, folders
            and tables. A single path, a folder and a document list behave exactly as
            before.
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
            per row for structured files (CSV, JSON, Parquet). In a multi-source list the default
            chunks documents and keeps table rows whole; a strategy given here applies to every
            record.
        reranker: Optional result reranker applied after retrieval.
        candidate_k (Optional[int]): How many results the reranker is given per search. Default: ``top_k``
            without a reranker, ``max(4 * top_k, 20)`` with one. Never fewer than ``top_k``.
        observability_max_events (Optional[int]): Maximum in-memory observability events retained by engine.
        embedding_provider (str): Embedding provider identifier (default: "cohere", which needs
            the optional extra: pip install 'ragsearch[cohere]'). Pass None (or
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
        llm_provider (str): LLM provider identifier (default: "cohere", which needs the optional
            extra: pip install 'ragsearch[cohere]'). Pass None (or "none") for a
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
        include: Glob pattern(s) a file in a folder must match to be indexed, matched
            against its path relative to the folder (``include=["**/*.pdf"]``; a pattern
            with no slash matches a file name at any depth). Folder entries only.
        exclude: Glob pattern(s) that remove files from a folder index, matched the same
            way. Folder entries only.
        on_error (str): For a folder or a list, what a file that fails to load does:
            "skip" (default) indexes the rest and reports the file in
            ``ingestion_diagnostics["files"]``; "raise" stops setup() with that error.
            In a multi-source list a missing or unsupported explicit entry follows
            on_error too; in a document-only list it raises either way, as before.
            A duplicated file always raises. setup() raises either way when no file
            gave any record.
        max_embedding_tokens (Optional[int]): Refuse to index when the estimated tokens
            of the text to embed exceed this, checked before any embedding request, so a
            folder cannot spend more than intended. None (default) sets no limit. The
            estimate counts the whole text, so a warm embedding cache can make the real
            spend lower.
        cache_dir (str or Path): Opt-in persistent index cache directory (ADR-0017). The
            first setup() over a file, folder or list builds the index as usual
            and saves it there (parsed and chunked records, keyword postings and, for an
            embedded engine, the vectors); a later setup() with the same cache_dir over
            unchanged sources reloads it, skipping parsing, chunking, tokenizing and
            embedding, including the dimension probe. Any source file added, removed,
            resized or touched, and any indexing configuration change (chunking, embedding
            provider or model, include/exclude, on_error), rebuilds and overwrites the entry;
            ``engine.ingestion_diagnostics["index_cache"]`` reports hit or miss and why.
            A corrupt entry is rebuilt, never served and never an error. The fingerprint is
            each file's path, size and modification time, so an edit preserving both size and
            modification time is not detected: delete the entry to force a rebuild. The cache
            holds a copy of the indexed text, so treat the directory like the data. Without
            cache_dir nothing changes: an embedding-free engine writes nothing, and an
            embedded engine keeps only its embedding manifest. With cache_dir and no
            embeddings_dir, that manifest also lives in cache_dir. cache_dir cannot be
            combined with use_chromadb: a ChromaDB collection is already persistent, and
            setup() replaces it on every call, so the two would disagree about what is stored.
        embedding_cache_id (str): Explicit identity for the embedding cache, overriding the
            one derived from the embedding model (its adapter class name plus model name,
            for example "CohereEmbeddingAdapter:embed-v4.0"). Cached embeddings, and a
            persistent index saved with cache_dir, are reused only while the identity is
            unchanged. Pass it when the derived identity cannot tell two vector spaces
            apart: a custom embedding model with no string model_name or model attribute
            (identified by class name alone, so a same-dimension model switch would reuse
            stale vectors), or one model name served by two endpoints with different
            weights. Keep it stable for one vector space and change it whenever the model,
            its weights or the text preprocessing change; changing it re-embeds once and
            rebuilds the persistent index. None (default) derives the identity as before,
            so existing caches keep matching. Cannot be combined with
            embedding_provider=None.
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
            embedding_api_key, embedding_base_url, embedding_cache_id), or embedding_cache_id
            is not a non-empty string.
        EmbeddingsNotConfiguredError: If search_mode is "semantic" or "hybrid" with
            embedding_provider=None.
        MissingOptionalDependencyError: If a selected provider or backend needs an optional
            extra that is not installed (Cohere: pip install 'ragsearch[cohere]'; ChromaDB:
            pip install 'ragsearch[chromadb]'). The message names the exact command.
        EmbeddingProbeError: If the embedding dimension cannot be determined from a probe embedding.
        RagSearchError: If unstructured parser fails (UnsupportedFileTypeError, ParsingError, etc.).
        RuntimeError: For other data loading, Cohere client, or vector database errors.
    """
    logger.info("Starting setup of the RAG Search Engine...")
    setup_started = perf_counter()

    # Fail on wrong options before any parsing or provider calls.
    embedding_free = _validate_setup_options(
        search_mode=search_mode,
        on_error=on_error,
        max_embedding_tokens=max_embedding_tokens,
        embedding_provider=embedding_provider,
        embedding_model_name=embedding_model_name,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        use_chromadb=use_chromadb,
        embedding_cache_id=embedding_cache_id,
    )
    if cache_dir is not None and (
        not isinstance(cache_dir, (str, os.PathLike)) or not str(cache_dir).strip()
    ):
        raise ValueError("cache_dir must be a non-empty directory path when provided")
    include_patterns = _validate_glob_patterns(include, "include")
    exclude_patterns = _validate_glob_patterns(exclude, "exclude")

    # A path given as text (or any os.PathLike) is accepted as well as a Path.
    # A list or tuple of paths, and a folder, are a collection (ADR-0016,
    # ADR-0019): documents, or a multi-source mix with folders and tables.
    if isinstance(data_path, (str, os.PathLike)) and not isinstance(data_path, Path):
        data_path = Path(data_path)
    if not isinstance(data_path, (Path, list, tuple)):
        raise TypeError(
            "data_path must be a path (str or pathlib.Path), a folder, or a list of paths, "
            f"got {type(data_path).__name__}"
        )
    if isinstance(data_path, Path) and not data_path.exists():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    collection = _resolve_document_inputs(
        data_path, include_patterns, exclude_patterns,
        skip_dir=Path(cache_dir) if cache_dir is not None else None,
        on_error=on_error,
    )
    if (
        cache_dir is not None
        and collection is not None
        and any(
            Path(cache_dir).resolve() == folder.resolve()
            for folder in collection["explicit_folders"]
        )
    ):
        raise ValueError(
            "cache_dir must not be the folder being indexed; put the index cache in a "
            "subdirectory of it (for example contracts/.ragsearch-cache) or elsewhere."
        )
    if cache_dir is not None and use_chromadb:
        raise ValueError(
            "cache_dir cannot be combined with use_chromadb: the ChromaDB collection is "
            "already persistent and setup() replaces it on every call, so an index cache "
            "would disagree with it about what is stored. Drop cache_dir, or use the "
            "default FAISS backend (or embedding_provider=None) with cache_dir."
        )
    if use_chromadb:
        # chromadb is an optional extra (#125); fail before any parsing or provider calls.
        import_chromadb()
        if not chromadb_sqlite_path or not chromadb_collection_name:
            raise ValueError("ChromaDB path and collection name must be provided when use_chromadb is True.")

    # Persistent index cache (ADR-0017), opt-in. The fingerprint is computed from the
    # source paths and indexing options before anything is parsed, so a hit skips parsing,
    # chunking, tokenizing, embedding and the dimension probe. A miss, for any reason,
    # builds exactly as setup() always has and then saves the entry.
    cache_path = Path(cache_dir) if cache_dir is not None else None
    cached_entry = None
    cache_plan = None
    cache_files = None
    index_cache_diagnostics = None
    if cache_path is not None:
        cache_plan = _index_cache_plan(
            data_path, collection, include_patterns, exclude_patterns, on_error,
            chunking_strategy, embedding_free, embedding_provider,
            embedding_model_name, embedding_base_url, embedding_cache_id,
        )
        index_cache_diagnostics = {
            "enabled": True,
            "hit": False,
            "reason": "",
            "path": str(cache_path / f"{cache_plan['stem']}.json"),
            "format_version": INDEX_CACHE_FORMAT_VERSION,
            "records": 0,
            "saved": False,
        }
        try:
            cache_files = fingerprint_files(cache_plan["candidate_paths"])
        except OSError as exc:
            # A source vanished between discovery and fingerprinting; the cold
            # path below reports it the usual way (skip or raise).
            index_cache_diagnostics["reason"] = f"the sources could not be fingerprinted ({exc})"
            logger.warning("Index cache not used: %s", index_cache_diagnostics["reason"])
        if cache_files is not None:
            cached_entry, miss_reason, _ = load_index_cache(
                cache_path,
                cache_plan["stem"],
                files=cache_files,
                skipped=cache_plan["skipped"],
                config=cache_plan["config"],
            )
            if cached_entry is not None:
                index_cache_diagnostics["hit"] = True
                index_cache_diagnostics["records"] = int(len(cached_entry["index_data"]))
                logger.info(
                    "Index cache hit: %s (%d records); parsing and embedding skipped.",
                    index_cache_diagnostics["path"],
                    index_cache_diagnostics["records"],
                )
            else:
                index_cache_diagnostics["reason"] = miss_reason
                logger.info("Index cache miss: %s. Building the index.", miss_reason)

    sources: list = []
    tables: dict = {}
    if cached_entry is not None:
        data = cached_entry["data"]
        ingestion_diagnostics = dict(cached_entry["ingestion_diagnostics"])
        is_structured = cached_entry["is_structured"]
        file_name = cached_entry["file_name"]
        sources = cached_entry.get("sources") or []
        tables = dict(cached_entry.get("tables") or {})
        if sources and len(tables) == 1:
            tables["data"] = next(iter(tables.values()))
        if is_structured and not tables:
            tables = {"data": data}
    else:
        if collection is not None:
            ingestion_diagnostics = {
                "source_path": collection["source_path"],
                "selected_parser": "",
                "status": "success",
                "failure_reason": "",
                "kind": collection["kind"],
                "files": [],
            }
            data, file_diagnostics, tables, sources = _load_document_collection(
                collection, on_error
            )
            ingestion_diagnostics["files"] = file_diagnostics
            if sources:
                ingestion_diagnostics["sources"] = sources
            parsers = sorted({item["selected_parser"] for item in file_diagnostics if item["selected_parser"]})
            ingestion_diagnostics["selected_parser"] = ", ".join(parsers)
            skipped = [item for item in file_diagnostics if item["status"] == "skipped"]
            if skipped:
                ingestion_diagnostics["status"] = "success_with_skips"
                ingestion_diagnostics["failure_reason"] = (
                    f"{len(skipped)} file(s) skipped; see ingestion_diagnostics['files']"
                )
            is_structured = False
            file_name = collection["label"]
        else:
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
            is_structured = data_path.suffix in STRUCTURED_EXTENSIONS
            file_name = data_path.name
            tables = {"data": data} if is_structured else {}

    return _finish_setup(
        data,
        is_structured=is_structured,
        file_name=file_name,
        ingestion_diagnostics=ingestion_diagnostics,
        setup_started=setup_started,
        llm_api_key=llm_api_key,
        use_chromadb=use_chromadb,
        chromadb_sqlite_path=chromadb_sqlite_path,
        chromadb_collection_name=chromadb_collection_name,
        embeddings_dir=embeddings_dir,
        chunking_strategy=(
            RowChunkingStrategy()
            if chunking_strategy is None
            and collection is not None
            and collection["kind"] == "multi_source"
            and not collection["has_documents"]
            else chunking_strategy
        ),
        reranker=reranker,
        candidate_k=candidate_k,
        observability_max_events=observability_max_events,
        embedding_provider=embedding_provider,
        embedding_model_name=embedding_model_name,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        llm_provider=llm_provider,
        llm_model_name=llm_model_name,
        llm_base_url=llm_base_url,
        max_context_tokens=max_context_tokens,
        search_mode=search_mode,
        whole_document_context=whole_document_context,
        on_error=on_error,
        max_embedding_tokens=max_embedding_tokens,
        embedding_cache_id=embedding_cache_id,
        cached_entry=cached_entry,
        cache_path=cache_path,
        cache_plan=cache_plan,
        cache_files=cache_files,
        index_cache_diagnostics=index_cache_diagnostics,
        sources=sources,
        tables=tables,
        table_rows_single_chunk=bool(
            cache_plan["table_rows_single_chunk"]
            if cache_plan is not None
            else collection is not None
            and collection["kind"] == "multi_source"
            and chunking_strategy is None
            and collection["has_documents"]
            and collection["has_tables"]
        ),
    )


def _finish_setup(data, *, is_structured, file_name, ingestion_diagnostics, setup_started,
                  llm_api_key=None, use_chromadb=False, chromadb_sqlite_path=None,
                  chromadb_collection_name=None, embeddings_dir=None, chunking_strategy=None,
                  reranker=None, candidate_k=None, observability_max_events=1000,
                  embedding_provider="cohere", embedding_model_name=None,
                  embedding_api_key=None, embedding_base_url=None, llm_provider="cohere",
                  llm_model_name=None, llm_base_url=None,
                  max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS, search_mode=None,
                  whole_document_context=True, on_error="skip", max_embedding_tokens=None,
                  embedding_cache_id=None,
                  cached_entry=None, cache_path=None, cache_plan=None, cache_files=None,
                  index_cache_diagnostics=None, sources=None, tables=None,
                  table_rows_single_chunk=False):
    """Build the engine over already-loaded ``data``; the tail of setup().

    Folder re-indexing (ragsearch.folder_reindex) assembles the document
    frame from reused and newly parsed records and calls this, so provider
    handling, the embedding-token limit, chunking defaults and diagnostics
    are exactly setup()'s. A persistent index can plug in at the same seam:
    supply the frame (or, later, the vectors) and reuse this builder.
    """
    embedding_free = _validate_setup_options(
        search_mode=search_mode,
        on_error=on_error,
        max_embedding_tokens=max_embedding_tokens,
        embedding_provider=embedding_provider,
        embedding_model_name=embedding_model_name,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        use_chromadb=use_chromadb,
        embedding_cache_id=embedding_cache_id,
    )
    if max_embedding_tokens is not None and cached_entry is None:
        # On an index cache hit nothing is embedded, so there is no spend to guard.
        # A limit before spending (ADR-0016): estimate from the text that will be
        # embedded and refuse before the first provider request. Chunk overlap can
        # embed a little more than the source text, so the estimate is a floor.
        if "text" in data.columns and not is_structured:
            estimated = sum(estimate_tokens(str(text)) for text in data["text"])
        else:
            estimated = sum(
                estimate_tokens(str(value))
                for column in data.columns
                for value in data[column]
                if isinstance(value, str)
            )
        ingestion_diagnostics["estimated_embedding_tokens"] = int(estimated)
        if estimated > max_embedding_tokens:
            raise ValueError(
                f"Indexing would embed an estimated {estimated} tokens, above "
                f"max_embedding_tokens={max_embedding_tokens}. Nothing was embedded. "
                "Raise the limit, or index fewer files (include/exclude for a folder)."
            )

    if chunking_strategy is None and not is_structured:
        # One chunk per document would send whole documents to the LLM (#77).
        chunking_strategy = default_unstructured_chunking_strategy()

    # Parsed documents are indexed by their text only: the metadata, source path and parser name
    # columns are bookkeeping and are reported in citations, not embedded (#119).
    text_columns = None if is_structured else ["text"]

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
            # Raises MissingOptionalDependencyError (naming pip install 'ragsearch[cohere]')
            # when the extra is absent; that must not be wrapped as a generic RuntimeError.
            # CohereClient is None normally (see its definition below); tests inject a fake.
            # An embedding-free setup never reaches here, so it loads no provider SDK.
            client_class = CohereClient if CohereClient is not None else import_cohere_client()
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
        # On an index cache hit the dimension comes from the stored vectors, so the
        # probe embedding (a provider request) is skipped along with the indexing.
        try:
            embedding_dim = (
                cached_entry["embedding_dim"]
                if cached_entry is not None
                else infer_embedding_dimension(embedding_model)
            )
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
        # With an index cache and no explicit embeddings_dir, the embedding
        # manifest lives in the cache directory too, not in ./embeddings.
        save_dir=embeddings_dir or (str(cache_path) if cache_path is not None else "embeddings"),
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
        prebuilt_index_data=cached_entry["index_data"] if cached_entry is not None else None,
        prebuilt_lexical_index=cached_entry["lexical_index"] if cached_entry is not None else None,
        prebuilt_embeddings=cached_entry["vectors"] if cached_entry is not None else None,
        sources=sources,
        tables=tables,
        table_rows_single_chunk=table_rows_single_chunk,
        embedding_cache_id=embedding_cache_id,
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
    if index_cache_diagnostics is not None:
        if cached_entry is None and cache_files is not None:
            # A miss built the index the usual way; save it for the next setup().
            # The stored diagnostics are the ingestion report without the
            # observability and indexing blocks, which each run regenerates.
            stored_diagnostics = {
                key: value
                for key, value in ingestion_diagnostics.items()
                if key not in ("observability", "indexing", "index_cache")
            }
            try:
                vectors = None
                if not embedding_free:
                    stored_vectors = getattr(vector_db, "stored_vectors", None)
                    if not callable(stored_vectors):
                        raise IndexCacheError(
                            "this vector backend cannot hand back its vectors, so the "
                            "index was built but not cached"
                        )
                    vectors = stored_vectors()
                manifest_path, cache_bytes = save_index_cache(
                    cache_path,
                    cache_plan["stem"],
                    files=cache_files,
                    skipped=cache_plan["skipped"],
                    config=cache_plan["config"],
                    file_name=file_name,
                    is_structured=is_structured,
                    ingestion_diagnostics=stored_diagnostics,
                    data=data,
                    index_data=engine.index_data,
                    lexical_index=engine.lexical_index,
                    vectors=vectors,
                    sources=sources or [],
                    tables={
                        name: frame
                        for name, frame in (tables or {}).items()
                        if name != "data"
                    } if sources else {},
                )
                index_cache_diagnostics["saved"] = True
                index_cache_diagnostics["records"] = int(len(engine.index_data))
                index_cache_diagnostics["bytes"] = int(cache_bytes)
                logger.info(
                    "Index cache saved: %s (%d records, %d bytes).",
                    manifest_path,
                    index_cache_diagnostics["records"],
                    cache_bytes,
                )
            except (IndexCacheError, OSError) as exc:
                index_cache_diagnostics["saved"] = False
                index_cache_diagnostics["save_error"] = str(exc)
                logger.warning(
                    "The index cache could not be saved (%s); the engine is built, "
                    "and the next setup() will build it again.",
                    exc,
                )
        ingestion_diagnostics["index_cache"] = index_cache_diagnostics
        engine.index_cache_diagnostics = index_cache_diagnostics
    engine.ingestion_diagnostics = ingestion_diagnostics
    return engine
