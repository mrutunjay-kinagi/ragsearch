"""
Agent toolkit: expose a RagSearchEngine as tools that an LLM agent can call (#139).

    toolkit = engine.as_tools()
    tools = toolkit.anthropic_tools()            # or toolkit.openai_tools()
    result = toolkit.call("search", {"query": "water damage", "top_k": 3})
    blocks = toolkit.anthropic_tool_results(response.content)   # or toolkit.openai_tool_messages(...)

``call()`` returns JSON-safe data and does not raise for failures the model can react to: bad
arguments, an unknown record, an exhausted budget or a provider error come back as
``{"error": {"type", "message", "hint"}}``.

Every call is capped at ``max_result_tokens`` estimated tokens, so a tool result cannot flood the
agent's context. ``max_calls`` and ``max_total_result_tokens`` cap a whole session. ``usage``,
``call_log`` and ``estimated_cost()`` report what the calls consumed. Token counts are estimates
(``ragsearch.engine.estimate_tokens``: about 3.5 characters per token, erring high).
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import PurePath, PureWindowsPath
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from . import _grep
from .engine import CHARS_PER_TOKEN, RagSearchEngine, estimate_tokens, source_glob_matches
from .lexical import SEARCH_MODES, tokenize, validate_search_mode
from .errors import MissingOptionalDependencyError, embeddings_not_configured_message
from .sql import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TIMEOUT_SECONDS,
    SqlQueryError,
    check_limits,
    describe_tables,
    reserved_words,
    run_readonly_query,
)
from .sql import TABLE_NAME as SQL_TABLE_NAME

logger = logging.getLogger(__name__)

# Tool names accepted by both the Anthropic and the OpenAI tool-use APIs.
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Columns the engine adds to indexed rows; never part of a record's own fields.
_INTERNAL_COLUMNS = {"combined_text", "embedding", "source_record_id", "chunk_index"}
# setup() loads unstructured files into a frame with these columns.
_DOCUMENT_COLUMNS = {"text", "source_path", "parser_name"}
# Smallest per-call budget: room for the response envelope, a hint and some text.
MIN_RESULT_TOKENS = 200
# Characters of each call's budget kept back for the response envelope and hint.
_ENVELOPE_CHARS = 300
DEFAULT_MAX_RESULT_TOKENS = 2000
DEFAULT_MAX_TOP_K = 20
# Weak-result signal of the search tool (#150). Both values are cosine similarities, so they depend
# on the embedding model; see RagSearchToolkit and docs/agent-tools.md before relying on them.
DEFAULT_WEAK_SIMILARITY_THRESHOLD = 0.3
DEFAULT_WEAK_SIMILARITY_SPREAD = 0.02
# String arguments that are used exactly as sent; the others have surrounding whitespace removed.
_VERBATIM_ARGUMENTS = frozenset({"pattern"})
_WEAK_HINTS = {
    "no_keyword_match": (
        "No record contains these words (keyword mode matches whole words). Try other words, use "
        "mode='hybrid' to search by meaning, or conclude that the data does not contain this."
    ),
    "only_common_words": (
        "Every query word that is in the data appears in more than half of the records, so keyword mode "
        "cannot rank by it and returned nothing. The words ARE in the data. Add a more specific word, "
        "use mode='hybrid', or use grep to list the records that contain an exact string."
    ),
    "no_results": "The search returned nothing. Rephrase the query, or conclude that the data does not contain this.",
    "no_keyword_overlap_low_similarity": (
        "These results may be irrelevant: none contains a query word and the similarity is low. Rephrase, "
        "use mode='keyword' for an exact name or id, or conclude that the data does not contain this."
    ),
    "no_keyword_overlap_flat_similarity": (
        "These results may be irrelevant: none contains a query word and none stands out by similarity. Rephrase, "
        "use mode='keyword' for an exact name or id, or conclude that the data does not contain this."
    ),
}

# The same hints for an embedding-free engine (#182): hybrid is not on offer, so do not suggest it.
_WEAK_HINTS_EMBEDDING_FREE = {
    **_WEAK_HINTS,
    "no_keyword_match": (
        "No record contains these words (keyword mode matches whole words). Try other words, use grep "
        "for an exact string or part of a word, or conclude that the data does not contain this. "
        "This index is keyword-only (no embeddings), so searching by meaning is not available."
    ),
    "only_common_words": (
        "Every query word that is in the data appears in more than half of the records, so keyword mode "
        "cannot rank by it and returned nothing. The words ARE in the data. Add a more specific word, "
        "or use grep to list the records that contain an exact string."
    ),
}

# grep: matches returned when the model does not say, and the most it may ask for.
DEFAULT_GREP_MATCHES = 20
MAX_GREP_MATCHES = 100


@dataclass(frozen=True)
class ToolSpec:
    """One tool: its name, the description shown to the model, and its JSON Schema arguments."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[..., Dict[str, Any]]


class _ToolError(Exception):
    """A failure reported to the model as a structured error instead of raised to the caller."""

    def __init__(self, error_type: str, message: str, hint: str = ""):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.hint = hint


def json_safe(value: Any) -> Any:
    """Convert pandas/NumPy values to plain JSON types. Missing values and non-finite floats become None."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else value.isoformat()
    if hasattr(value, "tolist"):  # NumPy scalars and arrays
        return json_safe(value.tolist())
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.api.types.is_scalar(value) and pd.isna(value):  # pd.NA, pd.NaT
        return None
    return str(value)


def _column_type(dtype: Any) -> str:
    """Name a pandas dtype in JSON Schema terms, which a model reads more reliably than 'object'."""
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        return "string"
    return str(dtype)


def _file_name(path: str) -> str:
    """The last component of a POSIX or Windows path."""
    return PureWindowsPath(path).name if "\\" in path else PurePath(path).name


def _quote_identifier(name: str) -> str:
    """``name`` as a double-quoted SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _field(item: Any, name: str) -> Any:
    """Read ``name`` from an SDK object or from the equivalent dict."""
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _fit_to_chars(item: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    """Shorten the long strings of a record so its JSON fits in ``max_chars``.

    The strings considered are ``text`` and the string values of ``fields``. What was cut is listed
    under ``truncated`` as ``{name: {"returned_chars", "total_chars"}}`` so the caller can page
    through the rest. A record that cannot fit even with its strings emptied is replaced by a stub.
    """
    if len(_dumps(item)) <= max_chars:
        return item

    item = copy.deepcopy(item)
    slots = []  # (container, key, original string)
    if isinstance(item.get("text"), str):
        slots.append((item, "text", item["text"]))
    fields = item.get("fields")
    if isinstance(fields, dict):
        slots.extend((fields, key, value) for key, value in fields.items() if isinstance(value, str))

    def apply(caps: List[int]) -> None:
        truncated = {}
        for (container, key, original), cap in zip(slots, caps):
            container[key] = original[:cap]
            if cap < len(original):
                truncated[key] = {"returned_chars": cap, "total_chars": len(original)}
        item.pop("truncated", None)
        if truncated:
            item["truncated"] = truncated

    # Share the available characters: short strings stay whole, long ones split what is left.
    apply([0] * len(slots))
    available = max(0, max_chars - len(_dumps(item)) - 60 * len(slots))
    caps = [0] * len(slots)
    remaining = sorted(range(len(slots)), key=lambda index: len(slots[index][2]))
    while remaining:
        share = available // len(remaining)
        index = remaining.pop(0)
        caps[index] = min(len(slots[index][2]), share)
        available -= caps[index]
    apply(caps)
    # JSON escaping (quotes, newlines) can still push the result over; shrink until it fits.
    while len(_dumps(item)) > max_chars and any(caps):
        caps = [int(cap * 0.8) for cap in caps]
        apply(caps)

    if len(_dumps(item)) > max_chars:
        stub = {"record_id": item.get("record_id"), "omitted": "record is larger than the result budget"}
        if "score" in item:
            stub["score"] = item["score"]
        return stub
    return item


class RagSearchToolkit:
    """Tools over one ``RagSearchEngine``, with budgets and usage tracking.

    Args:
        engine: An engine built by ``setup()`` (FAISS or ChromaDB backend, or embedding-free with
            ``embedding_provider=None``: keyword search and grep only, #182).
        name_prefix: Prepended to every tool name, e.g. ``"claims_"`` gives ``claims_search``. Use it
            when one agent gets toolkits for several engines.
        corpus_description: One sentence on what the data is, added to the tool descriptions so the
            model knows when to use them. Defaults to the file name, size and columns.
        include_answer: Also offer an ``answer`` tool that runs the engine's own LLM. Off by default:
            an agent normally reads the sources and writes the answer itself.
        include_grep: Offer the ``grep`` tool, which finds records containing an exact string or
            regular expression. On by default: it makes no embedding or LLM request.
        full_source_paths: Report each passage's source as the full path given to ``setup()``. Off by
            default: a folder index then reports paths relative to the folder (so two files with
            the same name in different subfolders stay distinct), and an absolute path collapses
            to the file name, which keeps local directory names out of the model's context.
        max_result_tokens: Cap on the estimated tokens one call returns (default 2000).
        max_top_k: Largest ``top_k`` a search may use; higher requests are reduced to it.
        max_calls: Optional cap on tool calls per session. ``None`` means no cap.
        max_total_result_tokens: Optional cap on the estimated tokens returned per session.
        max_call_log: How many per-call records ``call_log`` keeps.
        search_mode: The ``search`` tool's default ``mode``: ``"hybrid"`` (default when the engine has
            embeddings and a keyword index), ``"semantic"`` or ``"keyword"``. On an embedding-free
            engine the default is ``"keyword"``, and a per-call ``"semantic"`` or ``"hybrid"`` returns
            a structured error explaining how to enable embeddings. The model can pass another mode
            per call. Independent of the engine's own ``search_mode``, which ``engine.search()`` and
            the ``answer`` tool use.
        weak_similarity_threshold: The search tool flags its results as weak (``weak_results``, with
            a ``weak_reason`` and a hint) when no returned result contains a query word and the best
            cosine similarity is below this value (default 0.3). ``None`` switches this rule off.
        weak_similarity_spread: Results are also flagged when no returned result contains a query
            word, at least three were returned, and their similarities differ by less than this
            (default 0.02): nothing stands out. ``None`` switches this rule off.
        include_sql: Also offer a ``query_table`` tool that runs one read-only SQL SELECT over the
            table or tables (filter, count, sort, aggregate, join several tables by their names
            from ``describe_index``). Needs at least one table in the index and
            ``pip install 'ragsearch[sql]'``. Off by default. See ``ragsearch.sql`` for how
            queries are checked and contained.
        sql_max_rows: Most rows one SQL query may produce before the result is cut (default 1000).
        sql_timeout_seconds: Wall-clock limit of one SQL query (default 10).

    The weak-result signal is a heuristic and makes no LLM call. Cosine similarity ranges differ
    between embedding models (some rarely score below 0.7), so tune or disable the two values for
    your model; ``docs/agent-tools.md`` lists the limits. A keyword search that matches nothing is
    always flagged.

    A session runs from construction, or from the last ``reset_usage()``.
    """

    def __init__(
        self,
        engine: RagSearchEngine,
        *,
        name_prefix: str = "",
        corpus_description: Optional[str] = None,
        include_answer: bool = False,
        include_grep: bool = True,
        full_source_paths: bool = False,
        max_result_tokens: int = DEFAULT_MAX_RESULT_TOKENS,
        max_top_k: int = DEFAULT_MAX_TOP_K,
        max_calls: Optional[int] = None,
        max_total_result_tokens: Optional[int] = None,
        max_call_log: int = 1000,
        search_mode: Optional[str] = None,
        weak_similarity_threshold: Optional[float] = DEFAULT_WEAK_SIMILARITY_THRESHOLD,
        weak_similarity_spread: Optional[float] = DEFAULT_WEAK_SIMILARITY_SPREAD,
        include_sql: bool = False,
        sql_max_rows: int = DEFAULT_MAX_ROWS,
        sql_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ):
        # An embedding-free engine (#182) has no vector index but does have a keyword index, and
        # that is enough for the tools. Only an engine with neither cannot be searched.
        self.embedding_free = bool(
            getattr(
                engine,
                "embedding_free",
                getattr(engine, "embedding_model", None) is None
                and getattr(engine, "vector_db", None) is None,
            )
        )
        if getattr(engine, "vector_db", None) is None and getattr(engine, "lexical_index", None) is None:
            raise ValueError(
                "This engine has no vector index and no keyword index, so it cannot be searched. It "
                "was built without a vector backend (vector_db=None); build it with setup() so the "
                "data is indexed (FAISS by default, ChromaDB with use_chromadb=True, or "
                "embedding_provider=None for keyword and grep search only)."
            )
        if include_answer and getattr(engine, "llm_client", None) is None:
            raise ValueError("include_answer=True needs an engine with an LLM client.")
        if isinstance(max_result_tokens, bool) or not isinstance(max_result_tokens, int) \
                or max_result_tokens < MIN_RESULT_TOKENS:
            raise ValueError(f"max_result_tokens must be an integer >= {MIN_RESULT_TOKENS}")
        if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or max_top_k < 1:
            raise ValueError("max_top_k must be an integer >= 1")
        for label, limit in (("max_calls", max_calls), ("max_total_result_tokens", max_total_result_tokens)):
            if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
                raise ValueError(f"{label} must be a positive integer or None")
        if isinstance(max_call_log, bool) or not isinstance(max_call_log, int) or max_call_log < 0:
            raise ValueError("max_call_log must be an integer >= 0")
        # Keyword and hybrid search need the engine's BM25 index; an engine without one is semantic
        # only. An embedding-free engine is keyword only (#182): its default is keyword, and asking
        # for a semantic or hybrid default is a configuration error here, not a per-call surprise.
        has_keyword_index = getattr(engine, "lexical_index", None) is not None
        if search_mode is None:
            search_mode = "keyword" if self.embedding_free else ("hybrid" if has_keyword_index else "semantic")
        elif self.embedding_free and validate_search_mode(search_mode) != "keyword":
            raise ValueError(embeddings_not_configured_message(validate_search_mode(search_mode)))
        elif validate_search_mode(search_mode) != "semantic" and not has_keyword_index:
            raise ValueError(f"search_mode={search_mode!r} needs an engine with a keyword index (lexical_index).")
        for label, limit in (
            ("weak_similarity_threshold", weak_similarity_threshold),
            ("weak_similarity_spread", weak_similarity_spread),
        ):
            if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float))):
                raise ValueError(f"{label} must be a number or None")

        self.engine = engine
        self.name_prefix = name_prefix
        self.include_answer = include_answer
        self.include_grep = bool(include_grep)
        self.full_source_paths = full_source_paths
        self.max_result_tokens = max_result_tokens
        self.max_top_k = max_top_k
        self.max_calls = max_calls
        self.max_total_result_tokens = max_total_result_tokens
        self.max_call_log = max_call_log
        self.search_mode = search_mode
        # An embedding-free engine keeps all three modes in the schema so that a semantic or hybrid
        # call returns the structured error that explains how to enable embeddings (#182), instead
        # of a bare schema rejection. Its description says only keyword works.
        self.search_modes = list(SEARCH_MODES) if has_keyword_index else ["semantic"]
        self.weak_similarity_threshold = weak_similarity_threshold
        self.weak_similarity_spread = weak_similarity_spread
        # Multi-source index (ADR-0019): the engine names every source and
        # holds each table's own frame. kind is "mixed" when documents and
        # tables sit together; several tables alone stay "table", with the
        # source list and per-record source saying which file a row came from.
        self.sources = [dict(source) for source in (getattr(engine, "sources", None) or [])]
        self.tables = dict(getattr(engine, "tables", None) or {})
        if self.sources:
            source_kinds = {source.get("kind") for source in self.sources}
            self.kind = (
                "mixed" if len(source_kinds) > 1
                else "table" if source_kinds == {"table"}
                else "document"
            )
        else:
            self.kind = "document" if _DOCUMENT_COLUMNS <= set(engine.data.columns) else "table"
        self.corpus_description = (corpus_description or self._default_corpus_description()).strip()
        self.include_sql = bool(include_sql)
        self.sql_max_rows = sql_max_rows
        self.sql_timeout_seconds = sql_timeout_seconds
        self._sql_columns = self._prepare_sql() if self.include_sql else {}

        self._specs = self._build_specs()
        for spec in self._specs:
            if not _TOOL_NAME.match(spec.name):
                raise ValueError(
                    f"Tool name {spec.name!r} is not valid: use letters, digits, '_' and '-', at most "
                    "64 characters. Change name_prefix."
                )
        self._by_name = {spec.name: spec for spec in self._specs}
        self.call_log: List[Dict[str, Any]] = []
        self.reset_usage()

    # --- Definitions ------------------------------------------------------------------------------

    @property
    def specs(self) -> List[ToolSpec]:
        """The tools as provider-neutral ``ToolSpec`` objects."""
        return list(self._specs)

    def anthropic_tools(self) -> List[Dict[str, Any]]:
        """Tool definitions for the Anthropic Messages API (``tools=[...]``)."""
        return [
            {"name": spec.name, "description": spec.description, "input_schema": copy.deepcopy(spec.input_schema)}
            for spec in self._specs
        ]

    def openai_tools(self) -> List[Dict[str, Any]]:
        """Tool definitions for the OpenAI Chat Completions API and compatible servers (``tools=[...]``)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": copy.deepcopy(spec.input_schema),
                },
            }
            for spec in self._specs
        ]

    def _default_corpus_description(self) -> str:
        name = self.engine.file_name
        if self.sources:
            documents = sum(1 for source in self.sources if source.get("kind") == "document")
            tables = [source for source in self.sources if source.get("kind") == "table"]
            parts = []
            if documents:
                parts.append(f"{documents} document{'s' if documents != 1 else ''}")
            if tables:
                rows = sum(int(source.get("records", 0)) for source in tables)
                parts.append(
                    f"{len(tables)} table{'s' if len(tables) != 1 else ''} ({rows} rows)"
                )
            return f"the {' and '.join(parts)} in '{name}' ({len(self.engine.index_data)} records)"
        if self.kind == "document":
            files = self._files()
            if len(files) > 1:
                return (
                    f"the {len(files)} documents in '{name}' "
                    f"({len(self.engine.index_data)} passages)"
                )
            return f"the document '{name}' ({len(self.engine.index_data)} passages)"
        columns = [str(column) for column in self.engine.data.columns]
        shown = ", ".join(columns[:12]) + (", ..." if len(columns) > 12 else "")
        return f"the table '{name}' ({len(self.engine.data)} rows; columns: {shown})"

    def _build_specs(self) -> List[ToolSpec]:
        prefix = self.name_prefix
        unit = {"document": "passages", "table": "rows"}.get(self.kind, "records")
        search_name, record_name = f"{prefix}search", f"{prefix}get_record"
        specs = [
            ToolSpec(
                name=search_name,
                description=self._search_description(unit, record_name),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to look for: a question or description, or the exact "
                            "words, name or identifier to find.",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": self.max_top_k,
                            "default": 5,
                            "description": f"How many results to return (1-{self.max_top_k}, default 5).",
                        },
                        **(
                            {
                                "source": {
                                    "type": "string",
                                    "description": "Optional. Search only this file: a source name from "
                                    f"{prefix}describe_index or a result, or a glob such as '*.pdf' or "
                                    "'contracts/*.pdf'. Default: every file.",
                                }
                            }
                            if self.kind == "document" or self.sources
                            else {}
                        ),
                        "mode": {
                            "type": "string",
                            "enum": list(self.search_modes),
                            "default": self.search_mode,
                            "description": (
                                "How to match (default 'keyword'). This index is keyword-only: it has "
                                "no embeddings, so 'semantic' and 'hybrid' return an error explaining "
                                "how to enable them. Use 'keyword' with the exact words, name or "
                                "identifier to find."
                                if self.embedding_free
                                else f"How to match (default {self.search_mode}): 'hybrid' = meaning "
                                "and exact words together; 'keyword' = exact words only, for identifiers, "
                                "codes, numbers and names; 'semantic' = meaning only."
                                if len(self.search_modes) > 1
                                else "How to match. This index offers 'semantic' only: by meaning."
                            ),
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
                handler=self._search,
            ),
            ToolSpec(
                name=record_name,
                description=(
                    f"Read one record of {self.corpus_description} by the record_id from {search_name}. "
                    "For passages it also gives prev_record_id and next_record_id, the neighbouring "
                    "passages of the same document. If a long value was cut ('truncated'), read the rest "
                    "by passing its name as 'field' and the returned_chars as 'offset'."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "record_id": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "A record_id from search results.",
                        },
                        "field": {
                            "type": "string",
                            "description": "Optional. Read only this long value: 'text', or a field name.",
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "default": 0,
                            "description": "With 'field': the character position to start reading from.",
                        },
                    },
                    "required": ["record_id"],
                    "additionalProperties": False,
                },
                handler=self._get_record,
            ),
            ToolSpec(
                name=f"{prefix}describe_index",
                description=(
                    f"Describe what {search_name} covers: the source, how many records it holds and, for "
                    "tables, the column names and types. Call it once if you are unsure what the data contains."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                handler=self._describe_index,
            ),
        ]
        if self.include_grep:
            specs.append(self._grep_spec())
        if self.include_answer:
            specs.append(
                ToolSpec(
                    name=f"{prefix}answer",
                    description=(
                        f"Ask a question about {self.corpus_description} and get a short answer written by "
                        "another model from the retrieved sources, with numbered citations. Use "
                        f"{search_name} instead when you want to read the sources yourself."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The question to answer."},
                            "top_k": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": self.max_top_k,
                                "default": 5,
                                "description": f"How many sources to retrieve (1-{self.max_top_k}, default 5).",
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                    handler=self._answer,
                )
            )
        if self.include_sql:
            specs.append(self._sql_spec())
        return specs

    def _search_description(self, unit: str, record_name: str) -> str:
        """The search tool's description: what it returns and when to use each mode."""
        ending = (
            "If the result has 'weak_results', follow its hint. "
            f"Results that do not fit the size limit are counted in 'omitted'; use {record_name} "
            "to read a record in full."
        )
        if self.embedding_free:
            return (
                f"Keyword search over {self.corpus_description}. This index is keyword-only (no "
                "embeddings), so write the query with the exact words, name or identifier to find; "
                f"it returns only {unit} that contain a query word, best first, each with a record_id "
                "and a keyword score. It cannot search by meaning: mode='semantic' and mode='hybrid' "
                "return an error explaining how to enable embeddings. " + ending
            )
        if len(self.search_modes) == 1:
            return (
                f"Semantic search over {self.corpus_description}. Returns the most relevant {unit}, "
                "best first, each with a record_id and a similarity score (higher is closer). "
                "Write the query as a natural-language question or description, not keywords. " + ending
            )
        return (
            f"Search {self.corpus_description}. Returns the most relevant {unit}, best first, each with a "
            "record_id, a score and matched_by (how it matched: 'semantic' = by meaning, 'keyword' = it "
            f"contains query words, or both). The default mode is '{self.search_mode}'. "
            "mode='hybrid' combines meaning and exact words and suits most queries. "
            "Use mode='keyword' when the query is an exact identifier, code, number or name (for example "
            f"an id such as 'CLM-1003'): it matches whole words, returns only {unit} that contain them, and "
            "returns nothing if none does. "
            "Use mode='semantic' for a question or description whose wording may differ from the data. "
            "Scores are comparable only within one result list. " + ending
        )

    # --- Dispatch ---------------------------------------------------------------------------------

    def call(self, name: str, arguments: Any = None) -> Dict[str, Any]:
        """Run the tool ``name`` with ``arguments`` (a dict, or a JSON object string) and return JSON-safe data.

        Failures the model can react to are returned as ``{"error": {"type", "message", "hint"}}``
        rather than raised. Error types: ``unknown_tool``, ``invalid_arguments``, ``not_found``,
        ``budget_exhausted`` and ``tool_failed``.
        """
        started = perf_counter()
        self._call_usage = {}
        counted = False
        try:
            if not isinstance(name, str):
                name = str(name)[:80]
            spec = self._by_name.get(name)
            if spec is None:
                raise _ToolError(
                    "unknown_tool",
                    f"There is no tool named {name[:80]!r}.",
                    f"Available tools: {', '.join(self._by_name)}.",
                )
            self._call_budget_chars = self._claim_budget()
            counted = True
            self._usage["calls"] += 1
            validated = self._validate(spec, arguments)
            result = json_safe(spec.handler(**validated))
        except _ToolError as error:
            result = {"error": {"type": error.error_type, "message": error.message}}
            if error.hint:
                result["error"]["hint"] = error.hint
        except Exception as error:  # provider and engine failures: report, do not crash the agent loop
            logger.warning("ragsearch tool %s failed: %s", name, error)
            result = {
                "error": {
                    "type": "tool_failed",
                    "message": f"{type(error).__name__}: {error}",
                    "hint": "This is a failure of the search backend, not of your arguments. Retry once, "
                    "then continue without this tool.",
                }
            }
        self._record_call(name, arguments, result, counted, perf_counter() - started)
        return result

    def call_json(self, name: str, arguments: Any = None) -> str:
        """Like ``call()``, returning the compact JSON string to send back as the tool result."""
        return _dumps(self.call(name, arguments))

    def has_tool(self, name: str) -> bool:
        """True when ``name`` is one of this toolkit's tools."""
        return name in self._by_name

    def anthropic_tool_results(self, content: Any) -> List[Dict[str, Any]]:
        """Run the ``tool_use`` blocks of an Anthropic response and return their ``tool_result`` blocks.

        Pass ``response.content``; send the returned list back as the content of the next user
        message. Blocks for tools that are not this toolkit's are skipped, so results from several
        toolkits (or your own tools) can be concatenated. Errors set ``is_error``.
        """
        results = []
        for block in content or []:
            if _field(block, "type") != "tool_use" or not self.has_tool(_field(block, "name")):
                continue
            result = self.call(_field(block, "name"), _field(block, "input"))
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": _field(block, "id"),
                    "content": _dumps(result),
                    "is_error": "error" in result,
                }
            )
        return results

    def openai_tool_messages(self, tool_calls: Any) -> List[Dict[str, Any]]:
        """Run OpenAI Chat Completions tool calls and return their ``role: "tool"`` messages.

        Pass ``response.choices[0].message.tool_calls``; append the returned messages after the
        assistant message. Calls to tools that are not this toolkit's are skipped.
        """
        messages = []
        for tool_call in tool_calls or []:
            function = _field(tool_call, "function")
            name = _field(function, "name")
            if not self.has_tool(name):
                continue
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _field(tool_call, "id"),
                    "content": self.call_json(name, _field(function, "arguments")),
                }
            )
        return messages

    def _claim_budget(self) -> int:
        """Check the session budgets and return this call's character budget."""
        answer_now = "Do not call more tools; answer with the information you already have."
        if self.max_calls is not None and self._usage["calls"] >= self.max_calls:
            raise _ToolError("budget_exhausted", f"The limit of {self.max_calls} tool calls is used up.", answer_now)
        tokens = self.max_result_tokens
        if self.max_total_result_tokens is not None:
            remaining = self.max_total_result_tokens - self._usage["result_tokens"]
            if remaining < MIN_RESULT_TOKENS:
                raise _ToolError(
                    "budget_exhausted",
                    f"The limit of {self.max_total_result_tokens} tokens of tool results is used up.",
                    answer_now,
                )
            tokens = min(tokens, remaining)
        return int(tokens * CHARS_PER_TOKEN)

    @staticmethod
    def _validate(spec: ToolSpec, arguments: Any) -> Dict[str, Any]:
        """Check ``arguments`` against the tool's schema and return them with defaults applied."""
        properties = spec.input_schema.get("properties", {})
        allowed = ", ".join(properties) or "none"
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):  # the OpenAI API passes arguments as a JSON string
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise _ToolError("invalid_arguments", f"Arguments are not valid JSON: {exc}.") from exc
        if not isinstance(arguments, dict):
            raise _ToolError(
                "invalid_arguments", "Arguments must be a JSON object.", f"Arguments of {spec.name}: {allowed}."
            )
        unknown = [key for key in arguments if key not in properties]
        if unknown:
            raise _ToolError(
                "invalid_arguments",
                f"Unknown argument(s): {', '.join(map(str, unknown))}.",
                f"Arguments of {spec.name}: {allowed}.",
            )
        validated = {}
        for key, schema in properties.items():
            if key not in arguments or arguments[key] is None:
                if key in spec.input_schema.get("required", []):
                    raise _ToolError(
                        "invalid_arguments", f"Missing required argument '{key}'.", schema.get("description", "")
                    )
                if "default" in schema:
                    validated[key] = schema["default"]
                continue
            value = arguments[key]
            if schema["type"] == "string":
                if not isinstance(value, str) or not value.strip():
                    raise _ToolError(
                        "invalid_arguments", f"'{key}' must be a non-empty string.", schema.get("description", "")
                    )
                if key not in _VERBATIM_ARGUMENTS:
                    value = value.strip()
                if "enum" in schema:
                    if value.lower() not in schema["enum"]:
                        raise _ToolError(
                            "invalid_arguments",
                            f"'{key}' must be one of: {', '.join(schema['enum'])}; got {value!r}.",
                            schema.get("description", ""),
                        )
                    value = value.lower()
            elif schema["type"] == "integer":
                if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
                    value = int(value)
                elif isinstance(value, float) and value.is_integer():
                    value = int(value)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise _ToolError(
                        "invalid_arguments", f"'{key}' must be an integer.", schema.get("description", "")
                    )
                if "minimum" in schema and value < schema["minimum"]:
                    raise _ToolError(
                        "invalid_arguments",
                        f"'{key}' must be at least {schema['minimum']}, got {value}.",
                        schema.get("description", ""),
                    )
            validated[key] = value
        return validated

    # --- Tools ------------------------------------------------------------------------------------

    def _record(self, record_id: int) -> Dict[str, Any]:
        """One indexed record as JSON-safe data: ``text`` for passages, ``fields`` for table rows.

        A multi-source record (ADR-0019) also names its ``source`` file and
        ``kind``, and a table row its SQL ``table`` name, so two files with
        the same name and two tables with the same columns stay distinct.
        """
        row = self.engine.index_data.iloc[record_id].to_dict()
        item: Dict[str, Any] = {"record_id": int(record_id)}
        chunked = "chunk_index" in row
        row_kind = row.get("source_kind") if self.sources else None
        if row_kind == "table":
            metadata = row.get("metadata")
            item["fields"] = json_safe(metadata) if isinstance(metadata, dict) else {}
            item["kind"] = "table"
            if row.get("table_name"):
                item["table"] = str(row["table_name"])
            source = self._source(row.get("source_path"))
            if source:
                item["source"] = source
            if chunked and int(row["chunk_index"]):
                # A row split by a caller-chosen chunking strategy: the chunk
                # text says which part matched; fields hold the whole row.
                item["text"] = RagSearchEngine._result_text(row)
                item["chunk_index"] = int(row["chunk_index"])
            return item
        if self.kind in ("document", "mixed") or chunked:
            item["text"] = RagSearchEngine._result_text(row)
            source = self._source(row.get("source_path"))
            if source:
                item["source"] = source
            if row_kind:
                item["kind"] = str(row_kind)
            if chunked:
                item["chunk_index"] = int(row["chunk_index"])
            metadata = row.get("metadata")
            if self.kind in ("document", "mixed") and isinstance(metadata, dict) and metadata:
                item["metadata"] = json_safe(metadata)
        if self.kind == "table" and not self.sources:
            item["fields"] = {
                str(key): json_safe(value) for key, value in row.items() if key not in _INTERNAL_COLUMNS
            }
        return item

    def _source(self, source_path: Any) -> str:
        source = RagSearchEngine._normalize_optional_text(source_path)
        if self.full_source_paths or not source:
            return source
        # A relative source is already the display path (relative to the folder
        # for a folder index, ADR-0016), and keeping the folders is what tells
        # two files with the same name apart. An absolute path collapses to the
        # file name, so local directory names stay out of the model's context.
        if source.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", source):
            return _file_name(source)
        return source

    def _files(self) -> List[Dict[str, Any]]:
        """The source files in the index with their passage counts, in indexing order."""
        frame = self.engine.index_data
        if "source_path" not in frame.columns:
            return []
        counts: Dict[str, int] = {}
        for value in frame["source_path"].tolist():
            source = self._source(value)
            if source:
                counts[source] = counts.get(source, 0) + 1
        return [{"source": source, "records": count} for source, count in counts.items()]

    def _allowed_record_ids(self, source: Optional[str]) -> Optional[set]:
        """Record ids for a tool ``source`` argument, as a structured error when unknown.

        The argument is matched against the sources the tools report, so the
        name from describe_index or a result works as sent; a full path also
        works when the engine knows it.
        """
        if source is None:
            return None
        frame = self.engine.index_data
        if "source_path" not in frame.columns:
            raise _ToolError(
                "invalid_arguments",
                "'source' narrows an index to one source file; this index is a single table.",
                "Leave 'source' out to search every record.",
            )
        try:
            return self.engine._source_record_ids(source)
        except ValueError:
            pass
        # The tools may report a shorter source than the engine stores (the
        # file name of an absolute path); match against what was reported.
        def matches(candidate: str) -> bool:
            return candidate == source or source_glob_matches(candidate, source)

        allowed = {
            index
            for index, value in enumerate(frame["source_path"].tolist())
            if matches(self._source(value))
        }
        if allowed:
            return allowed
        files = [item["source"] for item in self._files()]
        shown = ", ".join(files[:10]) + (f", and {len(files) - 10} more" if len(files) > 10 else "")
        raise _ToolError(
            "invalid_arguments",
            f"No source file matches {source!r}.",
            f"Files in this index: {shown}. Use one of these as 'source', or a glob such as '*.pdf', "
            f"or leave 'source' out to search every file. {self.name_prefix}describe_index lists them.",
        )

    def _neighbours(self, record_id: int) -> Dict[str, int]:
        """Ids of the previous and next passage of the same source record, when it was chunked."""
        frame = self.engine.index_data
        if "source_record_id" not in frame.columns:
            return {}
        source = frame.iloc[record_id]["source_record_id"]
        neighbours = {}
        if record_id > 0 and frame.iloc[record_id - 1]["source_record_id"] == source:
            neighbours["prev_record_id"] = record_id - 1
        if record_id + 1 < len(frame) and frame.iloc[record_id + 1]["source_record_id"] == source:
            neighbours["next_record_id"] = record_id + 1
        return neighbours

    def _search(
        self, query: str, top_k: int = 5, mode: Optional[str] = None, source: Optional[str] = None
    ) -> Dict[str, Any]:
        top_k = min(top_k, self.max_top_k)
        mode = mode or self.search_mode
        if self.embedding_free and mode != "keyword":
            raise _ToolError(
                "embeddings_not_configured",
                embeddings_not_configured_message(mode),
                "Retry with mode='keyword' and the exact words to find, or use grep for an exact "
                "string. To search by meaning, the index must be rebuilt with an embedding provider.",
            )
        # Resolved before any embedding request, so an unknown source spends nothing.
        self._allowed_record_ids(source)
        if mode != "keyword":  # keyword search reads the in-memory index: no embedding request
            self._call_usage = {"embedding_requests": 1, "embedding_input_tokens": estimate_tokens(query)}
        try:
            results = self.engine.search(query, top_k=top_k, mode=mode, source=source)
        except ValueError:
            # The reported source can be shorter than the stored path (the file
            # name of an absolute path); narrow by record id instead.
            allowed = self._allowed_record_ids(source)
            results = [
                result
                for result in self.engine.search(query, top_k=len(self.engine.index_data), mode=mode)
                if int(result["citation"]["record_id"]) in (allowed or set())
            ][:top_k]

        response: Dict[str, Any] = {"mode": mode, "results": []}
        weak_hint = ""
        weak_reason = self._weak_reason(query, mode, results)
        if weak_reason:
            response["weak_results"] = True
            response["weak_reason"] = weak_reason
            weak_hint = (_WEAK_HINTS_EMBEDDING_FREE if self.embedding_free else _WEAK_HINTS)[weak_reason]

        # What is left for the records once the envelope, the flags and the hints are paid for.
        budget = self._call_budget_chars - _ENVELOPE_CHARS - len(_dumps(response)) - len(weak_hint)
        items: List[Dict[str, Any]] = response["results"]
        used = 0
        any_truncated = False
        for result in results:
            record = self._record(int(result["citation"]["record_id"]))
            item = {
                "record_id": record.pop("record_id"),
                "score": self._result_score(result, mode),
                "matched_by": list(result.get("matched_by") or [mode]),
                **record,
            }
            size = len(_dumps(item)) + 1
            if used + size > budget:
                if not items:  # always return the best match, shortened to fit
                    items.append(_fit_to_chars(item, budget))
                    any_truncated = True
                break
            items.append(item)
            used += size

        omitted = len(results) - len(items)
        record_tool = f"{self.name_prefix}get_record"
        hints = [weak_hint] if weak_hint else []
        if omitted:
            response["omitted"] = omitted
            hints.append(
                f"{omitted} lower-ranked result(s) did not fit the size limit; search again with a "
                "narrower query to see them."
            )
        if any_truncated:
            hints.append(
                f"A long value was cut ('truncated'); read on with {record_tool}(record_id, field=<name>, "
                "offset=<returned_chars>)."
            )
        if hints:
            response["hint"] = " ".join(hints)
        return response

    @staticmethod
    def _result_score(result: Dict[str, Any], mode: str) -> float:
        """The score that ordered ``result``: cosine similarity, BM25 score, or the fused score.

        The fused score is half the similarity (rescaled over the candidates) and half the share of
        the query that the record contains: 1.0 means "the closest record, and it holds the whole
        query", 0.5 "one of the two". The bonus of a record that holds an identifier from the query
        is not shown: the value stops at 1.0.
        """
        if mode == "hybrid" and result.get("fusion_score") is not None:
            return round(min(float(result["fusion_score"]), 1.0), 4)
        if mode == "keyword" and result.get("keyword_score") is not None:
            return round(float(result["keyword_score"]), 4)
        return round(float(result.get("similarity") or 0.0), 4)

    def _weak_reason(self, query: str, mode: str, results: List[Dict[str, Any]]) -> str:
        """Why ``results`` look weak, or "" when they do not. Makes no embedding or LLM request.

        - Nothing returned: in keyword mode ``no_keyword_match``, or ``only_common_words`` when the
          query's words are in the data but each in more than half of the records, which keyword
          ranking ignores; ``no_results`` in the other modes.
        - Semantic and hybrid: no returned record contains a query word (per the engine's keyword
          index; a word found in more than half of the records counts only when every query word
          is in the data), and either the best
          cosine similarity is below ``weak_similarity_threshold`` or, with three or more results,
          the similarities differ by less than ``weak_similarity_spread``.

        A keyword-mode result always contains a query word, so it is never flagged.
        """
        index = getattr(self.engine, "lexical_index", None)
        if not results:
            if mode != "keyword":
                return "no_results"
            # Words that are in the data but in too many records to rank by are not "no match".
            if index is not None and index.query_terms(query, include_common=True):
                return "only_common_words"
            return "no_keyword_match"
        if mode == "keyword" or index is None:
            return ""
        record_ids = [int(result["citation"]["record_id"]) for result in results]
        if index.matching(query, record_ids):
            return ""
        # Words in more than half of the records say little, so they do not count as overlap, unless
        # the query has nothing else: when every query word is in the data and the results contain
        # them, there is no sign of a miss ('water damage' in a table of water damage claims).
        words = set(tokenize(query))
        if (
            words
            and len(index.query_terms(query, include_common=True)) == len(words)
            and index.matching(query, record_ids, include_common=True)
        ):
            return ""
        similarities = [float(result["similarity"]) for result in results if result.get("similarity") is not None]
        if not similarities:
            return ""
        threshold, spread = self.weak_similarity_threshold, self.weak_similarity_spread
        if threshold is not None and max(similarities) < threshold:
            return "no_keyword_overlap_low_similarity"
        if spread is not None and len(similarities) >= 3 and max(similarities) - min(similarities) < spread:
            return "no_keyword_overlap_flat_similarity"
        return ""

    def _check_record_id(self, record_id: int) -> None:
        total = len(self.engine.index_data)
        if record_id >= total:
            raise _ToolError(
                "not_found",
                f"There is no record {record_id}.",
                f"Record ids come from {self.name_prefix}search results; this index has ids 0 to {total - 1}.",
            )

    def _get_record(self, record_id: int, field: Optional[str] = None, offset: int = 0) -> Dict[str, Any]:
        self._check_record_id(record_id)
        item = self._record(record_id)
        budget = self._call_budget_chars - _ENVELOPE_CHARS
        if field is None:
            item.update(self._neighbours(record_id))
            item = _fit_to_chars(item, budget)
            if "truncated" in item:
                item["hint"] = (
                    f"Read the rest of a cut value with {self.name_prefix}get_record(record_id, "
                    "field=<name>, offset=<returned_chars>)."
                )
            return item

        if field == "text" and isinstance(item.get("text"), str):
            value = item["text"]
        else:
            value = item.get("fields", {}).get(field)
        if not isinstance(value, str):
            readable = (["text"] if isinstance(item.get("text"), str) else []) + [
                key for key, entry in item.get("fields", {}).items() if isinstance(entry, str)
            ]
            raise _ToolError(
                "invalid_arguments",
                f"Record {record_id} has no text value named '{field}'.",
                f"Values that can be read with 'field': {', '.join(readable) or 'none'}.",
            )
        if offset > len(value):
            raise _ToolError(
                "invalid_arguments",
                f"offset {offset} is past the end of '{field}' ({len(value)} characters).",
            )
        cap = budget
        while True:
            piece = value[offset:offset + cap]
            end = offset + len(piece)
            response = {
                "record_id": record_id,
                "field": field,
                "offset": offset,
                "value": piece,
                "total_chars": len(value),
                "next_offset": end if end < len(value) else None,
            }
            if len(_dumps(response)) <= budget or cap <= 1:
                return response
            cap = int(cap * 0.8)

    def _grep_spec(self) -> ToolSpec:
        prefix = self.name_prefix
        unit = {"document": "passages", "table": "rows"}.get(self.kind, "records")
        if self.sources and self.kind == "mixed":
            field_help = (
                "Optional. 'text' searches the document passages; a column name searches that "
                f"column in the tables (names are listed by {prefix}describe_index). "
                "Default: document text and every table column."
            )
        elif self.kind == "document":
            field_help = "Optional. Only 'text', the passage text, can be searched; it is the default."
        else:
            field_help = (
                f"Optional. Search only this column (names are listed by {prefix}describe_index). "
                "Default: every column."
            )
        return ToolSpec(
            name=f"{prefix}grep",
            description=(
                f"Find every one of the {unit} of {self.corpus_description} that contains an exact string. "
                f"Use it when {prefix}search is the wrong fit: for part of a word or identifier (such as "
                "'CLM-10'), an exact multi-word phrase, a pattern, a value in one named column, or when you "
                f"need all occurrences and their count. For a whole identifier, name or topic, {prefix}search "
                "is better: it ranks results, and its keyword mode matches whole words. The pattern is a literal "
                "substring, case-insensitive, unless you set 'regex'. Returns matches in record order, each "
                "with record_id, the field that matched and a short snippet around the first occurrence, plus "
                f"total_matches; read a whole record with {prefix}get_record. "
                + (
                    "Each passage is searched on its own, so a phrase that runs from one passage into the "
                    "next is not found: on no match, try a shorter part of the phrase before concluding "
                    "that it is absent."
                    if self.kind in ("document", "mixed")
                    else "No match means the string is not in the data."
                )
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": (
                            "The exact text to find, or a regular expression when 'regex' is true. "
                            f"At most {_grep.MAX_PATTERN_CHARS} characters."
                        ),
                    },
                    "field": {"type": "string", "description": field_help},
                    **(
                        {
                            "source": {
                                "type": "string",
                                "description": "Optional. Search only this file: a source name from "
                                f"{prefix}describe_index or a result, or a glob such as '*.pdf'. "
                                "Default: every file.",
                            }
                        }
                        if self.kind == "document"
                        else {}
                    ),
                    "ignore_case": {
                        "type": "boolean",
                        "default": True,
                        "description": "Match upper and lower case alike (default true).",
                    },
                    "regex": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Treat 'pattern' as a Python regular expression (default false: literal text). "
                            "Keep it simple: backreferences, quantifiers or alternations inside a repeated "
                            "group such as (a+)+, and several open-ended quantifiers (*, +) in one pattern "
                            "are rejected (one is always accepted, two only in a short pattern), and a match "
                            f"longer than {_grep.REGEX_OVERLAP_CHARS} characters can be missed."
                        ),
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_GREP_MATCHES,
                        "default": DEFAULT_GREP_MATCHES,
                        "description": (
                            f"How many matches to return (1-{MAX_GREP_MATCHES}, default {DEFAULT_GREP_MATCHES})."
                        ),
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            handler=self._grep,
        )

    @staticmethod
    def _flag(name: str, value: Any) -> bool:
        """A boolean argument; models sometimes send it as the string 'true' or 'false'."""
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        if not isinstance(value, bool):
            raise _ToolError("invalid_arguments", f"'{name}' must be true or false.")
        return value

    @staticmethod
    def _grep_text(value: Any) -> Optional[str]:
        """A stored value as the text grep scans: strings as they are, other values as their JSON text."""
        if isinstance(value, str):
            return value
        value = json_safe(value)
        if value is None or isinstance(value, str):
            return value
        return _dumps(value)

    def _grep_fields(self) -> List[Any]:
        """The searchable values, as ``(field name, one value per indexed record)`` pairs."""
        frame = self.engine.index_data
        if self.sources:
            # Documents are searched by their passage text, table rows by
            # their own columns (ADR-0019). The rendered row text is not a
            # field, so one occurrence is counted once, in its column.
            kinds = frame["source_kind"].tolist() if "source_kind" in frame.columns else []
            fields: List[Any] = []
            if any(kind == "document" for kind in kinds):
                chunked = "chunk_index" in frame.columns
                texts = frame["text"].tolist() if "text" in frame.columns else [None] * len(frame)
                chunks = (
                    frame["combined_text"].tolist()
                    if "combined_text" in frame.columns else [None] * len(frame)
                )
                values = []
                for kind, chunk, text in zip(kinds, chunks, texts):
                    if kind != "document":
                        values.append(None)
                    else:
                        row = (
                            {"chunk_index": 0, "combined_text": chunk, "text": text}
                            if chunked else {"combined_text": chunk, "text": text}
                        )
                        values.append(RagSearchEngine._result_text(row))
                fields.append(("text", values))
            columns: List[str] = []
            for source in self.sources:
                for column in source.get("columns") or []:
                    if column not in columns:
                        columns.append(column)
            metadata = frame["metadata"].tolist() if "metadata" in frame.columns else []
            for column in columns:
                fields.append((
                    column,
                    [
                        entry.get(column) if kind == "table" and isinstance(entry, dict) else None
                        for kind, entry in zip(kinds, metadata)
                    ],
                ))
            return fields
        if self.kind == "document":
            chunked = "chunk_index" in frame.columns
            texts = frame["text"].tolist() if "text" in frame.columns else [None] * len(frame)
            chunks = frame["combined_text"].tolist() if "combined_text" in frame.columns else [None] * len(frame)
            rows = (
                {"chunk_index": 0, "combined_text": chunk, "text": text} if chunked
                else {"combined_text": chunk, "text": text}
                for chunk, text in zip(chunks, texts)
            )
            return [("text", [RagSearchEngine._result_text(row) for row in rows])]
        return [(str(column), frame[column].tolist()) for column in frame.columns if column not in _INTERNAL_COLUMNS]

    def _grep(
        self,
        pattern: str,
        field: Optional[str] = None,
        ignore_case: bool = True,
        regex: bool = False,
        max_matches: int = DEFAULT_GREP_MATCHES,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        ignore_case = self._flag("ignore_case", ignore_case)
        regex = self._flag("regex", regex)
        max_matches = min(max_matches, MAX_GREP_MATCHES)
        try:
            compiled = _grep.compile_pattern(pattern, regex=regex, ignore_case=ignore_case)
        except _grep.PatternError as error:
            raise _ToolError("invalid_arguments", error.message, error.hint) from error

        fields = self._grep_fields()
        if field is not None:
            names = [name for name, _ in fields]
            fields = [entry for entry in fields if entry[0] == field]
            if not fields:
                shown = ", ".join(names[:40]) + (", ..." if len(names) > 40 else "")
                if len(shown) > 600:
                    shown = shown[:600] + "..."
                raise _ToolError(
                    "invalid_arguments",
                    f"There is no field named '{field[:80]}' to search.",
                    f"Fields that can be searched: {shown or 'none'}.",
                )

        frame = self.engine.index_data
        record_ids: Any = range(len(frame))
        allowed = self._allowed_record_ids(source)
        if allowed is not None:
            record_ids = [index for index in record_ids if index in allowed]
        if "chunk_index" in frame.columns and (self.kind == "table" or self.sources):
            # A chunked table row repeats its columns in every chunk; report
            # it once, at its first chunk. Document chunks stay separate.
            kinds = (
                frame["source_kind"].tolist()
                if "source_kind" in frame.columns else ["table"] * len(frame)
            )
            record_ids = [
                index
                for index, chunk in enumerate(frame["chunk_index"].tolist())
                if chunk == 0 or kinds[index] != "table"
            ]

        budget = self._call_budget_chars - _ENVELOPE_CHARS
        deadline = perf_counter() + _grep.REGEX_SECONDS if regex else None
        matches: List[Dict[str, Any]] = []
        used = total = records_matched = 0
        full = False
        try:
            for record_id in record_ids:
                matched = False
                for name, values in fields:
                    value = values[record_id]
                    text = self._grep_text(value)
                    found = _grep.first_match(compiled, text, windowed=regex, deadline=deadline) if text else None
                    if found is None:
                        continue
                    total += 1
                    matched = True
                    if full or len(matches) >= max_matches:
                        continue
                    start, end, occurrences = found
                    entry: Dict[str, Any] = {
                        "record_id": int(record_id),
                        "field": name,
                        "snippet": _grep.snippet(text, start, end),
                    }
                    if (self.kind == "document" or self.sources) and "source_path" in frame.columns:
                        entry_source = self._source(frame["source_path"].iloc[record_id])
                        if entry_source:
                            entry["source"] = entry_source
                    if isinstance(value, str):  # a position get_record(record_id, field, offset) can read from
                        entry["offset"] = start
                    if occurrences > 1:
                        entry["occurrences"] = occurrences
                    while not matches and entry["snippet"] and len(_dumps(entry)) + 1 > budget:
                        entry["snippet"] = entry["snippet"][: len(entry["snippet"]) // 2]
                    size = len(_dumps(entry)) + 1
                    if used + size > budget:
                        full = True  # keep counting, so the model learns how many matches there are
                        continue
                    matches.append(entry)
                    used += size
                records_matched += 1 if matched else 0
        except _grep.PatternError as error:  # the regex deadline
            raise _ToolError("invalid_arguments", error.message, error.hint) from error

        response: Dict[str, Any] = {"matches": matches, "total_matches": total, "records_matched": records_matched}
        if not total:
            response["hint"] = (
                f"Nothing contains this {'regular expression' if regex else 'exact text'}. Try a shorter or "
                f"differently spelled pattern, or use {self.name_prefix}search"
                + (" with other exact words." if self.embedding_free else " to search by meaning.")
                + (
                    " A phrase that runs from one passage into the next is not found; try part of it."
                    if self.kind in ("document", "mixed")
                    else ""
                )
            )
        elif total > len(matches):
            response["omitted"] = total - len(matches)
            response["hint"] = (
                f"{total - len(matches)} more match(es) are not shown. Make the pattern more specific or "
                "pass 'field' to see fewer."
            )
        return response

    def _describe_index(self) -> Dict[str, Any]:
        engine = self.engine
        description: Dict[str, Any] = {
            "source": engine.file_name,
            "kind": self.kind,
            "records": int(len(engine.index_data)),
            "record_ids": f"0 to {len(engine.index_data) - 1}",
        }
        if self.sources:
            # Every source with its kind and counts (ADR-0019): records is
            # what the index holds from it (passages or rows), source_records
            # what the file held before chunking. A table also names its SQL
            # table and columns, so query_table can be written from this.
            indexed = {item["source"]: item["records"] for item in self._files()}
            described_sources = []
            for source in self.sources:
                entry: Dict[str, Any] = {
                    "source": self._source(source.get("source", "")),
                    "kind": source.get("kind", ""),
                    "records": int(indexed.get(self._source(source.get("source", "")), 0)),
                    "source_records": int(source.get("records", 0)),
                }
                if source.get("kind") == "table":
                    entry["table"] = source.get("table_name", "")
                    frame = self.tables.get(source.get("table_name", ""))
                    if frame is not None:
                        entry["columns"] = [
                            {"name": str(column), "type": _column_type(dtype)}
                            for column, dtype in frame.dtypes.items()
                        ]
                described_sources.append(entry)
            description["sources"] = described_sources
            description["documents"] = sum(
                int(source.get("records", 0))
                for source in self.sources if source.get("kind") == "document"
            )
            description["tables"] = sum(
                1 for source in self.sources if source.get("kind") == "table"
            )
            if self.tables:
                description["sql_tables"] = list(self.tables)
            files = self._files()
            if files:
                description["files"] = files
        elif self.kind == "table":
            description["columns"] = [
                {"name": str(column), "type": _column_type(dtype)} for column, dtype in engine.data.dtypes.items()
            ]
        else:
            description["documents"] = int(len(engine.data))
            files = self._files()
            if files:
                description["files"] = files
        if len(engine.index_data) != len(engine.data) or self.kind in ("document", "mixed"):
            description["chunking"] = engine.chunking_id
        description["embedding_model"] = engine.embedding_model_id
        description["embedding_free"] = bool(self.embedding_free)
        description["search_modes"] = ["keyword"] if self.embedding_free else list(self.search_modes)
        description["tools"] = list(self._by_name)
        # A very wide table: list the columns that fit and count the rest.
        # A folder of many files: the same, for the file list (ADR-0016).
        # Many sources: table columns go first, then whole sources (ADR-0019).
        budget = self._call_budget_chars - _ENVELOPE_CHARS
        columns = description.get("columns", [])
        while columns and len(_dumps(description)) > budget:
            columns.pop()
            description["columns_omitted"] = len(engine.data.columns) - len(columns)
        described = description.get("sources", [])
        total_sources = len(described)
        while described and len(_dumps(description)) > budget:
            widest = max(described, key=lambda item: len(item.get("columns") or []))
            if widest.get("columns"):
                widest["columns"].pop()
                widest["columns_omitted"] = widest.get("columns_omitted", 0) + 1
            else:
                described.pop()
                description["sources_omitted"] = total_sources - len(described)
        files = description.get("files", [])
        total_files = len(files)
        while files and len(_dumps(description)) > budget:
            files.pop()
            description["files_omitted"] = total_files - len(files)
        return description

    def _answer(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        top_k = min(top_k, self.max_top_k)
        payload = self.engine.answer(query, top_k=top_k)
        answer_text = str(payload.get("answer", ""))
        prompt = RagSearchEngine._build_answer_prompt(query, [], context=payload.get("context", ""))
        embeds = not self.embedding_free and getattr(self.engine, "search_mode", "semantic") != "keyword"
        self._call_usage = {
            "embedding_requests": 1 if embeds else 0,
            "embedding_input_tokens": estimate_tokens(query) if embeds else 0,
            "llm_requests": 1,
            "llm_input_tokens": estimate_tokens(prompt),
            "llm_output_tokens": estimate_tokens(answer_text),
        }
        budget = self._call_budget_chars - _ENVELOPE_CHARS
        response: Dict[str, Any] = {"answer": answer_text, "citations": []}
        if payload.get("context_truncated"):
            response["context_truncated"] = True
        if len(_dumps(response)) > budget:  # a very long answer: keep what fits
            response["answer_truncated"] = True
            response["answer"] = answer_text[: max(0, budget - len(_dumps({**response, "answer": ""})))]
            while len(_dumps(response)) > budget and response["answer"]:
                response["answer"] = response["answer"][: int(len(response["answer"]) * 0.8)]

        # Citations in order while they fit: first without their excerpt, then not at all.
        citations = payload.get("citations", [])
        reserve = len(',"citations_omitted":9999')
        for number, citation in enumerate(citations, start=1):
            entry = {
                "n": number,
                "record_id": citation.get("record_id"),
                "excerpt": citation.get("excerpt", ""),
            }
            if citation.get("source_path"):
                entry["source"] = self._source(citation["source_path"])
            if citation.get("page"):
                entry["page"] = citation["page"]
            response["citations"].append(entry)
            if len(_dumps(response)) + reserve > budget:
                entry.pop("excerpt")
            if len(_dumps(response)) + reserve > budget:
                response["citations"].pop()
                response["citations_omitted"] = len(citations) - len(response["citations"])
                break
        return response

    # --- SQL (opt-in, #148) -----------------------------------------------------------------------

    def _sql_tables(self) -> Dict[str, Any]:
        """The frames query_table may read, by SQL name (ADR-0019).

        A multi-source engine carries its named tables (plus the ``data``
        alias when exactly one table sits beside documents); a single table
        is ``data``, as it has always been.
        """
        if self.tables:
            return dict(self.tables)
        if self.kind == "table" and not self.sources:
            return {SQL_TABLE_NAME: self.engine.data}
        return {}

    def _prepare_sql(self) -> Dict[str, list]:
        """Check that the SQL tool can be offered; return each table's (column, DuckDB type) pairs."""
        tables = self._sql_tables()
        if not tables:
            raise ValueError(
                "include_sql=True needs a table (CSV, JSON or Parquet). This engine indexes "
                "documents only, which have no columns to query. Name a table in the setup() "
                "list beside the documents to query it."
            )
        try:
            check_limits(self.sql_max_rows, self.sql_timeout_seconds)
        except ValueError as error:
            raise ValueError(f"sql_{error}") from error
        try:
            columns = describe_tables(tables)
            self._sql_reserved = reserved_words()
            return columns
        except MissingOptionalDependencyError as error:
            raise ValueError(f"include_sql=True is not available. {error.message}") from error
        except SqlQueryError as error:
            raise ValueError(f"include_sql=True is not available for this table. {error.message}") from error

    def _sql_column_list(self, limit: int, table: Optional[str] = None) -> str:
        """Column names and types for the model, e.g. ``claim_id VARCHAR, "claim type" VARCHAR``."""
        reserved = getattr(self, "_sql_reserved", frozenset())
        columns = self._sql_columns.get(table or SQL_TABLE_NAME, [])

        def written(name: str) -> str:
            plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.lower() not in reserved
            return name if plain else _quote_identifier(name)

        shown = [f"{written(name)} {kind}" for name, kind in columns[:limit]]
        rest = len(columns) - len(shown)
        return ", ".join(shown) + (
            f", and {rest} more (run DESCRIBE {table or SQL_TABLE_NAME})" if rest > 0 else ""
        )

    def _sql_table_summary(self, column_limit: int) -> str:
        """Each SQL table with its row count and columns, for the tool description."""
        tables = self._sql_tables()
        parts = []
        for name, frame in tables.items():
            parts.append(
                f"{name} ({len(frame)} rows; columns: {self._sql_column_list(column_limit, name)})"
            )
        return "; ".join(parts)

    def _sql_spec(self) -> ToolSpec:
        search_name = f"{self.name_prefix}search"
        tables = self._sql_tables()
        if list(tables) == [SQL_TABLE_NAME]:
            opening = (
                f"Run one read-only SQL query over {self.corpus_description} to filter, count, sort or "
                f"aggregate exactly, which {search_name} cannot do. The table is named {SQL_TABLE_NAME} and "
                f"has {len(self.engine.data)} rows; write FROM {SQL_TABLE_NAME}, not the file name. "
                f"Columns: {self._sql_column_list(60)}. "
            )
            example = f"SELECT count(*) FROM {SQL_TABLE_NAME}."
            allowed = "no other tables"
        else:
            opening = (
                f"Run one read-only SQL query over the tables in {self.corpus_description} to filter, "
                f"count, sort, aggregate or join exactly, which {search_name} cannot do. "
                f"Tables: {self._sql_table_summary(30)}. Write FROM <table name>, not the file name; "
                "join tables on their shared columns. "
            )
            first = next(iter(tables))
            example = f"SELECT count(*) FROM {first}."
            allowed = "no other tables"
        return ToolSpec(
            name=f"{self.name_prefix}query_table",
            description=(
                opening
                + "Write a single SELECT in DuckDB SQL; put a column name in double quotes if it has spaces "
                "or is an SQL keyword, and compare text with ILIKE for case-insensitive matches. Nothing "
                f"else is allowed: {allowed}, no files, no changes. Returns 'columns' and 'rows' "
                f"(at most {self.sql_max_rows} rows, fewer if they do not fit the size limit; "
                "'truncated' says so), so prefer aggregates and LIMIT over reading many rows. "
                f"Use {search_name} to find rows by meaning."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": (
                            f"One SELECT statement over the table(s) {', '.join(tables)}, e.g. {example}"
                        ),
                    },
                },
                "required": ["sql"],
                "additionalProperties": False,
            },
            handler=self._query_table,
        )

    def _sql_error_hint(self, kind: str) -> str:
        tables = self._sql_tables()
        if kind in ("timeout", "resources"):
            return "Make the query cheaper: filter with WHERE, aggregate, and do not join the table with itself."
        if kind == "rejected":
            if list(tables) == [SQL_TABLE_NAME]:
                return f"Send one SELECT statement that reads only the table {SQL_TABLE_NAME}."
            return (
                "Send one SELECT statement that reads only the tables "
                + ", ".join(tables)
                + "."
            )
        if list(tables) == [SQL_TABLE_NAME]:
            return (
                f"Correct the SQL (DuckDB dialect) and call again. The table is {SQL_TABLE_NAME}; "
                f"columns: {self._sql_column_list(30)}."
            )
        return (
            "Correct the SQL (DuckDB dialect) and call again. Tables: "
            + self._sql_table_summary(15)
            + "."
        )

    def _query_table(self, sql: str) -> Dict[str, Any]:
        try:
            result = run_readonly_query(
                self._sql_tables(), sql,
                max_rows=self.sql_max_rows, timeout_seconds=self.sql_timeout_seconds,
            )
        except SqlQueryError as error:
            raise _ToolError("invalid_arguments", error.message, self._sql_error_hint(error.kind)) from error

        budget = self._call_budget_chars - _ENVELOPE_CHARS - len(_dumps(result.columns))
        if budget <= 0:
            raise _ToolError(
                "invalid_arguments",
                f"The result has {len(result.columns)} columns, which do not fit the size limit.",
                "Select fewer columns.",
            )
        rows: List[List[Any]] = []
        used = 0
        values_cut = False
        for row in result.rows:
            item = json_safe(list(row))
            size = len(_dumps(item)) + 1
            if used + size > budget:
                if not rows:  # always return the first row, with its long text values shortened to fit
                    fitted = _fit_to_chars({"fields": {str(index): value for index, value in enumerate(item)}}, budget)
                    if "fields" in fitted:
                        rows.append(list(fitted["fields"].values()))
                        values_cut = True
                break
            rows.append(item)
            used += size

        def response() -> Dict[str, Any]:
            hints = []
            if result.truncated:
                hints.append(
                    f"The query produces more than {self.sql_max_rows} rows and was cut there. Aggregate "
                    "(count, sum, avg, GROUP BY) or narrow it with WHERE."
                )
            if len(rows) < len(result.rows):
                hints.append(
                    f"{len(rows)} of {len(result.rows)} fetched rows fit the size limit. Select fewer columns, "
                    f"aggregate, or page with ORDER BY ... LIMIT {max(len(rows), 1)} OFFSET n."
                )
            if values_cut and rows:
                hints.append("A long value was cut to fit; shorten values in SQL, e.g. left(column, 200).")
            payload: Dict[str, Any] = {
                "columns": result.columns,
                "rows": rows,
                "rows_returned": len(rows),
                # Known only when the query ran to its end, i.e. the row limit was not reached.
                "rows_total": None if result.truncated else len(result.rows),
                "truncated": bool(hints),
            }
            if hints:
                payload["hint"] = " ".join(hints)
            return payload

        while rows and len(_dumps(response())) > self._call_budget_chars:
            rows.pop()
        return response()

    # --- Usage ------------------------------------------------------------------------------------

    def reset_usage(self) -> None:
        """Start a new session: clear the usage totals, the call log and the session budgets."""
        self._usage = {
            "calls": 0,
            "errors": 0,
            "rejected_calls": 0,
            "result_tokens": 0,
            "embedding_requests": 0,
            "embedding_input_tokens": 0,
            "llm_requests": 0,
            "llm_input_tokens": 0,
            "llm_output_tokens": 0,
            "latency_ms": 0.0,
        }
        self._by_tool = {name: {"calls": 0, "errors": 0, "result_tokens": 0} for name in self._by_name}
        self._call_usage: Dict[str, int] = {}
        self._call_budget_chars = int(self.max_result_tokens * CHARS_PER_TOKEN)
        self.call_log.clear()

    def _record_call(self, name: str, arguments: Any, result: Dict[str, Any], counted: bool, seconds: float) -> None:
        error_type = result["error"]["type"] if isinstance(result.get("error"), dict) else ""
        result_tokens = estimate_tokens(_dumps(result))
        latency_ms = round(seconds * 1000.0, 3)

        usage = self._usage
        usage["result_tokens"] += result_tokens
        usage["latency_ms"] = round(usage["latency_ms"] + latency_ms, 3)
        if error_type:
            usage["errors"] += 1
        if error_type == "budget_exhausted":
            usage["rejected_calls"] += 1
        for key, amount in self._call_usage.items():
            usage[key] += amount
        if name in self._by_tool:
            tool_usage = self._by_tool[name]
            tool_usage["calls"] += 1 if counted else 0
            tool_usage["errors"] += 1 if error_type else 0
            tool_usage["result_tokens"] += result_tokens

        record = {
            "tool": name,
            "arguments": json_safe(arguments) if isinstance(arguments, dict) else arguments,
            "ok": not error_type,
            "error_type": error_type,
            "result_tokens": result_tokens,
            "latency_ms": latency_ms,
            **self._call_usage,
        }
        if self.max_call_log:
            self.call_log.append(record)
            del self.call_log[: -self.max_call_log]
        emit = getattr(self.engine, "_emit_observability_event", None)
        if callable(emit):
            emit(
                stage="tool",
                event="tool_call_completed",
                payload={key: value for key, value in record.items() if key != "arguments"},
            )

    @property
    def usage(self) -> Dict[str, Any]:
        """Totals for the current session, per-tool counts, and what is left of the budgets.

        ``calls`` counts calls that reached a tool (including ones that then failed); calls refused
        by a budget are in ``rejected_calls``. ``result_tokens`` is what the tool results cost the
        agent's context. The embedding and LLM figures cover what the tools sent to ragsearch's own
        providers; indexing at ``setup()`` is not included.
        """
        summary: Dict[str, Any] = dict(self._usage)
        summary["by_tool"] = copy.deepcopy(self._by_tool)
        summary["budget"] = {
            "max_result_tokens_per_call": self.max_result_tokens,
            "max_calls": self.max_calls,
            "calls_remaining": None if self.max_calls is None else max(0, self.max_calls - self._usage["calls"]),
            "max_total_result_tokens": self.max_total_result_tokens,
            "result_tokens_remaining": (
                None
                if self.max_total_result_tokens is None
                else max(0, self.max_total_result_tokens - self._usage["result_tokens"])
            ),
        }
        return summary

    def estimated_cost(
        self,
        *,
        embedding_per_million: float = 0.0,
        llm_input_per_million: float = 0.0,
        llm_output_per_million: float = 0.0,
        agent_input_per_million: float = 0.0,
    ) -> Dict[str, float]:
        """Estimate what the session's tool calls cost, from prices you supply per million tokens.

        ``agent_input_per_million`` prices the tool results as input tokens of the agent's own model
        (each result is counted once; an agent that resends its history every turn pays for it again
        on later turns unless the provider caches it). ragsearch ships no price list: prices change,
        so pass current ones. Token counts are estimates, so treat the result as approximate.
        """
        usage = self._usage
        cost = {
            "embedding": usage["embedding_input_tokens"] * embedding_per_million / 1_000_000,
            "llm_input": usage["llm_input_tokens"] * llm_input_per_million / 1_000_000,
            "llm_output": usage["llm_output_tokens"] * llm_output_per_million / 1_000_000,
            "agent_input": usage["result_tokens"] * agent_input_per_million / 1_000_000,
        }
        cost["total"] = sum(cost.values())
        return cost
