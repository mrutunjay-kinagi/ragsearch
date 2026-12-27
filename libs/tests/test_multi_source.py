"""A multi-source index: documents, a folder and tables in one engine (ADR-0019).

setup() takes an explicit list mixing document paths, folder(s) and tables
(CSV, JSON, Parquet); several tables sit behind one engine and tool set,
query_table joins them by deterministic names, and citations name their
source file unambiguously. The historical shapes keep their behaviour: one
file, a folder of documents (tables inside still skipped), and a list of
document paths reported as given. Most tests run embedding-free, which is
also the end-to-end proof that mode needs no key for a mixed index.
"""

import importlib
import json
import os

import pytest

from libs.ragsearch.errors import NoDataFoundError
from libs.ragsearch.setup import setup
from libs.tests.fakes import KeywordEmbeddingModel

ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

duckdb = pytest.importorskip("duckdb", reason="the sql extra is not installed")


def _setup(data_path, **options):
    options.setdefault("llm_provider", None)
    options.setdefault("embedding_provider", None)
    return setup(data_path, **options)


def _folder(tmp_path):
    root = tmp_path / "contracts"
    (root / "harbour").mkdir(parents=True)
    (root / "harbour" / "notes.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    (root / "invoice.md").write_text(
        "# Invoice\nPayment for the harbour contract is due.", encoding="utf-8"
    )
    return root


def _claims(tmp_path, name="claims.csv"):
    table = tmp_path / name
    table.write_text(
        "claim_id,status,amount\nCLM-1,open,100\nCLM-2,closed,250\n", encoding="utf-8"
    )
    return table


def _regions(tmp_path, name="regions.csv"):
    table = tmp_path / name
    table.write_text("claim_id,region\nCLM-1,north\nCLM-2,south\n", encoding="utf-8")
    return table


def test_folder_plus_csv_embedding_free_end_to_end(tmp_path):
    engine = _setup([_folder(tmp_path), _claims(tmp_path)])

    assert engine.source_paths() == [
        "contracts/harbour/notes.txt",
        "contracts/invoice.md",
        "claims.csv",
    ]
    assert engine.ingestion_diagnostics["kind"] == "multi_source"
    assert list(engine.tables) == ["claims", "data"]

    doc_hit = engine.search("bollard", top_k=1, mode="keyword")[0]
    assert doc_hit["citation"]["source_path"] == "contracts/harbour/notes.txt"
    assert doc_hit["citation"]["source_kind"] == "document"
    row_hit = engine.search("CLM-2", top_k=1, mode="keyword")[0]
    assert row_hit["citation"]["source_path"] == "claims.csv"
    assert row_hit["citation"]["source_kind"] == "table"
    assert row_hit["citation"]["table_name"] == "claims"

    toolkit = engine.as_tools(include_sql=True)
    described = toolkit.call("describe_index")
    assert described["kind"] == "mixed"
    assert [(item["source"], item["kind"], item["records"]) for item in described["sources"]] == [
        ("contracts/harbour/notes.txt", "document", 1),
        ("contracts/invoice.md", "document", 1),
        ("claims.csv", "table", 2),
    ]
    assert described["sources"][2]["table"] == "claims"
    assert described["sql_tables"] == ["claims", "data"]

    searched = toolkit.call("search", {"query": "CLM-2"})
    assert searched["results"][0]["source"] == "claims.csv"
    assert searched["results"][0]["table"] == "claims"
    assert searched["results"][0]["fields"]["amount"] == 250
    record = toolkit.call("get_record", {"record_id": searched["results"][0]["record_id"]})
    assert record["source"] == "claims.csv"
    assert record["fields"]["status"] == "closed"

    grep = toolkit.call("grep", {"pattern": "bollard"})
    assert grep["matches"][0]["source"] == "contracts/harbour/notes.txt"
    grep_row = toolkit.call("grep", {"pattern": "closed", "field": "status"})
    assert grep_row["matches"][0]["source"] == "claims.csv"

    # One table beside documents answers to its name and to data.
    for table in ("claims", "data"):
        result = toolkit.call(
            "query_table", {"sql": f"SELECT count(*) AS n FROM {table} WHERE status = 'open'"}
        )
        assert result["rows"] == [[1]]


def test_two_csvs_join_and_there_is_no_data_alias(tmp_path):
    engine = _setup([_claims(tmp_path), _regions(tmp_path)])
    toolkit = engine.as_tools(include_sql=True)

    assert list(engine.tables) == ["claims", "regions"]
    joined = toolkit.call(
        "query_table",
        {
            "sql": "SELECT c.claim_id, r.region, c.amount FROM claims c "
            "JOIN regions r ON c.claim_id = r.claim_id ORDER BY c.claim_id"
        },
    )
    assert joined["rows"] == [["CLM-1", "north", 100], ["CLM-2", "south", 250]]

    refused = toolkit.call("query_table", {"sql": "SELECT count(*) FROM data"})
    assert "Only the tables 'claims', 'regions' can be queried" in refused["error"]["message"]

    described = toolkit.call("describe_index")
    assert described["kind"] == "table"
    assert [item["table"] for item in described["sources"]] == ["claims", "regions"]
    assert described["sql_tables"] == ["claims", "regions"]

    # Source narrowing works across tables, by file name and by glob.
    narrowed = toolkit.call("search", {"query": "CLM-2", "source": "regions.csv"})
    assert [item["source"] for item in narrowed["results"]] == ["regions.csv"]


def test_table_names_are_deterministic_with_collisions(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    paths = [
        _claims(first),
        _claims(second),
        _claims(tmp_path, "order.csv"),
        _claims(tmp_path, "data.csv"),
        _claims(tmp_path, "2024-sales.csv"),
        _claims(tmp_path, "claims_2.csv"),
    ]
    engine = _setup(paths)

    # List order decides: the second claims.csv is claims_2, so the file
    # actually named claims_2.csv, arriving later, becomes claims_2_2.
    assert list(engine.tables) == [
        "claims",
        "claims_2",
        "order_table",
        "data_2",
        "t_2024_sales",
        "claims_2_2",
    ]
    # Same list, same names, and display paths tell the duplicates apart.
    assert list(_setup(paths).tables) == list(engine.tables)
    assert engine.source_paths()[:2] == ["a/claims.csv", "b/claims.csv"]


def test_json_table_beside_a_document(tmp_path):
    doc = tmp_path / "note.txt"
    doc.write_text("harbour inspection notes", encoding="utf-8")
    table = tmp_path / "tickets.json"
    table.write_text(
        json.dumps([{"ticket": "T-1", "state": "open"}, {"ticket": "T-2", "state": "shut"}]),
        encoding="utf-8",
    )
    engine = _setup([doc, table])
    toolkit = engine.as_tools(include_sql=True)
    assert toolkit.call("query_table", {"sql": "SELECT ticket FROM tickets WHERE state = 'open'"})[
        "rows"
    ] == [["T-1"]]


def test_missing_and_unsupported_entries_follow_on_error(tmp_path):
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")
    archive = tmp_path / "x.zip"
    archive.write_bytes(b"PK")
    entries = [doc, _claims(tmp_path), tmp_path / "missing.csv", archive]

    engine = _setup(entries)  # on_error="skip" is the default
    files = {item["source_path"]: item for item in engine.ingestion_diagnostics["files"]}
    assert files["missing.csv"]["status"] == "skipped"
    assert "does not exist" in files["missing.csv"]["failure_reason"]
    assert files["x.zip"]["status"] == "skipped"
    assert "unsupported file type" in files["x.zip"]["failure_reason"]
    assert engine.ingestion_diagnostics["status"] == "success_with_skips"
    assert engine.search("harbour", mode="keyword")

    with pytest.raises(FileNotFoundError, match="does not exist"):
        _setup(entries, on_error="raise")
    with pytest.raises(ValueError, match="Unsupported file type"):
        _setup([doc, _claims(tmp_path), archive], on_error="raise")
    # Nothing indexable at all still raises, naming the skips.
    with pytest.raises(NoDataFoundError, match="every file was skipped"):
        _setup([tmp_path / "missing.csv", archive])


def test_a_bad_table_is_skipped_like_a_bad_document(tmp_path):
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")
    empty = tmp_path / "empty.csv"
    empty.write_text("claim_id\n", encoding="utf-8")

    engine = _setup([doc, empty])
    assert engine.source_paths() == ["a.txt"]
    assert engine.tables == {}
    with pytest.raises(NoDataFoundError):
        _setup([doc, empty], on_error="raise")


def test_folder_tables_still_skip_unless_named(tmp_path):
    root = _folder(tmp_path)
    _claims(root)

    folder_only = _setup(root)
    assert folder_only.source_paths() == ["harbour/notes.txt", "invoice.md"]
    skipped = [
        item for item in folder_only.ingestion_diagnostics["files"] if item["status"] == "skipped"
    ]
    assert skipped[0]["source_path"] == "claims.csv"
    assert "setup([folder, table])" in skipped[0]["failure_reason"]

    # Naming the table inside the folder indexes it, with no contradictory
    # skipped entry for the same file.
    mixed = _setup([root, root / "claims.csv"])
    assert mixed.source_paths() == [
        "contracts/harbour/notes.txt",
        "contracts/invoice.md",
        "contracts/claims.csv",
    ]
    assert all(
        item["status"] == "success" for item in mixed.ingestion_diagnostics["files"]
    )


def test_duplicate_and_overlapping_entries_raise(tmp_path):
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")
    with pytest.raises(ValueError, match="listed twice"):
        _setup([doc, _claims(tmp_path), doc])
    root = _folder(tmp_path)
    with pytest.raises(ValueError, match="listed twice"):
        _setup([root, root / "invoice.md", _claims(tmp_path)])


def test_include_exclude_filter_folder_entries_in_a_list(tmp_path):
    engine = _setup([_folder(tmp_path), _claims(tmp_path)], include=["**/*.txt"])
    assert engine.source_paths() == ["contracts/harbour/notes.txt", "claims.csv"]
    with pytest.raises(ValueError, match="include and exclude filter a folder"):
        _setup([_claims(tmp_path), _regions(tmp_path)], include=["*.csv"])


def test_backward_compatible_shapes(tmp_path):
    # One table: data is the only SQL name, no source list, no source filter.
    single = _setup(_claims(tmp_path))
    assert list(single.tables) == ["data"]
    assert single.sources == []
    toolkit = single.as_tools(include_sql=True)
    described = toolkit.call("describe_index")
    assert "sources" not in described
    assert [column["name"] for column in described["columns"]] == [
        "claim_id",
        "status",
        "amount",
    ]
    assert toolkit.call("query_table", {"sql": "SELECT count(*) AS n FROM data"})["rows"] == [[2]]

    # A list of documents: paths as given, kind list, missing still raises.
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("harbour", encoding="utf-8")
    second.write_text("garden", encoding="utf-8")
    listed = _setup([first, second])
    assert listed.source_paths() == [str(first), str(second)]
    assert listed.ingestion_diagnostics["kind"] == "list"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _setup([first, tmp_path / "missing.txt"])


def test_embedded_multi_source_search(tmp_path, monkeypatch):
    model = KeywordEmbeddingModel(["harbour", "bollard", "closed", "open"])
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", lambda **kwargs: model)
    engine = setup(
        [_folder(tmp_path), _claims(tmp_path)],
        llm_provider=None,
        embedding_provider="sentence_transformers",
        embeddings_dir=str(tmp_path / "embeddings"),
    )
    hits = engine.search("bollard", top_k=2, mode="hybrid")
    assert hits[0]["citation"]["source_path"] == "contracts/harbour/notes.txt"
    # Table rows stay whole under the default document chunking.
    assert all(
        len(str(row["text"])) < 200
        for row in engine.index_data.to_dict("records")
        if row["source_kind"] == "table"
    )


def test_cache_reuse_and_invalidation_across_source_changes(tmp_path):
    root = _folder(tmp_path)
    claims = _claims(tmp_path)
    cache_dir = tmp_path / "cache"

    first = _setup([root, claims], cache_dir=cache_dir)
    assert first.ingestion_diagnostics["index_cache"]["hit"] is False
    assert first.ingestion_diagnostics["index_cache"]["saved"] is True
    assert first.ingestion_diagnostics["index_cache"]["format_version"] == 2

    second = _setup([root, claims], cache_dir=cache_dir)
    assert second.ingestion_diagnostics["index_cache"]["hit"] is True
    assert second.source_paths() == first.source_paths()
    toolkit = second.as_tools(include_sql=True)
    assert toolkit.call("query_table", {"sql": "SELECT sum(amount) AS total FROM claims"})[
        "rows"
    ] == [[350]]

    # Editing the table invalidates; the rebuilt entry serves the new rows.
    claims.write_text(
        "claim_id,status,amount\nCLM-1,open,100\nCLM-2,closed,250\nCLM-3,open,50\n",
        encoding="utf-8",
    )
    third = _setup([root, claims], cache_dir=cache_dir)
    assert third.ingestion_diagnostics["index_cache"]["hit"] is False
    assert "source files changed" in third.ingestion_diagnostics["index_cache"]["reason"]
    assert third.as_tools(include_sql=True).call(
        "query_table", {"sql": "SELECT count(*) AS n FROM claims"}
    )["rows"] == [[3]]

    # A document added inside the listed folder invalidates the same slot.
    (root / "extra.txt").write_text("a new harbour memo", encoding="utf-8")
    fourth = _setup([root, claims], cache_dir=cache_dir)
    assert fourth.ingestion_diagnostics["index_cache"]["hit"] is False
    assert "contracts/extra.txt" in fourth.source_paths()
    fifth = _setup([root, claims], cache_dir=cache_dir)
    assert fifth.ingestion_diagnostics["index_cache"]["hit"] is True


def test_cache_inside_a_listed_folder_and_format_v1_rebuild(tmp_path):
    root = _folder(tmp_path)
    claims = _claims(tmp_path)
    cache_dir = root / ".ragsearch-cache"

    first = _setup([root, claims], cache_dir=cache_dir)
    second = _setup([root, claims], cache_dir=cache_dir)
    assert second.ingestion_diagnostics["index_cache"]["hit"] is True
    assert not any(".ragsearch-cache" in path for path in second.source_paths())

    # A version 1 entry (written before multi-source) is a named miss and is
    # rebuilt in place, never served.
    manifest = next(cache_dir.glob("*.json"))
    header, _, payload = manifest.read_bytes().partition(b"\n")
    header = json.loads(header)
    header["format_version"] = 1
    manifest.write_bytes(json.dumps(header).encode() + b"\n" + payload)
    rebuilt = _setup([root, claims], cache_dir=cache_dir)
    cache = rebuilt.ingestion_diagnostics["index_cache"]
    assert cache["hit"] is False
    assert "format version 1 is not supported" in cache["reason"]
    assert rebuilt.source_paths() == first.source_paths()


def test_watch_rebuild_can_rebuild_a_multi_source_engine(tmp_path):
    # Folder watch stays folder-of-documents (ADR-0018); its rebuild callable
    # is the seam a multi-source engine plugs into, and a table change alone
    # does not trigger it. Both halves are stated behaviour, tested here.
    from libs.ragsearch.watch import FolderWatcher

    root = _folder(tmp_path)
    claims = _claims(tmp_path)
    watcher = FolderWatcher(
        root,
        rebuild=lambda: _setup([root, claims]),
        poll_interval=0.01,
        debounce=0.0,
    ).start(background=False)
    assert watcher.engine.source_paths()[-1] == "claims.csv"

    claims.write_text("claim_id,status,amount\nCLM-9,open,1\n", encoding="utf-8")
    assert watcher.poll_once(now=100.0) is False  # table change: not watched

    (root / "extra.txt").write_text("another harbour memo", encoding="utf-8")
    watcher.poll_once(now=101.0)
    assert watcher.poll_once(now=102.0) is True
    # The rebuild picked up both the new document and the edited table.
    assert "contracts/extra.txt" in watcher.engine.source_paths()
    assert watcher.engine.tables["claims"]["claim_id"].tolist() == ["CLM-9"]


def test_mcp_multiple_paths_offer_query_table_single_path_unchanged(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="the mcp extra is not installed")
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    from ragsearch import mcp_server

    root = _folder(tmp_path)
    claims = _claims(tmp_path)
    regions = _regions(tmp_path)

    def toolkit_for(argv):
        return mcp_server.build_toolkit(mcp_server._build_parser().parse_args(argv))

    mixed = toolkit_for([str(root), str(claims), str(regions)])
    assert [spec.name for spec in mixed.specs] == [
        "search",
        "get_record",
        "describe_index",
        "grep",
        "query_table",
    ]
    joined = mixed.call(
        "query_table",
        {"sql": "SELECT count(*) AS n FROM claims JOIN regions USING (claim_id)"},
    )
    assert joined["rows"] == [[2]]

    # A single table path is identical to before: query_table only with --sql.
    single = toolkit_for([str(claims)])
    assert "query_table" not in [spec.name for spec in single.specs]
    single_sql = toolkit_for([str(claims), "--sql"])
    assert "query_table" in [spec.name for spec in single_sql.specs]

    # Several documents without a table: no query_table either.
    docs = toolkit_for([str(root / "invoice.md"), str(root / "harbour" / "notes.txt")])
    assert "query_table" not in [spec.name for spec in docs.specs]
    assert os.environ.get("COHERE_API_KEY") is None
