"""
A folder of documents, or a list of paths, as one index (ADR-0016).

setup() accepts a directory (read recursively) or a list of document paths
and builds one engine over all of them: every result names its file by a
path relative to the folder, one bad file does not stop the rest, and the
agent tools can list the files and narrow search and grep to one of them.
Everything runs offline with the keyword-count fake embedding model.
"""

import importlib

import pytest

from libs.ragsearch.errors import NoDataFoundError
from libs.ragsearch.setup import setup
from libs.tests.fakes import KeywordEmbeddingModel, write_text_pdf

# Patch the module object: ``libs.ragsearch.setup`` as an attribute path is the setup() function (#91).
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

KEYWORDS = ["harbour", "bollard", "invoice", "payment", "garden", "roses", "contract"]


class CountingEmbeddingModel(KeywordEmbeddingModel):
    """Keyword fake that records every batch of texts it is asked to embed."""

    def __init__(self, keywords=KEYWORDS):
        super().__init__(keywords)
        self.embedded = []

    def embed(self, texts):
        self.embedded.extend(str(text) for text in texts)
        return super().embed(texts)


@pytest.fixture
def embedding_model(monkeypatch):
    model = CountingEmbeddingModel()
    monkeypatch.setattr(
        ragsearch_setup_module, "create_embedding_model", lambda **kwargs: model
    )
    return model


def _setup(tmp_path, data_path, **options):
    options.setdefault("llm_provider", None)
    options.setdefault("embedding_provider", "sentence_transformers")
    options.setdefault("embeddings_dir", str(tmp_path / "embeddings"))
    return setup(data_path, **options)


def _folder(tmp_path):
    root = tmp_path / "contracts"
    (root / "harbour").mkdir(parents=True)
    (root / "garden").mkdir()
    (root / "harbour" / "notes.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    (root / "garden" / "notes.txt").write_text(
        "Garden roses need watering in the summer heat.", encoding="utf-8"
    )
    (root / "invoice.md").write_text(
        "# Invoice\nPayment for the harbour contract is due.", encoding="utf-8"
    )
    write_text_pdf(
        root / "report.pdf", ["Harbour invoice payment summary for bollard repairs."]
    )
    return root


def test_folder_indexes_mixed_document_types_as_one_engine(tmp_path, embedding_model):
    engine = _setup(tmp_path, _folder(tmp_path))

    assert engine.source_paths() == [
        "garden/notes.txt",
        "harbour/notes.txt",
        "invoice.md",
        "report.pdf",
    ]
    results = engine.search("harbour bollard", top_k=3, mode="keyword")
    assert {result["citation"]["source_path"] for result in results} == {
        "harbour/notes.txt",
        "report.pdf",
    }
    # Every result names its file, in the citation and in the metadata.
    for result in engine.search("harbour", top_k=4, mode="hybrid"):
        assert result["citation"]["source_path"]
        assert result["metadata"]["source_path"] == result["citation"]["source_path"]


def test_duplicate_filenames_in_different_subfolders_are_distinct(tmp_path, embedding_model):
    engine = _setup(tmp_path, _folder(tmp_path))

    harbour = engine.search("cracked bollard", top_k=1, mode="keyword")[0]
    garden = engine.search("roses", top_k=1, mode="keyword")[0]
    assert harbour["citation"]["source_path"] == "harbour/notes.txt"
    assert garden["citation"]["source_path"] == "garden/notes.txt"

    toolkit = engine.as_tools()
    assert toolkit.call("get_record", {"record_id": harbour["citation"]["record_id"]})["source"] == (
        "harbour/notes.txt"
    )
    assert toolkit.call("get_record", {"record_id": garden["citation"]["record_id"]})["source"] == (
        "garden/notes.txt"
    )


def test_nested_folders_are_read_recursively(tmp_path, embedding_model):
    root = tmp_path / "docs"
    deep = root / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (root / "top.txt").write_text("harbour at the top", encoding="utf-8")
    (deep / "deep.txt").write_text("bollard at the bottom", encoding="utf-8")

    engine = _setup(tmp_path, root)

    assert engine.source_paths() == ["a/b/c/deep.txt", "top.txt"]
    assert engine.search("bollard", top_k=1, mode="keyword")[0]["citation"]["source_path"] == (
        "a/b/c/deep.txt"
    )


def test_empty_folder_is_a_clear_error(tmp_path, embedding_model):
    root = tmp_path / "empty"
    root.mkdir()

    with pytest.raises(NoDataFoundError, match="folder is empty"):
        _setup(tmp_path, root)


def test_folder_with_no_indexable_documents_names_what_was_skipped(tmp_path, embedding_model):
    root = tmp_path / "tables"
    root.mkdir()
    (root / "claims.csv").write_text("claim_id,description\nCLM-1,water\n", encoding="utf-8")
    (root / "photo.png").write_bytes(b"\x89PNG")

    with pytest.raises(NoDataFoundError, match="every file was skipped"):
        _setup(tmp_path, root)


def test_one_bad_file_does_not_stop_the_rest_and_is_reported(tmp_path, embedding_model):
    root = _folder(tmp_path)
    (root / "broken.pdf").write_bytes(b"not a pdf at all")
    (root / "empty.txt").write_text("   \n", encoding="utf-8")
    (root / "claims.csv").write_text("claim_id\nCLM-1\n", encoding="utf-8")
    (root / "archive.zip").write_bytes(b"PK\x03\x04")
    (root / ".hidden.txt").write_text("harbour secret", encoding="utf-8")

    engine = _setup(tmp_path, root)

    files = {item["source_path"]: item for item in engine.ingestion_diagnostics["files"]}
    assert files["harbour/notes.txt"]["status"] == "success"
    assert files["harbour/notes.txt"]["records"] == 1
    for skipped in ("broken.pdf", "empty.txt", "claims.csv", "archive.zip", ".hidden.txt"):
        assert files[skipped]["status"] == "skipped", skipped
        assert files[skipped]["failure_reason"], skipped
    assert "table" in files["claims.csv"]["failure_reason"]
    assert "unsupported" in files["archive.zip"]["failure_reason"]
    assert "hidden" in files[".hidden.txt"]["failure_reason"]
    assert engine.ingestion_diagnostics["status"] == "success_with_skips"
    assert engine.ingestion_diagnostics["kind"] == "folder"
    # The good files still search, and the hidden file is not in the index.
    assert engine.search("harbour bollard", top_k=1, mode="keyword")
    assert ".hidden.txt" not in engine.source_paths()


def test_on_error_raise_stops_at_the_bad_file(tmp_path, embedding_model):
    root = _folder(tmp_path)
    (root / "broken.pdf").write_bytes(b"not a pdf at all")

    with pytest.raises(Exception, match="broken.pdf"):
        _setup(tmp_path, root, on_error="raise")


def test_include_and_exclude_filter_the_folder(tmp_path, embedding_model):
    root = _folder(tmp_path)

    pdfs_only = _setup(tmp_path, root, include=["**/*.pdf"])
    assert pdfs_only.source_paths() == ["report.pdf"]

    no_garden = _setup(tmp_path, root, exclude=["garden/*"])
    assert "garden/notes.txt" not in no_garden.source_paths()
    assert "harbour/notes.txt" in no_garden.source_paths()

    # A pattern with no slash matches a file name at any depth.
    notes = _setup(tmp_path, root, include="notes.txt")
    assert notes.source_paths() == ["garden/notes.txt", "harbour/notes.txt"]


def test_list_of_paths_builds_one_engine(tmp_path, embedding_model):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.md"
    first.write_text("harbour bollard inspection", encoding="utf-8")
    second.write_text("garden roses in bloom", encoding="utf-8")

    engine = _setup(tmp_path, [first, str(second)])

    assert engine.source_paths() == [str(first), str(second)]
    assert engine.search("roses", top_k=1, mode="keyword")[0]["citation"]["source_path"] == str(second)
    assert engine.ingestion_diagnostics["kind"] == "list"


def test_list_naming_a_table_indexes_it_beside_the_documents(tmp_path, embedding_model):
    # ADR-0019 supersedes the ADR-0016 documents-only list: a table named in
    # a list joins the index instead of raising.
    table = tmp_path / "claims.csv"
    table.write_text("claim_id\nCLM-1\n", encoding="utf-8")
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")

    engine = _setup(tmp_path, [doc, table])

    assert engine.source_paths() == ["a.txt", "claims.csv"]
    assert engine.ingestion_diagnostics["kind"] == "multi_source"
    assert list(engine.tables) == ["claims", "data"]


def test_list_errors_are_clear(tmp_path, embedding_model):
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")

    with pytest.raises(ValueError, match="empty list"):
        _setup(tmp_path, [])
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _setup(tmp_path, [tmp_path / "missing.txt"])
    with pytest.raises(ValueError, match="listed twice"):
        _setup(tmp_path, [doc, doc])
    archive = tmp_path / "x.zip"
    archive.write_bytes(b"PK")
    with pytest.raises(ValueError, match="Unsupported file type"):
        _setup(tmp_path, [archive])
    with pytest.raises(ValueError, match="include and exclude filter a folder"):
        _setup(tmp_path, [doc], include=["*.txt"])
    with pytest.raises(ValueError, match="include and exclude filter a folder"):
        _setup(tmp_path, doc, exclude=["*.txt"])


def test_single_file_behaviour_is_unchanged(tmp_path, embedding_model):
    doc = tmp_path / "letter.txt"
    doc.write_text("harbour bollard inspection", encoding="utf-8")

    engine = _setup(tmp_path, doc)

    assert engine.source_paths() == [str(doc)]
    assert engine.search("bollard", top_k=1, mode="keyword")[0]["citation"]["source_path"] == str(doc)
    # No folder keys appear for a single file.
    assert "files" not in engine.ingestion_diagnostics
    assert "kind" not in engine.ingestion_diagnostics


def test_source_narrows_engine_search(tmp_path, embedding_model):
    engine = _setup(tmp_path, _folder(tmp_path))

    narrowed = engine.search("notes harbour garden", top_k=5, mode="keyword", source="garden/notes.txt")
    assert [result["citation"]["source_path"] for result in narrowed] == ["garden/notes.txt"]

    globbed = engine.search("bollard", top_k=5, mode="keyword", source="*.pdf")
    assert [result["citation"]["source_path"] for result in globbed] == ["report.pdf"]

    with pytest.raises(ValueError, match="No source file matches 'nope.txt'"):
        engine.search("harbour", source="nope.txt")


def test_describe_index_lists_the_files(tmp_path, embedding_model):
    engine = _setup(tmp_path, _folder(tmp_path))

    description = engine.as_tools().call("describe_index")

    assert description["source"] == "contracts"
    assert description["files"] == [
        {"source": "garden/notes.txt", "records": 1},
        {"source": "harbour/notes.txt", "records": 1},
        {"source": "invoice.md", "records": 1},
        {"source": "report.pdf", "records": 1},
    ]
    assert "4 documents" in engine.as_tools().corpus_description


def test_tools_search_and_grep_take_a_source(tmp_path, embedding_model):
    toolkit = _setup(tmp_path, _folder(tmp_path)).as_tools()

    searched = toolkit.call("search", {"query": "garden roses", "source": "garden/*.txt"})
    assert [result["source"] for result in searched["results"]] == ["garden/notes.txt"]

    grepped = toolkit.call("grep", {"pattern": "bollard", "source": "*.pdf"})
    assert grepped["total_matches"] == 1
    assert grepped["matches"][0]["source"] == "report.pdf"

    # Grep matches name their file even without a source filter.
    all_matches = toolkit.call("grep", {"pattern": "bollard"})
    assert {match["source"] for match in all_matches["matches"]} == {
        "harbour/notes.txt",
        "report.pdf",
    }

    unknown = toolkit.call("search", {"query": "harbour", "source": "nope.txt"})
    assert unknown["error"]["type"] == "invalid_arguments"
    assert "garden/notes.txt" in unknown["error"]["hint"]


def test_adding_a_file_embeds_only_that_file(tmp_path, embedding_model):
    root = _folder(tmp_path)
    _setup(tmp_path, root)
    embedded_first = len(embedding_model.embedded)

    (root / "extra.txt").write_text("contract payment terms for the harbour", encoding="utf-8")
    engine = _setup(tmp_path, root)

    # The dimension probe embeds one short text on every setup(); ignore it.
    newly_embedded = [
        text for text in embedding_model.embedded[embedded_first:] if text != "dimension probe"
    ]
    assert newly_embedded == ["contract payment terms for the harbour"]
    assert engine.ingestion_diagnostics["indexing"]["reused_records"] == 4
    assert "extra.txt" in engine.source_paths()


def test_max_embedding_tokens_refuses_before_spending(tmp_path, embedding_model):
    root = _folder(tmp_path)

    with pytest.raises(ValueError, match="max_embedding_tokens"):
        _setup(tmp_path, root, max_embedding_tokens=1)
    assert embedding_model.embedded == []

    engine = _setup(tmp_path, root, max_embedding_tokens=100000)
    assert engine.ingestion_diagnostics["estimated_embedding_tokens"] > 0


def test_folder_order_is_deterministic(tmp_path, embedding_model):
    root = tmp_path / "docs"
    root.mkdir()
    for name in ("zeta.txt", "alpha.txt", "middle.txt"):
        (root / name).write_text(f"harbour {name}", encoding="utf-8")

    engine = _setup(tmp_path, root)

    assert engine.source_paths() == ["alpha.txt", "middle.txt", "zeta.txt"]
    assert list(engine.data["source_path"]) == ["alpha.txt", "middle.txt", "zeta.txt"]


def test_mcp_server_accepts_a_folder_and_several_files(tmp_path, embedding_model):
    from libs.ragsearch.mcp_server import _build_parser, build_toolkit

    root = _folder(tmp_path)
    args = _build_parser().parse_args(
        [str(root), "--embedding-provider", "sentence_transformers",
         "--embeddings-dir", str(tmp_path / "mcp-embeddings")]
    )
    toolkit = build_toolkit(args)
    assert toolkit.call("describe_index")["source"] == "contracts"
    assert len(toolkit.call("describe_index")["files"]) == 4

    first = tmp_path / "one.txt"
    second = tmp_path / "two.txt"
    first.write_text("harbour bollard", encoding="utf-8")
    second.write_text("garden roses", encoding="utf-8")
    args = _build_parser().parse_args(
        [str(first), str(second), "--embedding-provider", "sentence_transformers",
         "--embeddings-dir", str(tmp_path / "mcp-embeddings-2")]
    )
    toolkit = build_toolkit(args)
    searched = toolkit.call("search", {"query": "garden roses"})
    assert searched["results"][0]["source"] == "two.txt"


def test_folder_indexes_embedding_free_with_source_narrowing(tmp_path):
    # The folder index (ADR-0016) and embedding-free setup (#182) compose:
    # no key, no model and no vector index, but every file is still named
    # and search and the tools can narrow to one of them.
    engine = setup(_folder(tmp_path), llm_provider=None, embedding_provider=None)

    assert engine.embedding_free is True
    assert engine.search_mode == "keyword"
    assert engine.source_paths() == [
        "garden/notes.txt",
        "harbour/notes.txt",
        "invoice.md",
        "report.pdf",
    ]
    narrowed = engine.search("bollard", top_k=5, source="harbour/notes.txt")
    assert narrowed
    assert {result["citation"]["source_path"] for result in narrowed} == {"harbour/notes.txt"}

    toolkit = engine.as_tools()
    assert toolkit.embedding_free is True
    described = toolkit.call("describe_index")
    assert {item["source"] for item in described["files"]} == set(engine.source_paths())
    found = toolkit.call("search", {"query": "roses", "source": "garden/*.txt"})
    assert [result["source"] for result in found["results"]] == ["garden/notes.txt"]
