"""
Folder re-index and change detection (ragsearch.folder_reindex).

A manifest fingerprints every file; the next run diffs against it and
re-parses only added or changed files, reusing the previous engine's
records for unchanged, renamed and content-identical files. Everything
runs offline, mostly embedding-free, with one fake-embedding test for the
embedding cache interaction.
"""

import importlib
import json
import os

import pytest

from libs.ragsearch.errors import NoDataFoundError
from libs.ragsearch.folder_reindex import (
    diff_folder_manifests,
    load_manifest,
    reindex_folder,
    save_manifest,
    scan_folder,
)
from libs.ragsearch.setup import setup
from libs.tests.fakes import KeywordEmbeddingModel

ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")

FREE = {"llm_provider": None, "embedding_provider": None}


def _folder(tmp_path):
    root = tmp_path / "contracts"
    (root / "harbour").mkdir(parents=True)
    (root / "harbour" / "notes.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    (root / "garden.txt").write_text("Garden roses need watering in summer.", encoding="utf-8")
    (root / "invoice.md").write_text("# Invoice\nPayment is due for the contract.", encoding="utf-8")
    return root


def _first(root, **options):
    return reindex_folder(root, **{**FREE, **options})


def _second(root, first, **options):
    return reindex_folder(
        root, first.manifest, previous_engine=first.engine, **{**FREE, **options}
    )


def test_first_run_is_full_and_manifest_is_plain_json(tmp_path):
    root = _folder(tmp_path)
    (root / "claims.csv").write_text("claim_id\nCLM-1\n", encoding="utf-8")

    result = _first(root)

    assert result.diagnostics["mode"] == "full"
    assert result.diagnostics["reason"] == "no_previous_manifest"
    assert result.changes.added == ("garden.txt", "harbour/notes.txt", "invoice.md")
    assert result.changes.skipped == ("claims.csv",)
    assert result.diagnostics["parsed_files"] == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    assert result.diagnostics["reused_files"] == []
    assert result.engine.source_paths() == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    # The manifest round-trips through JSON and carries no document text.
    text = json.dumps(result.manifest)
    assert "bollard" not in text
    entry = result.manifest["files"]["harbour/notes.txt"]
    assert len(entry["sha256"]) == 64
    assert entry["status"] == "success"
    assert entry["records"] == 1
    # Skipped-by-discovery files are fingerprinted by stat only, never read.
    assert result.manifest["files"]["claims.csv"]["sha256"] is None
    assert result.manifest["files"]["claims.csv"]["skip_kind"] == "discovery"


def test_no_change_reuses_everything_and_parses_nothing(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)

    second = _second(root, first)

    assert second.diagnostics["mode"] == "incremental"
    assert second.changes.has_changes is False
    assert second.changes.unchanged == ("garden.txt", "harbour/notes.txt", "invoice.md")
    assert second.diagnostics["parsed_files"] == []
    assert second.diagnostics["reused_files"] == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    assert second.diagnostics["records"] == {"total": 3, "reused": 3, "parsed": 0}
    assert second.engine.search("bollard", top_k=1)[0]["citation"]["source_path"] == (
        "harbour/notes.txt"
    )
    # Diagnostics are attached to the engine as well as returned.
    assert second.engine.ingestion_diagnostics["reindex"] is second.diagnostics
    assert second.engine.ingestion_diagnostics["kind"] == "folder"


def test_add_change_remove_and_rename_in_one_run(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)

    (root / "extra.txt").write_text("A brand new annex about mooring fees.", encoding="utf-8")
    (root / "garden.txt").write_text("Garden roses need pruning in winter.", encoding="utf-8")
    (root / "invoice.md").unlink()
    (root / "harbour" / "notes.txt").rename(root / "harbour" / "inspection.txt")

    second = _second(root, first)

    assert second.changes.added == ("extra.txt",)
    assert second.changes.changed == ("garden.txt",)
    assert second.changes.removed == ("invoice.md",)
    assert second.changes.renamed == (("harbour/notes.txt", "harbour/inspection.txt"),)
    # Only the added and changed files are parsed; the rename reuses records.
    assert second.diagnostics["parsed_files"] == ["extra.txt", "garden.txt"]
    assert second.diagnostics["reused_files"] == ["harbour/inspection.txt"]
    assert second.engine.source_paths() == ["extra.txt", "garden.txt", "harbour/inspection.txt"]
    assert second.engine.search("pruning", top_k=1)[0]["citation"]["source_path"] == "garden.txt"
    assert second.engine.search("bollard", top_k=1)[0]["citation"]["source_path"] == (
        "harbour/inspection.txt"
    )
    # The removed file is gone from the index and the manifest.
    assert "invoice.md" not in second.manifest["files"]
    assert second.engine.search("invoice payment contract", top_k=3, mode="keyword") == [] or all(
        result["citation"]["source_path"] != "invoice.md"
        for result in second.engine.search("invoice", top_k=3, mode="keyword")
    )


def test_rename_with_an_edit_is_add_and_remove(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)

    (root / "garden.txt").rename(root / "roses.txt")
    (root / "roses.txt").write_text("Garden roses, now with compost notes.", encoding="utf-8")

    second = _second(root, first)

    assert second.changes.renamed == ()
    assert second.changes.added == ("roses.txt",)
    assert second.changes.removed == ("garden.txt",)
    assert "roses.txt" in second.diagnostics["parsed_files"]


def test_touched_file_is_unchanged_not_reparsed(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    path = root / "garden.txt"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

    second = _second(root, first)

    assert second.changes.touched == ("garden.txt",)
    assert "garden.txt" in second.changes.unchanged
    assert second.changes.changed == ()
    assert second.diagnostics["parsed_files"] == []


def test_copy_of_existing_file_reuses_records(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    (root / "garden-copy.txt").write_text(
        (root / "garden.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )

    second = _second(root, first)

    assert second.changes.added == ("garden-copy.txt",)
    assert second.diagnostics["parsed_files"] == []
    assert "garden-copy.txt" in second.diagnostics["reused_files"]
    assert "garden-copy.txt" in second.engine.source_paths()


def test_without_a_record_store_detection_is_exact_but_parsing_is_full(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    (root / "garden.txt").write_text("Garden roses need pruning.", encoding="utf-8")

    second = reindex_folder(root, first.manifest, **FREE)

    assert second.changes.changed == ("garden.txt",)
    assert second.changes.unchanged == ("harbour/notes.txt", "invoice.md")
    assert second.diagnostics["mode"] == "full"
    assert second.diagnostics["reason"] == "no_record_store"
    assert second.diagnostics["parsed_files"] == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    assert second.diagnostics["reused_files"] == []


def test_record_store_miss_falls_back_to_parsing_that_file(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)

    def empty_store(source_path, fingerprint):
        return None

    second = reindex_folder(root, first.manifest, record_store=empty_store, **FREE)

    assert second.diagnostics["mode"] == "incremental"
    assert second.diagnostics["store_misses"] == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    assert second.diagnostics["parsed_files"] == ["garden.txt", "harbour/notes.txt", "invoice.md"]
    assert second.engine.source_paths() == first.engine.source_paths()


def test_callable_record_store_is_the_persistent_index_seam(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    by_hash = {}
    for path, entry in first.manifest["files"].items():
        if entry["sha256"]:
            by_hash[entry["sha256"]] = [
                row for row in first.engine.data.to_dict("records") if row["source_path"] == path
            ]
    (root / "garden.txt").rename(root / "roses.txt")

    def store(source_path, fingerprint):
        return by_hash.get(fingerprint["sha256"])

    second = reindex_folder(root, first.manifest, record_store=store, **FREE)

    assert second.changes.renamed == (("garden.txt", "roses.txt"),)
    assert second.diagnostics["parsed_files"] == []
    assert "roses.txt" in second.engine.source_paths()


def test_manifest_path_round_trip_across_runs(tmp_path):
    root = _folder(tmp_path)
    manifest_path = tmp_path / "state" / "contracts.manifest.json"

    first = reindex_folder(root, manifest_path=manifest_path, **FREE)
    assert manifest_path.exists()
    assert load_manifest(manifest_path)["files"].keys() == first.manifest["files"].keys()

    (root / "extra.txt").write_text("Mooring fees annex.", encoding="utf-8")
    second = reindex_folder(
        root, manifest_path=manifest_path, previous_engine=first.engine, **FREE
    )

    assert second.changes.added == ("extra.txt",)
    assert second.diagnostics["parsed_files"] == ["extra.txt"]
    assert second.diagnostics["manifest_path"] == str(manifest_path)
    assert "extra.txt" in load_manifest(manifest_path)["files"]


def test_previous_manifest_accepts_json_text_and_path(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    manifest_path = save_manifest(first.manifest, tmp_path / "manifest.json")

    from_text = reindex_folder(
        root, json.dumps(first.manifest), previous_engine=first.engine, **FREE
    )
    from_path = reindex_folder(root, manifest_path, previous_engine=first.engine, **FREE)

    assert from_text.changes.has_changes is False
    assert from_path.changes.has_changes is False


def test_corrupt_or_wrong_version_manifest_raises_and_is_not_overwritten(tmp_path):
    root = _folder(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot read folder manifest"):
        reindex_folder(root, manifest_path=manifest_path, **FREE)
    assert manifest_path.read_text(encoding="utf-8") == "{not json"

    with pytest.raises(ValueError, match="version"):
        reindex_folder(root, {"version": 99, "files": {}}, **FREE)
    with pytest.raises(ValueError, match="invalid sha256"):
        reindex_folder(
            root,
            {"version": 1, "files": {"a.txt": {"sha256": "nope", "size": 1}}},
            **FREE,
        )
    with pytest.raises(ValueError, match="invalid file path"):
        reindex_folder(
            root,
            {"version": 1, "files": {"../escape.txt": {"sha256": None, "size": 1}}},
            **FREE,
        )


def test_parse_failure_is_carried_forward_until_the_file_changes(tmp_path):
    root = _folder(tmp_path)
    (root / "broken.pdf").write_bytes(b"not a pdf at all")

    first = _first(root)
    # At scan time it was a candidate; the parse failure lands in diagnostics.
    assert first.diagnostics["skipped_files"] == ["broken.pdf"]
    assert first.diagnostics["counts"]["skipped"] == 1
    assert first.manifest["files"]["broken.pdf"]["skip_kind"] == "parse"

    second = _second(root, first)
    assert second.changes.unchanged_skipped == ("broken.pdf",)
    assert "broken.pdf" not in second.diagnostics["parsed_files"]
    files = {item["source_path"]: item for item in second.engine.ingestion_diagnostics["files"]}
    assert files["broken.pdf"]["status"] == "skipped"
    assert files["broken.pdf"]["failure_reason"]

    # Fixing the file (here: replacing it with readable text under the same
    # name is not possible for a PDF, so change its bytes) retries the parse.
    (root / "broken.pdf").write_bytes(b"still not a pdf, but different bytes")
    third = reindex_folder(root, second.manifest, previous_engine=second.engine, **FREE)
    assert third.changes.changed == ("broken.pdf",)
    assert "broken.pdf" in third.diagnostics["parsed_files"]


def test_file_that_becomes_empty_is_skipped_and_the_rest_reused(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    (root / "garden.txt").write_text("   \n", encoding="utf-8")

    second = _second(root, first)

    assert second.changes.changed == ("garden.txt",)
    assert second.diagnostics["parsed_files"] == ["garden.txt"]
    assert second.engine.source_paths() == ["harbour/notes.txt", "invoice.md"]
    assert second.engine.ingestion_diagnostics["status"] == "success_with_skips"


def test_exclude_change_removes_and_readds_without_content_change(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)

    excluded = _second(root, first, exclude=["garden.txt"])
    assert excluded.changes.removed == ("garden.txt",)
    assert excluded.changes.skipped == ("garden.txt",)
    assert "garden.txt" not in excluded.engine.source_paths()

    back = reindex_folder(
        root, excluded.manifest, previous_engine=excluded.engine, **FREE
    )
    assert back.changes.added == ("garden.txt",)
    assert "garden.txt" in back.engine.source_paths()


def test_removing_everything_raises_and_keeps_the_manifest(tmp_path):
    root = _folder(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    first = reindex_folder(root, manifest_path=manifest_path, **FREE)
    before = manifest_path.read_text(encoding="utf-8")
    for path in list(root.rglob("*")):
        if path.is_file():
            path.unlink()

    with pytest.raises(NoDataFoundError, match="every file was skipped|folder is empty"):
        reindex_folder(
            root, manifest_path=manifest_path, previous_engine=first.engine, **FREE
        )
    assert manifest_path.read_text(encoding="utf-8") == before


def test_empty_folder_and_bad_inputs_are_clear_errors(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(NoDataFoundError, match="folder is empty"):
        _first(empty)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _first(tmp_path / "missing")
    doc = tmp_path / "a.txt"
    doc.write_text("harbour", encoding="utf-8")
    with pytest.raises(ValueError, match="not a folder"):
        _first(doc)
    with pytest.raises(TypeError, match="unknown setup option"):
        reindex_folder(_folder(tmp_path), nonsense_option=True, **FREE)


def test_on_error_raise_stops_at_the_changed_bad_file(tmp_path):
    root = _folder(tmp_path)
    first = _first(root)
    (root / "broken.pdf").write_bytes(b"not a pdf")

    with pytest.raises(Exception, match="broken.pdf"):
        _second(root, first, on_error="raise")


def test_embedding_free_end_to_end_matches_setup_folder(tmp_path):
    root = _folder(tmp_path)
    (root / "claims.csv").write_text("claim_id\nCLM-1\n", encoding="utf-8")
    (root / ".hidden.txt").write_text("harbour secret", encoding="utf-8")

    via_setup = setup(root, **FREE)
    first = _first(root)
    second = _second(root, first)

    assert second.engine.embedding_free is True
    assert second.engine.source_paths() == via_setup.source_paths()
    setup_files = {
        item["source_path"]: (item["status"], item["records"])
        for item in via_setup.ingestion_diagnostics["files"]
    }
    reindex_files = {
        item["source_path"]: (item["status"], item["records"])
        for item in second.engine.ingestion_diagnostics["files"]
    }
    assert reindex_files == setup_files
    toolkit = second.engine.as_tools()
    found = toolkit.call("search", {"query": "bollard", "source": "harbour/*.txt"})
    assert [result["source"] for result in found["results"]] == ["harbour/notes.txt"]


def test_changed_file_reembeds_only_itself(tmp_path, monkeypatch):
    keywords = ["harbour", "bollard", "garden", "roses", "invoice", "payment"]

    class Counting(KeywordEmbeddingModel):
        def __init__(self):
            super().__init__(keywords)
            self.embedded = []

        def embed(self, texts):
            self.embedded.extend(str(text) for text in texts)
            return super().embed(texts)

    model = Counting()
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", lambda **kwargs: model)
    root = _folder(tmp_path)
    options = {
        "llm_provider": None,
        "embedding_provider": "sentence_transformers",
        "embeddings_dir": str(tmp_path / "embeddings"),
    }
    first = reindex_folder(root, **options)
    embedded_first = len(model.embedded)

    (root / "garden.txt").write_text("Garden roses and harbour roses.", encoding="utf-8")
    second = reindex_folder(root, first.manifest, previous_engine=first.engine, **options)

    newly = [text for text in model.embedded[embedded_first:] if text != "dimension probe"]
    assert newly == ["Garden roses and harbour roses."]
    assert second.diagnostics["parsed_files"] == ["garden.txt"]
    assert second.engine.ingestion_diagnostics["indexing"]["reused_records"] == 2


def test_scan_and_diff_are_pure_and_deterministic(tmp_path):
    root = _folder(tmp_path)
    before = scan_folder(root)
    assert scan_folder(root)["files"] == before["files"]
    assert diff_folder_manifests(before, before).has_changes is False

    (root / "garden.txt").unlink()
    (root / "roses.txt").write_text("Garden roses need watering in summer.", encoding="utf-8")
    after = scan_folder(root)
    changes = diff_folder_manifests(before, after)
    assert changes.renamed == (("garden.txt", "roses.txt"),)
    assert changes.to_dict()["renamed"] == [{"from": "garden.txt", "to": "roses.txt"}]
    assert changes.counts()["renamed"] == 1


def test_duplicate_content_rename_pairs_deterministically(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    for name in ("a.txt", "b.txt"):
        (root / name).write_text("identical harbour text", encoding="utf-8")
    first = _first(root)
    (root / "a.txt").unlink()
    (root / "b.txt").unlink()
    for name in ("c.txt", "d.txt"):
        (root / name).write_text("identical harbour text", encoding="utf-8")

    second = _second(root, first)

    assert second.changes.renamed == (("a.txt", "c.txt"), ("b.txt", "d.txt"))
    assert second.diagnostics["parsed_files"] == []


def test_diagnostics_counts_add_up(tmp_path):
    root = _folder(tmp_path)
    (root / "claims.csv").write_text("claim_id\nCLM-1\n", encoding="utf-8")
    first = _first(root)
    (root / "extra.txt").write_text("Mooring fees annex.", encoding="utf-8")
    (root / "garden.txt").write_text("Garden roses need pruning.", encoding="utf-8")
    (root / "invoice.md").unlink()

    second = _second(root, first)
    counts = second.diagnostics["counts"]

    assert counts["candidates"] == counts["parsed_files"] + counts["reused_files"]
    assert counts["candidates"] == 3
    assert counts["added"] == 1 and counts["changed"] == 1 and counts["removed"] == 1
    assert counts["skipped"] == 1
    timings = second.diagnostics["timings_ms"]
    assert set(timings) == {"scan", "parse", "build", "total"}
    assert timings["total"] >= timings["scan"]
