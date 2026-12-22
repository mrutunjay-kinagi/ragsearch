"""Persistent index cache plus folder re-index, combined.

Neither branch tested the combination: an engine restored from the index
cache (ADR-0017) used as the previous engine for folder re-indexing after
a file changes. Records reused from the restored engine must rank, and the
changed file must be re-parsed.
"""

from libs.ragsearch.folder_reindex import reindex_folder, scan_folder
from libs.ragsearch.setup import setup
from libs.ragsearch.watch import watch_folder

FREE = {"llm_provider": None, "embedding_provider": None}


def test_cached_engine_feeds_folder_reindex(tmp_path):
    root = tmp_path / "contracts"
    root.mkdir()
    (root / "harbour.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    (root / "garden.txt").write_text(
        "Garden roses need watering in summer.", encoding="utf-8"
    )
    cache_dir = tmp_path / "cache"

    first = setup(root, cache_dir=cache_dir, **FREE)
    assert first.ingestion_diagnostics["index_cache"]["saved"] is True
    manifest = scan_folder(root)

    restored = setup(root, cache_dir=cache_dir, **FREE)
    assert restored.ingestion_diagnostics["index_cache"]["hit"] is True

    (root / "garden.txt").write_text(
        "Garden tulips need shade in spring.", encoding="utf-8"
    )
    result = reindex_folder(
        root, manifest, previous_engine=restored, **FREE
    )

    assert result.changes.changed == ("garden.txt",)
    assert result.diagnostics["parsed_files"] == ["garden.txt"]
    hits = result.engine.search("harbour bollard pier", mode="keyword")
    assert hits and hits[0]["citation"]["source_path"] == "harbour.txt"
    hits = result.engine.search("tulips shade spring", mode="keyword")
    assert hits and hits[0]["citation"]["source_path"] == "garden.txt"


def test_watch_folder_passes_cache_dir_through(tmp_path):
    root = tmp_path / "contracts"
    root.mkdir()
    (root / "harbour.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    cache_dir = tmp_path / "cache"
    watcher = watch_folder(
        root, background=False, cache_dir=cache_dir, **FREE
    )
    try:
        assert watcher.engine.ingestion_diagnostics["index_cache"]["saved"] is True
        hits = watcher.engine.search("harbour bollard", mode="keyword")
        assert hits[0]["citation"]["source_path"] == "harbour.txt"
    finally:
        watcher.stop()
