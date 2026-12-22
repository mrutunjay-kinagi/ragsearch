"""
Local folder watch prototype: polling, debounce, rebuild, honest failure.

The state machine is driven with a fake clock and a counting rebuild stub,
so debounce behaviour is exact; two integration tests rebuild a real
embedding-free folder index and search it, and one smoke test runs the
background thread. Everything is offline and uses temporary directories.
"""

import os
import time

import pytest

from libs.ragsearch.setup import setup
from libs.ragsearch.watch import FolderWatcher, folder_snapshot, watch_folder


def _folder(tmp_path):
    root = tmp_path / "contracts"
    root.mkdir()
    (root / "harbour.txt").write_text(
        "The harbour bollard was cracked near pier seven.", encoding="utf-8"
    )
    return root


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class CountingRebuild:
    """Rebuild stub: returns a fresh marker object, or raises when told to."""

    def __init__(self):
        self.calls = 0
        self.fail_with = None

    def __call__(self):
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return {"build": self.calls}


def _watcher(tmp_path, rebuild=None, clock=None, **options):
    options.setdefault("debounce", 1.0)
    options.setdefault("poll_interval", 0.5)
    watcher = FolderWatcher(
        _folder(tmp_path),
        rebuild or CountingRebuild(),
        clock=clock or FakeClock(),
        **options,
    )
    return watcher


# --- Snapshot: exactly the files the folder index would read -----------------


def test_snapshot_holds_only_indexable_files(tmp_path):
    root = _folder(tmp_path)
    (root / "sub").mkdir()
    (root / "sub" / "garden.md").write_text("Roses and garden notes.", encoding="utf-8")
    (root / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (root / "archive.bin").write_bytes(b"\x00\x01")
    (root / ".hidden.txt").write_text("secret", encoding="utf-8")

    snapshot = folder_snapshot(root)

    assert sorted(snapshot) == ["harbour.txt", "sub/garden.md"]


def test_snapshot_respects_include_and_exclude(tmp_path):
    root = _folder(tmp_path)
    (root / "notes.md").write_text("Markdown notes.", encoding="utf-8")

    assert sorted(folder_snapshot(root, include=["*.md"])) == ["notes.md"]
    assert sorted(folder_snapshot(root, exclude=["harbour.txt"])) == ["notes.md"]


def test_snapshot_signature_changes_with_size_and_mtime(tmp_path):
    root = _folder(tmp_path)
    before = folder_snapshot(root)
    (root / "harbour.txt").write_text(
        "The harbour bollard was replaced near pier seven, and painted.",
        encoding="utf-8",
    )
    assert folder_snapshot(root) != before


def test_content_hash_catches_same_size_same_mtime_edit(tmp_path):
    root = _folder(tmp_path)
    target = root / "harbour.txt"
    stat = target.stat()
    hashed_before = folder_snapshot(root, content_hash=True)
    plain_before = folder_snapshot(root)

    text = target.read_text(encoding="utf-8").replace("cracked", "painted")
    assert len(text) == stat.st_size
    target.write_text(text, encoding="utf-8")
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    # Size and mtime are unchanged, so the cheap signature cannot see this
    # edit; the hash signature can. That is the documented trade-off.
    assert folder_snapshot(root) == plain_before
    assert folder_snapshot(root, content_hash=True) != hashed_before


# --- Debounce state machine ---------------------------------------------------


def test_no_change_no_rebuild(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    watcher = _watcher(tmp_path, rebuild, clock).start(background=False)

    for _ in range(5):
        clock.advance(10)
        assert watcher.poll_once() is False
    assert rebuild.calls == 1  # the initial build only
    assert watcher.rebuild_count == 0


def test_change_rebuilds_once_after_the_quiet_window(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    seen = []
    watcher = _watcher(
        tmp_path, rebuild, clock, on_rebuild=lambda engine, changed: seen.append(changed)
    ).start(background=False)
    first_engine = watcher.engine

    (watcher.folder / "garden.txt").write_text("Garden roses.", encoding="utf-8")
    assert watcher.poll_once() is False  # first sight of the change
    clock.advance(0.5)
    assert watcher.poll_once() is False  # still inside the debounce window
    clock.advance(0.6)
    assert watcher.poll_once() is True  # quiet for over a second: rebuild

    assert rebuild.calls == 2
    assert watcher.rebuild_count == 1
    assert watcher.engine is not first_engine
    assert seen == [["garden.txt"]]
    # And it does not rebuild again for the same state.
    clock.advance(10)
    assert watcher.poll_once() is False
    assert rebuild.calls == 2


def test_burst_of_edits_rebuilds_once(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    watcher = _watcher(tmp_path, rebuild, clock).start(background=False)

    for index in range(4):
        (watcher.folder / f"note-{index}.txt").write_text(f"Note {index}.", encoding="utf-8")
        assert watcher.poll_once() is False
        clock.advance(0.4)  # each edit lands inside the previous quiet window
    clock.advance(1.0)
    assert watcher.poll_once() is True
    assert rebuild.calls == 2  # initial build plus one rebuild for the burst


def test_change_that_reverts_before_debounce_never_rebuilds(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    watcher = _watcher(tmp_path, rebuild, clock).start(background=False)

    extra = watcher.folder / "temp.txt"
    extra.write_text("Here briefly.", encoding="utf-8")
    assert watcher.poll_once() is False
    extra.unlink()
    clock.advance(5)
    assert watcher.poll_once() is False
    assert rebuild.calls == 1


def test_max_wait_caps_continuous_change(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    watcher = _watcher(tmp_path, rebuild, clock, debounce=10.0, max_wait=3.0).start(
        background=False
    )

    # A file that keeps changing never goes quiet for the full debounce,
    # but max_wait forces a rebuild anyway.
    target = watcher.folder / "harbour.txt"
    attempts = []
    for index in range(8):
        target.write_text(f"Harbour revision {index} with more text.", encoding="utf-8")
        attempts.append(watcher.poll_once())
        clock.advance(0.6)
    # Change first seen at t=0, so the cap fires at the first poll at or
    # after t=3.0 (the sixth poll), long before the 10 second debounce.
    assert attempts == [False, False, False, False, False, True, False, False]
    assert rebuild.calls == 2


def test_ignored_files_do_not_trigger_rebuild(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    watcher = _watcher(tmp_path, rebuild, clock).start(background=False)

    (watcher.folder / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (watcher.folder / ".hidden.txt").write_text("secret", encoding="utf-8")
    clock.advance(10)
    assert watcher.poll_once() is False
    assert rebuild.calls == 1


# --- Failure: keep serving the old index, say so, retry on next change -------


def test_failed_rebuild_keeps_previous_engine_and_waits_for_next_change(tmp_path):
    clock = FakeClock()
    rebuild = CountingRebuild()
    errors = []
    watcher = _watcher(tmp_path, rebuild, clock, on_error=errors.append).start(
        background=False
    )
    first_engine = watcher.engine

    rebuild.fail_with = RuntimeError("no documents could be indexed")
    (watcher.folder / "harbour.txt").unlink()
    assert watcher.poll_once() is False
    clock.advance(2)
    assert watcher.poll_once() is True  # attempted, failed

    assert watcher.engine is first_engine
    assert isinstance(watcher.last_error, RuntimeError)
    assert len(errors) == 1
    assert watcher.rebuild_count == 0

    # No retry loop for the same broken state.
    clock.advance(10)
    assert watcher.poll_once() is False
    assert rebuild.calls == 2

    # The next change retries, and success clears the error.
    rebuild.fail_with = None
    (watcher.folder / "back.txt").write_text("Back again.", encoding="utf-8")
    assert watcher.poll_once() is False
    clock.advance(2)
    assert watcher.poll_once() is True
    assert watcher.engine is not first_engine
    assert watcher.last_error is None
    assert watcher.rebuild_count == 1


def test_initial_build_failure_raises_at_start(tmp_path):
    rebuild = CountingRebuild()
    rebuild.fail_with = RuntimeError("cannot index")
    watcher = _watcher(tmp_path, rebuild, FakeClock())
    with pytest.raises(RuntimeError, match="cannot index"):
        watcher.start(background=False)


# --- Validation ----------------------------------------------------------------


def test_watcher_rejects_bad_inputs(tmp_path):
    rebuild = CountingRebuild()
    with pytest.raises(FileNotFoundError):
        FolderWatcher(tmp_path / "missing", rebuild)
    a_file = tmp_path / "one.txt"
    a_file.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a folder"):
        FolderWatcher(a_file, rebuild)
    root = _folder(tmp_path)
    with pytest.raises(ValueError, match="poll_interval"):
        FolderWatcher(root, rebuild, poll_interval=0)
    with pytest.raises(ValueError, match="debounce"):
        FolderWatcher(root, rebuild, debounce=-1)
    with pytest.raises(ValueError, match="max_wait"):
        FolderWatcher(root, rebuild, max_wait=0)


def test_poll_before_start_and_double_start_raise(tmp_path):
    watcher = _watcher(tmp_path)
    with pytest.raises(RuntimeError, match="start"):
        watcher.poll_once()
    watcher.start(background=False)
    with pytest.raises(RuntimeError, match="already been started"):
        watcher.start(background=False)


# --- Real index integration, embedding-free ------------------------------------


def _real_watcher(tmp_path, clock):
    root = _folder(tmp_path)
    watcher = FolderWatcher(
        root,
        rebuild=lambda: setup(root, llm_provider=None, embedding_provider=None),
        debounce=1.0,
        clock=clock,
    )
    return watcher.start(background=False)


def test_real_index_picks_up_added_and_removed_files(tmp_path):
    clock = FakeClock()
    watcher = _real_watcher(tmp_path, clock)
    assert watcher.engine.source_paths() == ["harbour.txt"]

    (watcher.folder / "garden.txt").write_text(
        "The garden roses need pruning before winter.", encoding="utf-8"
    )
    assert watcher.poll_once() is False
    clock.advance(2)
    assert watcher.poll_once() is True
    assert watcher.engine.source_paths() == ["garden.txt", "harbour.txt"]
    results = watcher.engine.search("garden roses pruning", top_k=1)
    assert results[0]["metadata"]["source_path"] == "garden.txt"

    (watcher.folder / "harbour.txt").unlink()
    assert watcher.poll_once() is False
    clock.advance(2)
    assert watcher.poll_once() is True
    assert watcher.engine.source_paths() == ["garden.txt"]


def test_real_index_survives_folder_being_emptied(tmp_path):
    clock = FakeClock()
    watcher = _real_watcher(tmp_path, clock)
    first_engine = watcher.engine

    (watcher.folder / "harbour.txt").unlink()
    assert watcher.poll_once() is False
    clock.advance(2)
    assert watcher.poll_once() is True  # setup() raises: no documents left

    assert watcher.engine is first_engine
    assert watcher.last_error is not None
    # The previous index still answers.
    assert watcher.engine.search("harbour bollard", top_k=1)


def test_watch_folder_helper_and_background_thread(tmp_path):
    root = _folder(tmp_path)
    watcher = watch_folder(
        root,
        poll_interval=0.02,
        debounce=0.0,
        llm_provider=None,
        embedding_provider=None,
    )
    try:
        assert watcher.engine.source_paths() == ["harbour.txt"]
        (root / "garden.txt").write_text("Garden roses and pruning.", encoding="utf-8")
        deadline = time.monotonic() + 10
        while watcher.rebuild_count < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert watcher.rebuild_count == 1
        assert watcher.engine.source_paths() == ["garden.txt", "harbour.txt"]
        assert watcher.last_error is None
    finally:
        watcher.stop()
    assert watcher._thread is None
