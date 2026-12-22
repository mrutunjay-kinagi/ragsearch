"""
Local folder watch: keep a folder index in sync with the folder (prototype).

This is the first connector prototype. It is deliberately the local one: no
account, no auth, no network, standard library only. A polling watcher takes
a snapshot of the files the folder index would read (the same discovery
``setup(folder)`` uses, so hidden files, tables and unsupported types do not
trigger rebuilds), and when the snapshot changes and then stays quiet for a
debounce window, it rebuilds the engine with ``setup()`` and swaps it in.
The embedding cache makes a rebuild cheap: unchanged files are not embedded
again (ADR-0016).

    from ragsearch.watch import watch_folder

    watcher = watch_folder("contracts/", llm_provider=None, embedding_provider=None)
    watcher.engine.search("termination clause")   # always the latest index
    watcher.stop()

A failed rebuild (for example every file was deleted, so ``setup()`` raises)
keeps the previous engine serving, records ``watcher.last_error`` and calls
``on_error``; it retries when the folder changes again, not on every poll.
Searches already running on the previous engine finish on that engine.

Polling, not OS file events: no extra dependency, identical behaviour on
every platform, and the poll interval is the only knob. The trade-off is up
to ``poll_interval + debounce`` seconds of staleness and one directory walk
per poll, which suits document folders and not huge trees.

Prototype limits, stated plainly: the whole index is rebuilt on any change
(incremental per-file updates are future work), record ids can move when
files are added or removed (the same is true of calling ``setup()`` again),
and there is no MCP ``--watch`` flag yet; ``on_rebuild`` can swap
``toolkit.engine`` for agent-tool users today.
"""

import hashlib
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

logger = logging.getLogger(__name__)

__all__ = ["FolderWatcher", "folder_snapshot", "watch_folder"]


def folder_snapshot(folder, include=None, exclude=None, *, content_hash: bool = False) -> dict:
    """The indexable files under ``folder`` and a change signature for each.

    Returns ``{relative_path: (size, mtime_ns)}``, or ``{relative_path:
    sha256_hex}`` with ``content_hash=True``. Discovery is shared with the
    folder index (``setup._discover_folder_files``), so the snapshot holds
    exactly the candidate files a rebuild would index: hidden files, tables,
    unsupported types and include/exclude misses are absent and cannot
    trigger a rebuild. A file that vanishes mid-walk is simply absent.
    """
    # Imported here so importing this module stays standard-library light;
    # setup() pulls in pandas and the engine.
    from .setup import _discover_folder_files, _validate_glob_patterns

    folder = Path(folder)
    candidates, _skipped = _discover_folder_files(
        folder,
        _validate_glob_patterns(include, "include"),
        _validate_glob_patterns(exclude, "exclude"),
    )
    snapshot = {}
    for path, relative_posix in candidates:
        try:
            if content_hash:
                digest = hashlib.sha256()
                with open(path, "rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                snapshot[relative_posix] = digest.hexdigest()
            else:
                stat = path.stat()
                snapshot[relative_posix] = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            # Deleted or unreadable between discovery and stat: treat as
            # absent; the next poll settles whatever it becomes.
            continue
    return snapshot


def _changed_paths(before: dict, after: dict) -> list:
    """Sorted relative paths added, removed or modified between snapshots."""
    return sorted(
        path for path in set(before) | set(after) if before.get(path) != after.get(path)
    )


class FolderWatcher:
    """Poll a folder and rebuild its index when the contents settle.

    ``rebuild`` is a zero-argument callable returning a fresh engine; use
    :func:`watch_folder` for the common ``setup(folder, **options)`` case.
    ``poll_once`` is the whole state machine and takes an injectable clock,
    so tests drive it deterministically; ``start()`` runs it on a thread.
    """

    def __init__(
        self,
        folder: Union[str, Path],
        rebuild: Callable[[], object],
        *,
        poll_interval: float = 2.0,
        debounce: float = 1.0,
        max_wait: Optional[float] = 30.0,
        include: Optional[Union[str, Sequence[str]]] = None,
        exclude: Optional[Union[str, Sequence[str]]] = None,
        content_hash: bool = False,
        on_rebuild: Optional[Callable[[object, list], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Data path does not exist: {folder}")
        if not folder.is_dir():
            raise ValueError(f"Folder watch needs a folder, got a file: {folder}")
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be positive, got {poll_interval!r}")
        if debounce < 0:
            raise ValueError(f"debounce must not be negative, got {debounce!r}")
        if max_wait is not None and max_wait <= 0:
            raise ValueError(f"max_wait must be positive or None, got {max_wait!r}")
        self.folder = folder
        self._rebuild = rebuild
        self.poll_interval = poll_interval
        self.debounce = debounce
        self.max_wait = max_wait
        self.include = include
        self.exclude = exclude
        self.content_hash = content_hash
        self._on_rebuild = on_rebuild
        self._on_error = on_error
        self._clock = clock

        self._lock = threading.Lock()
        self._engine = None
        self._indexed_snapshot: Optional[dict] = None
        self._pending_snapshot: Optional[dict] = None
        self._pending_since: Optional[float] = None
        self._pending_first_seen: Optional[float] = None
        self.last_error: Optional[Exception] = None
        self.rebuild_count = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def engine(self):
        """The latest successfully built engine (None before ``start()``)."""
        with self._lock:
            return self._engine

    def _snapshot(self) -> dict:
        return folder_snapshot(
            self.folder,
            include=self.include,
            exclude=self.exclude,
            content_hash=self.content_hash,
        )

    def start(self, background: bool = True) -> "FolderWatcher":
        """Build the first engine now, then poll on a thread if asked.

        The initial build is synchronous and its failure raises, exactly as
        ``setup(folder)`` would: a watcher that cannot index the folder at
        all should say so at startup, not in a background thread.
        ``background=False`` builds once and leaves polling to ``poll_once``.
        """
        if self._indexed_snapshot is not None:
            raise RuntimeError("this FolderWatcher has already been started")
        snapshot = self._snapshot()
        engine = self._rebuild()
        with self._lock:
            self._engine = engine
            self._indexed_snapshot = snapshot
        if background:
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run, name=f"ragsearch-watch-{self.folder.name}", daemon=True
            )
            self._thread.start()
        return self

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the polling thread (if any) and wait for it to finish."""
        self._stop_event.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)

    def __enter__(self) -> "FolderWatcher":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            try:
                self.poll_once()
            except Exception as exc:  # snapshot errors must not kill the watcher
                logger.warning("Folder watch poll failed for %s: %s", self.folder, exc)
                self.last_error = exc
                if self._on_error is not None:
                    self._on_error(exc)

    def poll_once(self, now: Optional[float] = None) -> bool:
        """One poll: snapshot, debounce, rebuild if the folder has settled.

        Returns True when a rebuild was attempted (successfully or not).
        A change must be seen unchanged for ``debounce`` seconds before it
        rebuilds, so a burst of edits or a half-copied file rebuilds once;
        ``max_wait`` caps how long continuous change can postpone a rebuild.
        """
        if self._indexed_snapshot is None:
            raise RuntimeError("call start() before poll_once()")
        if now is None:
            now = self._clock()
        snapshot = self._snapshot()

        if snapshot == self._indexed_snapshot:
            self._pending_snapshot = None
            self._pending_since = None
            self._pending_first_seen = None
            return False

        if snapshot != self._pending_snapshot:
            # First sight of this state (or it changed again): restart the
            # quiet window, but remember when change first appeared.
            if self._pending_snapshot is None:
                self._pending_first_seen = now
            self._pending_snapshot = snapshot
            self._pending_since = now
            # Continuous change must not postpone a rebuild forever: once
            # max_wait has elapsed since change first appeared, rebuild with
            # the current state even though it has not gone quiet.
            if self.max_wait is None or now - self._pending_first_seen < self.max_wait:
                return False
        elif now - self._pending_since < self.debounce:
            return False

        changed = _changed_paths(self._indexed_snapshot, snapshot)
        # Mark this state attempted before rebuilding: on failure the old
        # engine keeps serving and the retry waits for the next change,
        # instead of failing again on every poll.
        self._indexed_snapshot = snapshot
        self._pending_snapshot = None
        self._pending_since = None
        self._pending_first_seen = None
        try:
            engine = self._rebuild()
        except Exception as exc:
            logger.warning(
                "Folder watch rebuild failed for %s (%s); keeping the previous index",
                self.folder,
                exc,
            )
            self.last_error = exc
            if self._on_error is not None:
                self._on_error(exc)
            return True
        with self._lock:
            self._engine = engine
        self.last_error = None
        self.rebuild_count += 1
        logger.info(
            "Folder watch rebuilt %s: %d file(s) changed (%s)",
            self.folder,
            len(changed),
            ", ".join(changed[:5]),
        )
        if self._on_rebuild is not None:
            self._on_rebuild(engine, changed)
        return True


def watch_folder(
    folder: Union[str, Path],
    *,
    poll_interval: float = 2.0,
    debounce: float = 1.0,
    max_wait: Optional[float] = 30.0,
    content_hash: bool = False,
    on_rebuild: Optional[Callable[[object, list], None]] = None,
    on_error: Optional[Callable[[Exception], None]] = None,
    background: bool = True,
    **setup_options,
) -> FolderWatcher:
    """Watch ``folder`` and keep ``setup(folder, **setup_options)`` current.

    Every other keyword is passed to ``setup()`` unchanged (providers,
    ``include``/``exclude``, ``max_embedding_tokens`` and so on);
    ``include``/``exclude`` also filter the watch snapshot, so the watcher
    and the index always agree on which files count. Returns the started
    watcher; read ``watcher.engine`` for the latest index and call
    ``watcher.stop()`` when done.
    """
    from .setup import setup

    folder = Path(folder)
    watcher = FolderWatcher(
        folder,
        rebuild=lambda: setup(folder, **setup_options),
        poll_interval=poll_interval,
        debounce=debounce,
        max_wait=max_wait,
        include=setup_options.get("include"),
        exclude=setup_options.get("exclude"),
        content_hash=content_hash,
        on_rebuild=on_rebuild,
        on_error=on_error,
    )
    return watcher.start(background=background)
