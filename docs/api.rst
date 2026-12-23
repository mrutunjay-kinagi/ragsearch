API reference
=============

The public API is deliberately tiny: ``setup()`` builds an engine over one
file, and the engine searches it, answers from it, exposes it as agent
tools, or serves the web interface and HTTP API. This page is generated
from the docstrings; the :doc:`reference-api-cheat-sheet` has the result
shapes and examples.

``setup()``
-----------

.. autofunction:: ragsearch.setup.setup

``RagSearchEngine``
-------------------

.. autoclass:: ragsearch.engine.RagSearchEngine
   :members: search, answer, as_tools, create_app, serve, run
   :member-order: bysource

Folder re-indexing
------------------

.. automodule:: ragsearch.folder_reindex
   :members: reindex_folder, scan_folder, diff_folder_manifests, load_manifest, save_manifest, FolderChangeSet, FolderReindexResult, EngineRecordStore
   :member-order: bysource

Errors
------

.. automodule:: ragsearch.errors
   :members:
   :member-order: bysource
