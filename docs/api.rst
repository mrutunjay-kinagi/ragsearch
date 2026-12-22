API reference
=============

The public API is deliberately tiny: ``setup()`` builds an engine over one
file, and the engine searches it, answers from it, or exposes it as agent
tools. This page is generated from the docstrings; the
:doc:`reference-api-cheat-sheet` has the result shapes and examples.

``setup()``
-----------

.. autofunction:: ragsearch.setup.setup

``RagSearchEngine``
-------------------

.. autoclass:: ragsearch.engine.RagSearchEngine
   :members: search, answer, as_tools
   :member-order: bysource

Errors
------

.. automodule:: ragsearch.errors
   :members:
   :member-order: bysource
