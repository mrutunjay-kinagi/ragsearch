"""
Lazy imports for the optional extras that used to be base dependencies.

Flask (the web interface, ``engine.run()`` / ``engine.serve()`` / ``engine.create_app()``) and Cohere (one provider among
several) are extras now, ``ragsearch[web]`` and ``ragsearch[cohere]``, so the
base install stays as small as the default FAISS path allows. Nothing here is
imported at package import time: each helper imports its package only when the
feature is actually used, and raises ``MissingOptionalDependencyError`` naming
the exact install command when the extra is absent. This follows the existing
``import_chromadb()`` / ``import_duckdb()`` / ``import_mcp()`` pattern; the
helpers live together because Cohere is needed from three modules (setup,
embedding models and LLM clients).
"""

from __future__ import annotations

from .errors import MissingOptionalDependencyError


def import_cohere_client():
    """Import the Cohere SDK's ``Client`` class, with a clear error if it is missing.

    Cohere is still the default embedding and LLM provider in ``setup()``; it is
    the SDK that became optional, so the error names both the extra and the
    way out (choose another provider).
    """
    try:
        from cohere import Client
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "The Cohere provider needs the optional 'cohere' extra, which is not installed. "
            "Install it with: pip install 'ragsearch[cohere]'. Cohere is the default embedding "
            "and LLM provider, so a plain setup() call needs it; without it, pass another "
            "provider instead (embedding_provider: openai, ollama or sentence_transformers; "
            "llm_provider: openai, ollama or None), or go embedding-free with "
            "embedding_provider=None and llm_provider=None (keyword and grep only, no key).",
            cause=exc,
        ) from exc
    return Client


def import_flask():
    """Import Flask and the helpers ``engine.create_app()`` uses, with a clear error if missing."""
    try:
        from flask import Flask, jsonify, render_template, request
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "The web interface (engine.run()/serve()/create_app()) needs the optional 'web' extra, which is not "
            "installed. Install it with: pip install 'ragsearch[web]'",
            cause=exc,
        ) from exc
    return Flask, jsonify, render_template, request
