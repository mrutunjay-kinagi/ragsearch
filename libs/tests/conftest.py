"""Shared test isolation.

A developer machine may have the real LiteParse ``lit`` CLI on PATH; the
suite must not route PDF/DOCX fixtures through it (or OCR them) unless a
test opts in. ``RAGSEARCH_LITEPARSE_CLI=off`` is the documented opt-out, so
every test starts there and LiteParse tests override it explicitly.
"""

import pytest


@pytest.fixture(autouse=True)
def liteparse_off_by_default(monkeypatch):
    monkeypatch.setenv("RAGSEARCH_LITEPARSE_CLI", "off")
