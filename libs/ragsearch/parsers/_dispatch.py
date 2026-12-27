"""
Parser selection helpers.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import UnsupportedFileTypeError
from ._fallback import FallbackParser
from ._liteparse import INSTALL_COMMAND, LiteParseAdapter
from ._protocol import DocumentParser


def get_parser(path: Path | str) -> DocumentParser:
    """Return the best parser for a file path.

    LiteParse is preferred for the types it reads (PDF, Word, images) when a
    ``lit`` executable is actually available: on ``PATH``, or named by
    ``RAGSEARCH_LITEPARSE_CLI``. An explicitly configured CLI that does not
    resolve is an error, not a silent fallback. Without LiteParse, the
    built-in parser handles its types, and a LiteParse-only type (an image,
    a ``.doc``) raises an error that names the install step instead of a
    bare "unsupported".
    """

    if path is None:
        raise UnsupportedFileTypeError("Invalid parser path: expected a file path, got None")

    if not isinstance(path, Path):
        try:
            path = Path(path)
        except TypeError as exc:
            raise UnsupportedFileTypeError(
                f"Invalid parser path: expected str or Path, got {type(path).__name__}"
            ) from exc

    liteparse = LiteParseAdapter()
    fallback = FallbackParser()

    if liteparse.supports(path):
        if liteparse.available():
            return liteparse
        if liteparse.configured_cli():
            raise liteparse.unavailable_error()
        if not fallback.supports(path):
            raise UnsupportedFileTypeError(
                f"Unsupported file type: {path.suffix} for {path}. "
                "Images and .doc files are read by LiteParse (with OCR), which is not "
                f"installed: run `{INSTALL_COMMAND}` so 'lit' is on PATH, or set "
                "RAGSEARCH_LITEPARSE_CLI to a lit executable. ragsearch never downloads it."
            )
    if fallback.supports(path):
        return fallback
    raise UnsupportedFileTypeError(f"Unsupported file type: {path.suffix} for {path}")
