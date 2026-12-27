"""
LiteParse subprocess adapter for the official ``lit`` CLI (#102, #83).

The official LiteParse CLI is ``lit parse <file> --format json`` (npm package
``@llamaindex/liteparse``; the same CLI ships with the pip and cargo installs).
Its JSON output is ``{"pages": [{"page": 1, "width": ..., "height": ...,
"text": ..., "text_items": [...]}, ...]}`` with snake_case keys. OCR is on by
default in the CLI, which is what makes scanned PDFs and images readable.

Detection is deliberately boring: the ``lit`` executable on ``PATH``, or the
executable named by ``RAGSEARCH_LITEPARSE_CLI`` when that is set. ragsearch
never downloads LiteParse on demand (no ``npx --yes``): installing it is an
explicit, version-pinned step the user takes (see docs/advanced-usage.md).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional

from ..errors import ParseCorruptError, ParseTimeoutError, ParserUnavailableError, UnsupportedFileTypeError
from ._models import ParsedDocument

# The version the command line and JSON shape below were verified against
# (official CLI reference and visual-citations guide). Docs pin the install
# to it; other 2.x releases are expected to keep the same contract but are
# not verified here.
TESTED_LITEPARSE_VERSION = "2.15.0"
INSTALL_COMMAND = f"npm i -g @llamaindex/liteparse@{TESTED_LITEPARSE_VERSION}"


class LiteParseAdapter:
    """Adapter around the official LiteParse ``lit`` CLI.

    Used when ``lit`` is on ``PATH`` or ``RAGSEARCH_LITEPARSE_CLI`` names a
    ``lit`` executable (a path, or a name to look up on ``PATH``; no extra
    arguments). The environment variable wins over ``PATH``, and when it is
    set but does not resolve, that is an error rather than a silent fallback:
    the user asked for LiteParse explicitly. Setting it to ``off`` disables
    LiteParse even when ``lit`` is on ``PATH``.

    Each page becomes one :class:`ParsedDocument` whose metadata carries the
    1-based ``page`` number (plus ``page_count`` and the page size in PDF
    points when the CLI reports it), so chunks keep their page through
    indexing and citations can name it. Pages with no text are skipped; a
    file whose pages are all blank yields nothing, like the fallback parser.
    """

    ENV_CLI_PATH = "RAGSEARCH_LITEPARSE_CLI"
    CLI_NAME = "lit"
    UNAVAILABLE_MESSAGE = (
        "LiteParse CLI not found: no 'lit' executable on PATH and "
        "RAGSEARCH_LITEPARSE_CLI is not set. Install it with "
        f"`{INSTALL_COMMAND}` (ragsearch never downloads it for you), or rely "
        "on the built-in fallback parsers."
    )

    # The formats the official CLI reads that ragsearch routes to it: PDF and
    # images natively (OCR included), Word documents through LibreOffice,
    # which LiteParse shells out to and reports clearly when missing. Text,
    # Markdown and HTML stay with the built-in parser: LiteParse does not
    # list them, and the built-in parser reads them without a subprocess.
    SUPPORTED_SUFFIXES = {
        ".pdf", ".docx", ".doc",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp", ".svg",
    }

    def __init__(self, timeout_s: int = 300):
        # OCR of a scanned document is slow next to text extraction; the old
        # 60s cap was sized for a text-only CLI. setup() still falls back to
        # the built-in parser when this fires for a fallback-supported type.
        self.timeout_s = timeout_s

    DISABLED_VALUES = {"off", "none", "disabled", "0"}

    @classmethod
    def configured_cli(cls) -> Optional[str]:
        """The raw ``RAGSEARCH_LITEPARSE_CLI`` value, or None when unset/blank/off."""
        value = os.environ.get(cls.ENV_CLI_PATH, "").strip()
        if not value or value.lower() in cls.DISABLED_VALUES:
            return None
        return value

    @classmethod
    def disabled(cls) -> bool:
        """True when RAGSEARCH_LITEPARSE_CLI explicitly turns LiteParse off."""
        return os.environ.get(cls.ENV_CLI_PATH, "").strip().lower() in cls.DISABLED_VALUES

    @classmethod
    def resolve_cli(cls) -> Optional[str]:
        """The ``lit`` executable to run, or None when LiteParse is unavailable.

        The environment override wins over ``PATH``. An override that does
        not resolve returns None here; callers that must not silently ignore
        an explicit configuration check :meth:`configured_cli` first.
        """
        if cls.disabled():
            return None
        configured = cls.configured_cli()
        if configured:
            return shutil.which(configured) or (configured if Path(configured).exists() else None)
        return shutil.which(cls.CLI_NAME)

    @classmethod
    def available(cls) -> bool:
        """Return True when a ``lit`` executable can be found (env override or PATH)."""
        return cls.resolve_cli() is not None

    @classmethod
    def unavailable_error(cls) -> ParserUnavailableError:
        """The error for "LiteParse was wanted but no usable CLI exists"."""
        if cls.disabled():
            return ParserUnavailableError(
                "LiteParse CLI not found: LiteParse is disabled by "
                "RAGSEARCH_LITEPARSE_CLI=off. Unset it to use a 'lit' on PATH, "
                "or rely on the built-in fallback parsers."
            )
        configured = cls.configured_cli()
        if configured:
            return ParserUnavailableError(
                f"LiteParse CLI not found: RAGSEARCH_LITEPARSE_CLI is set to {configured!r}, "
                "which is not an executable on PATH or an existing file. Fix it, or unset it "
                f"to use a 'lit' on PATH or the built-in fallback parsers. Install: `{INSTALL_COMMAND}`."
            )
        return ParserUnavailableError(cls.UNAVAILABLE_MESSAGE)

    def _build_command(self, path: Path) -> list[str]:
        cli = self.resolve_cli() or self.configured_cli() or self.CLI_NAME
        return [cli, "parse", str(path), "--format", "json", "--quiet"]

    def supports(self, path: Path | str) -> bool:
        path = Path(path) if not isinstance(path, Path) else path
        return path.suffix.lower() in self.SUPPORTED_SUFFIXES

    def parse(self, path: Path | str) -> Iterator[ParsedDocument]:
        if path is None:
            raise ParseCorruptError("Input path cannot be None")
        if not isinstance(path, Path):
            path = Path(path)
        if not self.available():
            raise self.unavailable_error()
        if not path.exists():
            raise ParseCorruptError(f"Input path is missing or unreadable: {path}")
        if not self.supports(path):
            raise UnsupportedFileTypeError(f"LiteParse does not support file type: {path.suffix}")

        command = self._build_command(path)
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ParseTimeoutError(f"LiteParse timed out after {self.timeout_s}s for {path}", cause=exc) from exc
        except OSError as exc:
            # The executable vanished or is not executable between detection
            # and the call. That is unavailability, not a corrupt document.
            raise ParserUnavailableError(
                f"LiteParse CLI could not be run ({command[0]}): {exc}. "
                f"Check the install (`{INSTALL_COMMAND}`) or RAGSEARCH_LITEPARSE_CLI.",
                cause=exc,
            ) from exc

        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            detail = f": {stderr}" if stderr else f" (exit code {result.returncode})"
            raise ParseCorruptError(f"LiteParse failed for {path}{detail}")

        try:
            payload = json.loads(result.stdout or "")
        except json.JSONDecodeError as exc:
            raise ParseCorruptError(f"LiteParse output for {path} was not valid JSON", cause=exc) from exc

        yield from self._documents(payload, path)

    @staticmethod
    def _documents(payload, path: Path) -> Iterator[ParsedDocument]:
        if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
            raise ParseCorruptError(
                f"LiteParse output for {path} did not contain a pages list; "
                "expected the official CLI JSON shape {\"pages\": [...]} from "
                f"`lit parse <file> --format json` (verified against {TESTED_LITEPARSE_VERSION})"
            )
        pages = payload["pages"]
        if not pages:
            raise ParseCorruptError(f"LiteParse output for {path} contained no pages")

        for entry in pages:
            if not isinstance(entry, dict):
                raise ParseCorruptError(f"LiteParse output for {path} contained an invalid page entry")
            page_number = entry.get("page")
            if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
                raise ParseCorruptError(
                    f"LiteParse output for {path} contained a page with an invalid page number"
                )
            text = entry.get("text")
            if text is None:
                text = LiteParseAdapter._text_from_items(entry.get("text_items"), path)
            if not isinstance(text, str):
                raise ParseCorruptError(f"LiteParse output for {path} contained a page with invalid text")
            if not text.strip():
                continue
            metadata = {"page": page_number, "page_count": len(pages)}
            for key, meta_key in (("width", "page_width"), ("height", "page_height")):
                value = entry.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metadata[meta_key] = value
            yield ParsedDocument(
                text=text,
                metadata=metadata,
                source_path=str(path),
                parser_name="liteparse",
            )

    @staticmethod
    def _text_from_items(text_items, path: Path) -> str:
        """Page text rebuilt from ``text_items`` when the page carries no ``text``."""
        if not isinstance(text_items, list):
            raise ParseCorruptError(
                f"LiteParse output for {path} contained a page with neither text nor text_items"
            )
        parts = []
        for item in text_items:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ParseCorruptError(
                    f"LiteParse output for {path} contained a text item with invalid text"
                )
            parts.append(item["text"])
        return "\n".join(parts)
