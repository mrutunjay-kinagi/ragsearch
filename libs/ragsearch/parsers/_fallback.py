"""
Pure-Python fallback document parser with optional backends.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from ..errors import ParseCorruptError, ParserUnavailableError, UnsupportedFileTypeError
from ._models import ParsedDocument

logger = logging.getLogger(__name__)


def _missing_dependency(package: str, file_kind: str) -> str:
    return (
        f"Cannot parse {file_kind} files: the '{package}' package is not installed. "
        f"It is a ragsearch dependency, so the installation looks incomplete; run: pip install {package}"
    )



def _docx_block_lines(parent, container) -> Iterator[str]:
    """Text of the paragraphs and tables directly inside ``container``, in document order.

    A table row becomes one line, its cells joined by `` | ``. A merged cell is read once, and a
    table inside a cell is read as part of that cell.
    """
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in container.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, parent).text
        elif tag == "tbl":
            for row in Table(child, parent).rows:
                cells, seen = [], set()
                for cell in row.cells:
                    if id(cell._tc) in seen:  # a horizontally merged cell is repeated per column
                        continue
                    seen.add(id(cell._tc))
                    cell_text = " ".join(
                        line.strip() for line in _docx_block_lines(cell, cell._tc) if line.strip()
                    )
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    yield " | ".join(cells)


def _docx_lines(document) -> Iterator[str]:
    """The text of a DOCX body: paragraphs and tables in the order they appear (#83)."""
    yield from _docx_block_lines(document, document.element.body)


class FallbackParser:
    """Built-in pure-Python document parser (the default for unstructured files)."""

    SUPPORTED_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}

    def supports(self, path: Path | str) -> bool:
        path = Path(path) if not isinstance(path, Path) else path
        return path.suffix.lower() in self.SUPPORTED_SUFFIXES

    def parse(self, path: Path | str) -> Iterator[ParsedDocument]:
        if path is None:
            raise ParseCorruptError("Input path cannot be None")
        if not isinstance(path, Path):
            path = Path(path)
        if not path.exists():
            raise ParseCorruptError(f"Input path is missing or unreadable: {path}")
        if not self.supports(path):
            raise UnsupportedFileTypeError(f"Unsupported file type: {path.suffix} for {path}")

        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                return
            yield ParsedDocument(
                text=text,
                metadata={},
                source_path=str(path),
                parser_name="fallback/plain_text",
            )
            return

        if suffix in {".html", ".htm"}:
            try:
                from bs4 import BeautifulSoup
            except ImportError as exc:
                raise ParserUnavailableError(_missing_dependency("beautifulsoup4", "HTML"), cause=exc) from exc

            text = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").get_text(" ", strip=True)
            if not text.strip():
                return
            yield ParsedDocument(
                text=text,
                metadata={},
                source_path=str(path),
                parser_name="fallback/bs4",
            )
            return

        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise ParserUnavailableError(_missing_dependency("pypdf", "PDF"), cause=exc) from exc

            try:
                reader = PdfReader(str(path))
                page_texts = [page.extract_text() or "" for page in reader.pages]
            except Exception as exc:
                raise ParseCorruptError(f"Failed to parse PDF file: {path}", cause=exc) from exc

            text = "\n".join(page_texts).strip()
            if not text:
                # No text layer at all: setup() raises NoDataFoundError and explains (#83).
                return
            blank = [number for number, page_text in enumerate(page_texts, 1) if not page_text.strip()]
            if blank:
                # Pages that are scans or images are lost without a sign otherwise.
                shown = ", ".join(str(number) for number in blank[:10]) + (", ..." if len(blank) > 10 else "")
                logger.warning(
                    "%d of %d pages of %s have no text and are not indexed (pages %s). If they are scans or "
                    "images, run OCR on the file first; ragsearch does no OCR.",
                    len(blank), len(page_texts), path, shown,
                )

            yield ParsedDocument(
                text=text,
                metadata={},
                source_path=str(path),
                parser_name="fallback/pypdf",
            )
            return

        if suffix == ".docx":
            try:
                import docx
            except ImportError as exc:
                raise ParserUnavailableError(_missing_dependency("python-docx", "DOCX"), cause=exc) from exc

            try:
                document = docx.Document(str(path))
                text = "\n".join(_docx_lines(document)).strip()
            except Exception as exc:
                raise ParseCorruptError(f"Failed to parse DOCX file: {path}", cause=exc) from exc

            if not text.strip():
                return

            yield ParsedDocument(
                text=text,
                metadata={},
                source_path=str(path),
                parser_name="fallback/python-docx",
            )
            return

        raise UnsupportedFileTypeError(f"Unsupported file type: {path.suffix} for {path}")
