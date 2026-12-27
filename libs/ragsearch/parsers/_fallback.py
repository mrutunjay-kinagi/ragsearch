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



def _local_name(tag) -> str:
    """The local part of a possibly namespaced XML tag, or "" for comments and the like."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _docx_textbox_contents(element) -> Iterator:
    """Outermost ``w:txbxContent`` elements under ``element``, in document order.

    Word stores a text box twice: a DrawingML ``mc:Choice`` and a VML ``mc:Fallback`` holding the
    same text, so the fallback is read only when the choice carries no text box. A text box inside
    a text box is left to the outer one's own block walk, so nothing is read twice.
    """
    for child in element:
        tag = _local_name(child.tag)
        if tag == "txbxContent":
            yield child
        elif tag == "AlternateContent":
            choices = [node for node in child if _local_name(node.tag) == "Choice"]
            boxes = [box for node in choices for box in _docx_textbox_contents(node)]
            if not boxes:
                fallbacks = [node for node in child if _local_name(node.tag) == "Fallback"]
                boxes = [box for node in fallbacks for box in _docx_textbox_contents(node)]
            yield from boxes
        else:
            yield from _docx_textbox_contents(child)


def _docx_block_lines(parent, container) -> Iterator[str]:
    """Text of the paragraphs and tables directly inside ``container``, in document order.

    A table row becomes one line, its cells joined by `` | ``. A merged cell is read once, and a
    table inside a cell is read as part of that cell.
    """
    for child in container:
        yield from _docx_child_lines(parent, child)


def _docx_child_lines(parent, child) -> Iterator[str]:
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    tag = _local_name(child.tag)
    if tag == "p":
        yield Paragraph(child, parent).text
        # A floating text box is anchored in a run of this paragraph, but its text is not part of
        # the paragraph text. The host paragraph stays whole and its text boxes follow it: a
        # floating box has no fixed reading position, and splitting the host sentence around it
        # would hurt search more than this order does.
        for box in _docx_textbox_contents(child):
            yield from _docx_block_lines(parent, box)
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
    elif tag == "sdt":
        # A content control wrapping blocks: read what it wraps.
        for node in child:
            if _local_name(node.tag) == "sdtContent":
                yield from _docx_block_lines(parent, node)
    elif tag == "txbxContent":
        yield from _docx_block_lines(parent, child)
    else:
        # A wrapper such as w:customXml or w:smartTag around blocks, or anything else that might
        # anchor a text box. Only blocks and text boxes are read, so properties (w:pPr, w:tcPr,
        # w:sectPr) contribute nothing.
        blocks = [node for node in child if _local_name(node.tag) in {"p", "tbl", "sdt", "txbxContent"}]
        if blocks:
            for node in blocks:
                yield from _docx_child_lines(parent, node)
        else:
            for box in _docx_textbox_contents(child):
                yield from _docx_block_lines(parent, box)


def _docx_body_sections(document) -> list[list[str]]:
    """Body lines split by section, so each section's header and footer can wrap its own text.

    A section ends at a ``w:sectPr``: the final one sits directly in the body, earlier ones sit in
    the paragraph properties of the section's last paragraph.
    """
    chunks: list[list[str]] = []
    current: list[str] | None = []
    for child in document.element.body:
        if _local_name(child.tag) == "sectPr":
            chunks.append(current if current is not None else [])
            current = None
            continue
        if current is None:
            current = []
        current.extend(_docx_child_lines(document, child))
        if _local_name(child.tag) == "p" and any(
            _local_name(node.tag) == "sectPr"
            for props in child
            if _local_name(props.tag) == "pPr"
            for node in props
        ):
            chunks.append(current)
            current = None
    if current is not None:
        chunks.append(current)
    return chunks


def _docx_even_headers_enabled(document) -> bool:
    """Whether settings turn on different odd and even headers (``w:evenAndOddHeaders``)."""
    try:
        settings = document.settings.element
    except Exception:  # a document without a settings part has the switch off
        return False
    for child in settings:
        if _local_name(child.tag) == "evenAndOddHeaders":
            value = next((v for k, v in child.attrib.items() if _local_name(k) == "val"), None)
            return value is None or value.lower() not in {"0", "false", "off"}
    return False


def _docx_header_footer_lines(document, section, seen_parts: set, seen_blocks: set) -> tuple[list[str], list[str]]:
    """One section's header and footer lines, each distinct part read once per document.

    Order is first page, then default (odd pages), then even pages, matching page order as far as
    one text stream can. The first page variant counts only when the section enables it
    (``w:titlePg``) and the even variant only when the document enables odd/even headers, so a
    stale part Word no longer shows is not indexed. A header or footer linked to the previous
    section, or copied into another section with identical text, is read at its first section
    only: it repeats on every page, and indexing every copy would crowd out body text.
    """
    even = _docx_even_headers_enabled(document)

    def collect(kind: str) -> list[str]:
        attrs = []
        if section.different_first_page_header_footer:
            attrs.append(f"first_page_{kind}")
        attrs.append(kind)
        if even:
            attrs.append(f"even_page_{kind}")
        lines: list[str] = []
        for attr in attrs:
            try:
                part = getattr(section, attr)
                partname = str(part.part.partname)
                if partname in seen_parts:
                    continue
                seen_parts.add(partname)
                block = [line for line in _docx_block_lines(part, part._element) if line.strip()]
            except Exception:
                # A broken header or footer reference costs that part only, never the document.
                logger.warning("Could not read a DOCX %s; it is not indexed", kind)
                continue
            if not block or tuple(block) in seen_blocks:
                continue
            seen_blocks.add(tuple(block))
            lines.extend(block)
        return lines

    return collect("header"), collect("footer")


def _docx_note_lines(document, partname: str, note_name: str, reference_name: str) -> list[str]:
    """Footnote or endnote lines from their package part, in reference order.

    python-docx has no notes API, so the part is read directly. Separator notes (``w:type``) are
    layout, not text, and are skipped. Notes nobody references follow the referenced ones rather
    than being dropped. A part that cannot be read costs the notes only, never the document.
    """
    part = next(
        (p for p in document.part.package.iter_parts() if str(p.partname) == partname), None
    )
    if part is None:
        return []
    try:
        from docx.oxml import parse_xml

        root = parse_xml(part.blob)
    except Exception:
        logger.warning("Could not read %s; its notes are not indexed", partname)
        return []

    notes = {}
    for node in root:
        if _local_name(node.tag) != note_name:
            continue
        if any(_local_name(key) == "type" for key in node.attrib):
            continue
        note_id = next((v for k, v in node.attrib.items() if _local_name(k) == "id"), None)
        if note_id is not None:
            notes[note_id] = node

    ordered: list[str] = []
    for element in document.element.iter():
        if _local_name(element.tag) == reference_name:
            note_id = next((v for k, v in element.attrib.items() if _local_name(k) == "id"), None)
            if note_id in notes and note_id not in ordered:
                ordered.append(note_id)
    ordered.extend(note_id for note_id in notes if note_id not in ordered)

    lines: list[str] = []
    for note_id in ordered:
        lines.extend(line for line in _docx_block_lines(document, notes[note_id]) if line.strip())
    return lines


def _docx_lines(document) -> Iterator[str]:
    """The text of a DOCX file, in reading order as far as one stream allows (#83).

    Per section: its headers, then its body paragraphs and tables (text boxes after their host
    paragraph), then its footers. Footnotes and endnotes close the document, the way endnotes
    print, instead of splitting the sentences that reference them.
    """
    chunks = _docx_body_sections(document)
    sections = list(document.sections)
    seen_parts: set = set()
    seen_blocks: set = set()
    for index, chunk in enumerate(chunks):
        headers: list[str] = []
        footers: list[str] = []
        if index < len(sections):
            headers, footers = _docx_header_footer_lines(
                document, sections[index], seen_parts, seen_blocks
            )
        yield from headers
        yield from chunk
        yield from footers
    # Defensive: section properties without a body chunk still carry headers worth indexing.
    for section in sections[len(chunks):]:
        headers, footers = _docx_header_footer_lines(document, section, seen_parts, seen_blocks)
        yield from headers
        yield from footers
    yield from _docx_note_lines(document, "/word/footnotes.xml", "footnote", "footnoteReference")
    yield from _docx_note_lines(document, "/word/endnotes.xml", "endnote", "endnoteReference")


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
                    "images, install LiteParse so ragsearch can OCR them (see docs/advanced-usage.md), "
                    "or run OCR on the file first.",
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
