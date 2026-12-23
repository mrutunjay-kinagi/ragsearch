"""
Tests for parser boundary contracts and fallback behavior.
"""

from dataclasses import asdict
import builtins
import json
from pathlib import Path
import zipfile

import pytest

from libs.ragsearch.errors import (
    ParseCorruptError,
    ParseTimeoutError,
    ParsingError,
    ParserUnavailableError,
    RagSearchError,
    UnsupportedFileTypeError,
)
from libs.ragsearch.parsers import DocumentParser, FallbackParser, LiteParseAdapter, ParsedDocument, get_parser


class DuckParser:
    def supports(self, path: Path) -> bool:
        return path.suffix == ".txt"

    def parse(self, path: Path):
        yield ParsedDocument(text=path.read_text(encoding="utf-8"), metadata={"parser": "duck"})


def test_parsed_document_can_be_serialized():
    parsed = ParsedDocument(text="hello", metadata={"source": "fixture"})
    data = asdict(parsed)

    assert data["text"] == "hello"
    assert data["metadata"] == {"source": "fixture"}
    assert data["source_path"] == ""
    assert data["parser_name"] == ""


def test_duck_typed_parser_satisfies_protocol():
    parser = DuckParser()

    assert isinstance(parser, DocumentParser)
    assert parser.supports(Path("note.txt")) is True


def test_duck_typed_parser_uses_text_fixture(tmp_path):
    parser = DuckParser()
    path = tmp_path / "note.txt"
    path.write_text("duck parser fixture", encoding="utf-8")

    assert next(parser.parse(path)).metadata == {"parser": "duck"}


def test_parsing_error_is_subclass_of_ragsearch_error():
    assert issubclass(ParsingError, RagSearchError)


def test_fallback_parser_raises_for_none_path():
    with pytest.raises(ParseCorruptError, match="cannot be None"):
        list(FallbackParser().parse(None))


def test_fallback_parser_raises_for_unsupported_extension(tmp_path):
    path = tmp_path / "sample.xyz"
    path.write_text("unknown", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
        list(FallbackParser().parse(path))


def test_fallback_parser_reads_text_fixture(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello fallback", encoding="utf-8")

    documents = list(FallbackParser().parse(path))

    assert len(documents) == 1
    assert documents[0].text == "hello fallback"
    assert documents[0].parser_name == "fallback/plain_text"


def test_liteparse_adapter_returns_documents_for_mocked_subprocess(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored by mock", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps(
            {
                "text": "liteparse text",
                "metadata": {"pages": 1},
                "source_path": str(path),
                "parser_name": "liteparse",
            }
        )
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    documents = list(LiteParseAdapter().parse(path))

    assert len(documents) == 1
    assert documents[0].text == "liteparse text"
    assert documents[0].metadata == {"pages": 1}
    assert documents[0].parser_name == "liteparse"


def test_liteparse_adapter_raises_unavailable_when_node_missing(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: False))

    with pytest.raises(ParserUnavailableError, match="LiteParse CLI not found"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_timeout(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")

    def raise_timeout(*args, **kwargs):
        import subprocess

        raise subprocess.TimeoutExpired(cmd="liteparse", timeout=60)

    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", raise_timeout)

    with pytest.raises(ParseTimeoutError, match="timed out"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_timeout_configurable(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps({"text": "ok"})
        stderr = ""

    captured = {}

    def fake_run(*args, **kwargs):
        captured["timeout"] = kwargs.get("timeout")
        return FakeCompletedProcess()

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", fake_run)

    documents = list(LiteParseAdapter(timeout_s=7).parse(path))

    assert captured["timeout"] == 7
    assert len(documents) == 1


def test_liteparse_adapter_raises_for_empty_documents_list(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps({"documents": []})
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="did not contain documents"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_invalid_document_shapes(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps(
            {
                "documents": [
                    {"text": 123, "metadata": {}},
                ]
            }
        )
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="invalid text"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_invalid_metadata_shape(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps(
            {
                "documents": [
                    {"text": "ok", "metadata": ["not", "a", "dict"]},
                ]
            }
        )
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="invalid metadata"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_non_zero_exit(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="LiteParse failed"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_invalid_json(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = "not-json"
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="not valid JSON"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_missing_documents_list(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps({"summary": "no documents"})
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="did not contain documents"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_adapter_raises_for_invalid_document_entry(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("ignored", encoding="utf-8")

    class FakeCompletedProcess:
        returncode = 0
        stdout = json.dumps({"documents": ["bad-entry"]})
        stderr = ""

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.subprocess.run", lambda *args, **kwargs: FakeCompletedProcess())

    with pytest.raises(ParseCorruptError, match="invalid document entry"):
        list(LiteParseAdapter().parse(path))


def test_get_parser_raises_for_none_path():
    with pytest.raises(UnsupportedFileTypeError, match="got None"):
        get_parser(None)


def test_get_parser_prefers_liteparse_when_available(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: True))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")

    parser = get_parser(path)

    assert isinstance(parser, LiteParseAdapter)


def test_liteparse_available_honors_env_cli_path(monkeypatch, tmp_path):
    cli_path = tmp_path / "liteparse-cli"
    cli_path.write_text("#!/bin/sh\necho ok", encoding="utf-8")

    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, str(cli_path))
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.shutil.which", lambda _: None)

    assert LiteParseAdapter.available() is True


def test_fallback_parser_empty_txt_file_yields_no_documents(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")

    documents = list(FallbackParser().parse(path))

    assert documents == []


def test_fallback_parser_docx_missing_raises_unavailable(monkeypatch, tmp_path):
    path = tmp_path / "sample.docx"
    path.write_text("fake", encoding="utf-8")

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "docx":
            raise ImportError("missing docx")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ParserUnavailableError, match="pip install python-docx"):
        list(FallbackParser().parse(path))


# --- DOCX headers, footers, text boxes and notes (#83) -----------------------------------------
# Generated with python-docx, plus raw package edits for the parts python-docx cannot write
# (text boxes, footnotes, the odd/even settings switch), shaped the way Word writes them.

_DOCX_NS = {
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "v": "urn:schemas-microsoft-com:vml",
}


def _docx_text(path) -> str:
    documents = list(FallbackParser().parse(path))
    assert len(documents) == 1
    assert documents[0].parser_name == "fallback/python-docx"
    return documents[0].text


def _rewrite_docx(path, edits=None, additions=None):
    """Apply ``part -> str -> str`` edits and new parts to the DOCX package at ``path``."""
    with zipfile.ZipFile(path) as package:
        items = {name: package.read(name) for name in package.namelist()}
    for part, edit in (edits or {}).items():
        items[part] = edit(items[part].decode("utf-8")).encode("utf-8")
    for part, text in (additions or {}).items():
        items[part] = text.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        for name, data in items.items():
            package.writestr(name, data)


def _with_namespaces(xml: str) -> str:
    declarations = "".join(
        f' xmlns:{prefix}="{uri}"' for prefix, uri in _DOCX_NS.items() if f"xmlns:{prefix}=" not in xml
    )
    if not declarations:
        return xml
    root_end = xml.index(">", xml.index("<w:document"))
    return xml[:root_end] + declarations + xml[root_end:]


def _insert_body_xml(path, fragment: str):
    """Insert block XML at the end of the body, before the final section properties."""

    def edit(xml: str) -> str:
        xml = _with_namespaces(xml)
        marker = "<w:sectPr"
        if marker in xml:
            head, _, tail = xml.rpartition(marker)
            return head + fragment + marker + tail
        assert "</w:body>" in xml
        return xml.replace("</w:body>", fragment + "</w:body>")

    _rewrite_docx(path, edits={"word/document.xml": edit})


def _textbox_run(text: str) -> str:
    """A text box run the way Word writes it: DrawingML choice plus a VML fallback copy."""
    box = f"<w:txbxContent><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:txbxContent>"
    return (
        "<w:r><mc:AlternateContent>"
        '<mc:Choice Requires="wps"><w:drawing><wp:inline><a:graphic>'
        '<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
        f"<wps:wsp><wps:txbx>{box}</wps:txbx></wps:wsp>"
        "</a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict><v:shape><v:textbox>{box}</v:textbox></v:shape></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>"
    )


def test_fallback_parser_docx_header_and_footer_only(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    section = document.sections[0]
    section.header.paragraphs[0].text = "Header only fact"
    section.footer.paragraphs[0].text = "Footer only fact"
    path = tmp_path / "header-footer-only.docx"
    document.save(str(path))

    assert _docx_text(path) == "Header only fact\nFooter only fact"


def test_fallback_parser_docx_empty_yields_no_documents(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "empty.docx"
    docx.Document().save(str(path))

    assert list(FallbackParser().parse(path)) == []


def test_fallback_parser_docx_table_plus_linked_header_and_footer(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Section one body.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Diagnosis"
    table.rows[0].cells[1].text = "Radiculopathy"
    document.add_section()  # second section links its header and footer to the first
    document.add_paragraph("Section two body.")
    section = document.sections[0]
    section.header.paragraphs[0].text = "Clinic letterhead"
    section.footer.paragraphs[0].text = "Clinic footer"
    path = tmp_path / "table-header.docx"
    document.save(str(path))

    text = _docx_text(path)

    assert text.count("Clinic letterhead") == 1
    assert text.count("Clinic footer") == 1
    assert (
        text.index("Clinic letterhead")
        < text.index("Section one body.")
        < text.index("Diagnosis | Radiculopathy")
        < text.index("Clinic footer")
        < text.index("Section two body.")
    )


def test_fallback_parser_docx_distinct_and_copied_section_headers(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("First section body.")
    document.add_section()
    document.add_paragraph("Second section body.")
    document.sections[0].header.paragraphs[0].text = "Shared letterhead"
    second = document.sections[1].header
    second.is_linked_to_previous = False
    second.paragraphs[0].text = "Shared letterhead"  # copied, not linked: still read once
    path = tmp_path / "copied-header.docx"
    document.save(str(path))

    assert _docx_text(path).count("Shared letterhead") == 1

    second.paragraphs[0].text = "Second letterhead"
    document.save(str(path))
    text = _docx_text(path)
    assert (
        text.index("Shared letterhead")
        < text.index("First section body.")
        < text.index("Second letterhead")
        < text.index("Second section body.")
    )


def _first_and_even_document(path, *, even_enabled: bool):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Body text.")
    section = document.sections[0]
    section.different_first_page_header_footer = True
    section.first_page_header.paragraphs[0].text = "First header"
    section.header.paragraphs[0].text = "Default header"
    section.even_page_header.paragraphs[0].text = "Even header"
    section.first_page_footer.paragraphs[0].text = "First footer"
    section.footer.paragraphs[0].text = "Default footer"
    section.even_page_footer.paragraphs[0].text = "Even footer"
    document.save(str(path))
    if even_enabled:
        def enable(xml: str) -> str:
            opening_end = xml.index(">", xml.index("<w:settings")) + 1
            return xml[:opening_end] + "<w:evenAndOddHeaders/>" + xml[opening_end:]

        _rewrite_docx(path, edits={"word/settings.xml": enable})


def test_fallback_parser_docx_first_default_and_even_headers(tmp_path):
    path = tmp_path / "first-even.docx"
    _first_and_even_document(path, even_enabled=True)

    text = _docx_text(path)

    assert text.splitlines() == [
        "First header",
        "Default header",
        "Even header",
        "Body text.",
        "First footer",
        "Default footer",
        "Even footer",
    ]


def test_fallback_parser_docx_even_header_ignored_until_enabled(tmp_path):
    path = tmp_path / "even-off.docx"
    _first_and_even_document(path, even_enabled=False)

    text = _docx_text(path)

    assert "Even header" not in text
    assert "Even footer" not in text
    assert "First header" in text
    assert "Default header" in text


def test_fallback_parser_docx_stale_first_header_ignored(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Body text.")
    section = document.sections[0]
    section.different_first_page_header_footer = True
    section.first_page_header.paragraphs[0].text = "Stale first header"
    section.header.paragraphs[0].text = "Default header"
    section.different_first_page_header_footer = False  # part and reference stay, Word hides it
    path = tmp_path / "stale-first.docx"
    document.save(str(path))

    text = _docx_text(path)

    assert "Stale first header" not in text
    assert "Default header" in text


def test_fallback_parser_docx_header_table_and_textbox(tmp_path):
    docx = pytest.importorskip("docx")
    from docx.shared import Inches

    document = docx.Document()
    document.add_paragraph("Body text.")
    header = document.sections[0].header
    header.paragraphs[0].text = "Header host"
    table = header.add_table(rows=1, cols=2, width=Inches(4))
    table.rows[0].cells[0].text = "Ward"
    table.rows[0].cells[1].text = "North wing"
    path = tmp_path / "header-table.docx"
    document.save(str(path))
    with zipfile.ZipFile(path) as package:
        part = next(
            name
            for name in package.namelist()
            if name.startswith("word/header") and b"Header host" in package.read(name)
        )

    def add_box(xml: str) -> str:
        xml = _with_namespaces(xml.replace("<w:hdr", "<w:document", 1)).replace(
            "<w:document", "<w:hdr", 1
        )
        marker = "<w:t>Header host</w:t></w:r></w:p>"
        assert marker in xml
        return xml.replace(marker, "<w:t>Header host</w:t></w:r>" + _textbox_run("Header box") + "</w:p>")

    _rewrite_docx(path, edits={part: add_box})
    text = _docx_text(path)

    assert text.count("Header box") == 1
    assert text.index("Header host") < text.index("Header box") < text.index("Ward | North wing")
    assert text.index("Ward | North wing") < text.index("Body text.")


def test_fallback_parser_docx_textbox_only_read_once(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "textbox-only.docx"
    docx.Document().save(str(path))
    _insert_body_xml(path, f"<w:p>{_textbox_run('Text box only fact')}</w:p>")

    # The mc:Fallback copy of the same box must not double the text.
    assert _docx_text(path) == "Text box only fact"


def test_fallback_parser_docx_textbox_after_host_and_in_table_cell(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Anchor sentence.")
    table = document.add_table(rows=1, cols=1)
    table.rows[0].cells[0].text = "Cell host"
    document.add_paragraph("Closing sentence.")
    path = tmp_path / "textbox-host.docx"
    document.save(str(path))

    def edit(xml: str) -> str:
        xml = _with_namespaces(xml)
        anchor = "<w:t>Anchor sentence.</w:t></w:r></w:p>"
        assert anchor in xml
        xml = xml.replace(
            anchor, "<w:t>Anchor sentence.</w:t></w:r>" + _textbox_run("Sidebar fact") + "</w:p>"
        )
        cell = "<w:t>Cell host</w:t></w:r></w:p>"
        assert cell in xml
        return xml.replace(
            cell, "<w:t>Cell host</w:t></w:r>" + _textbox_run("Cell box fact") + "</w:p>"
        )

    _rewrite_docx(path, edits={"word/document.xml": edit})
    text = _docx_text(path)

    assert text.count("Sidebar fact") == 1
    assert text.count("Cell box fact") == 1
    assert (
        text.index("Anchor sentence.")
        < text.index("Sidebar fact")
        < text.index("Cell host")
        < text.index("Cell box fact")
        < text.index("Closing sentence.")
    )


def test_fallback_parser_docx_vml_only_and_nested_textboxes(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "vml-nested.docx"
    docx.Document().save(str(path))
    vml_only = (
        "<w:p><w:r><w:pict><v:shape><v:textbox><w:txbxContent>"
        "<w:p><w:r><w:t>VML only fact</w:t></w:r></w:p>"
        "</w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p>"
    )
    nested_box = (
        "<w:txbxContent><w:p><w:r><w:t>Outer box fact</w:t></w:r>"
        + _textbox_run("Inner box fact")
        + "</w:p></w:txbxContent>"
    )
    nested = (
        "<w:p><w:r><mc:AlternateContent>"
        '<mc:Choice Requires="wps"><w:drawing><wp:inline><a:graphic>'
        '<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
        f"<wps:wsp><wps:txbx>{nested_box}</wps:txbx></wps:wsp>"
        "</a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict><v:shape><v:textbox>{nested_box}</v:textbox></v:shape></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r></w:p>"
    )
    _insert_body_xml(path, vml_only + nested)

    text = _docx_text(path)

    assert text.count("VML only fact") == 1
    assert text.count("Outer box fact") == 1
    assert text.count("Inner box fact") == 1


def test_fallback_parser_docx_footnotes_and_endnotes(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Body with notes.")
    path = tmp_path / "notes.docx"
    document.save(str(path))

    word_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    footnotes = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:footnotes xmlns:w="{word_ns}">'
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>Separator layout</w:t></w:r></w:p></w:footnote>'
        '<w:footnote w:type="continuationSeparator" w:id="0">'
        "<w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>"
        '<w:footnote w:id="1"><w:p><w:r><w:footnoteRef/></w:r>'
        "<w:r><w:t>Footnote alpha.</w:t></w:r></w:p></w:footnote>"
        '<w:footnote w:id="2"><w:p><w:r><w:t>Footnote beta.</w:t></w:r></w:p>'
        "<w:tbl><w:tr>"
        "<w:tc><w:p><w:r><w:t>Note cell</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Note value</w:t></w:r></w:p></w:tc>"
        "</w:tr></w:tbl></w:footnote>"
        '<w:footnote w:id="3"><w:p><w:r><w:t>Unreferenced footnote.</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    endnotes = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:endnotes xmlns:w="{word_ns}">'
        '<w:endnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:endnote>'
        '<w:endnote w:id="1"><w:p><w:r><w:t>Endnote fact.</w:t></w:r></w:p></w:endnote>'
        "</w:endnotes>"
    )

    def add_references(xml: str) -> str:
        marker = "<w:t>Body with notes.</w:t></w:r></w:p>"
        assert marker in xml
        references = (
            '<w:r><w:footnoteReference w:id="2"/></w:r>'
            '<w:r><w:footnoteReference w:id="1"/></w:r>'
            '<w:r><w:endnoteReference w:id="1"/></w:r>'
        )
        return xml.replace(marker, "<w:t>Body with notes.</w:t></w:r>" + references + "</w:p>")

    def add_content_types(xml: str) -> str:
        overrides = (
            '<Override PartName="/word/footnotes.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
            '<Override PartName="/word/endnotes.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.endnotes+xml"/>'
        )
        assert "</Types>" in xml
        return xml.replace("</Types>", overrides + "</Types>")

    def add_relationships(xml: str) -> str:
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        relationships = (
            f'<Relationship Id="rIdFootnotes" Type="{rel}/footnotes" Target="footnotes.xml"/>'
            f'<Relationship Id="rIdEndnotes" Type="{rel}/endnotes" Target="endnotes.xml"/>'
        )
        assert "</Relationships>" in xml
        return xml.replace("</Relationships>", relationships + "</Relationships>")

    _rewrite_docx(
        path,
        edits={
            "word/document.xml": add_references,
            "[Content_Types].xml": add_content_types,
            "word/_rels/document.xml.rels": add_relationships,
        },
        additions={"word/footnotes.xml": footnotes, "word/endnotes.xml": endnotes},
    )
    text = _docx_text(path)

    assert "Separator layout" not in text
    assert (
        text.index("Body with notes.")
        < text.index("Footnote beta.")  # reference order, not id order
        < text.index("Note cell | Note value")
        < text.index("Footnote alpha.")
        < text.index("Unreferenced footnote.")
        < text.index("Endnote fact.")
    )


def test_fallback_parser_docx_broken_header_and_notes_parts_keep_body(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Body survives.")
    document.sections[0].header.paragraphs[0].text = "Unreachable header"
    path = tmp_path / "broken-parts.docx"
    document.save(str(path))

    def drop_header_relationship(xml: str) -> str:
        # The header relationship element starts before its Target attribute.
        start = xml.rindex("<Relationship", 0, xml.index('Target="header'))
        end = xml.index("/>", start) + 2
        return xml[:start] + xml[end:]

    def add_content_type(xml: str) -> str:
        override = (
            '<Override PartName="/word/footnotes.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        )
        return xml.replace("</Types>", override + "</Types>")

    _rewrite_docx(
        path,
        edits={
            "word/_rels/document.xml.rels": drop_header_relationship,
            "[Content_Types].xml": add_content_type,
        },
        additions={"word/footnotes.xml": "not xml at all"},
    )

    assert _docx_text(path) == "Body survives."


def test_fallback_parser_html_missing_bs4_raises_unavailable(monkeypatch, tmp_path):
    path = tmp_path / "sample.html"
    path.write_text("<p>hello</p>", encoding="utf-8")

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "bs4":
            raise ImportError("missing bs4")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ParserUnavailableError, match="pip install beautifulsoup4"):
        list(FallbackParser().parse(path))


def test_get_parser_falls_back_when_liteparse_unavailable(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(LiteParseAdapter, "available", classmethod(lambda cls: False))

    parser = get_parser(path)

    assert isinstance(parser, FallbackParser)


def test_get_parser_raises_for_unknown_extension(tmp_path):
    path = tmp_path / "sample.xyz"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError, match="Unsupported file type"):
        get_parser(path)


def test_liteparse_is_not_selected_by_default_even_with_node_and_npx(monkeypatch, tmp_path):
    # The npm package the adapter used to call does not exist, and the real LiteParse CLI
    # has a different interface (#100), so LiteParse must be opted into explicitly.
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.delenv(LiteParseAdapter.ENV_CLI_PATH, raising=False)
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.shutil.which", lambda name: f"/usr/bin/{name}")

    assert LiteParseAdapter.available() is False
    assert isinstance(get_parser(path), FallbackParser)


def test_liteparse_without_configured_cli_raises_clear_unavailable_error(monkeypatch, tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.delenv(LiteParseAdapter.ENV_CLI_PATH, raising=False)

    with pytest.raises(ParserUnavailableError, match="RAGSEARCH_LITEPARSE_CLI"):
        list(LiteParseAdapter().parse(path))


def test_liteparse_never_invokes_an_unpublished_npm_package(monkeypatch, tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "compatible-liteparse-cli")

    command = LiteParseAdapter()._build_command(path)

    assert command == ["compatible-liteparse-cli", "--json", str(path)]
    assert not any("npx" in part or "@run-llama" in part for part in command)


def test_fallback_parser_pdf_missing_pypdf_names_the_package_to_install(monkeypatch, tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.4")

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pypdf":
            raise ImportError("missing pypdf")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ParserUnavailableError, match="pip install pypdf"):
        list(FallbackParser().parse(path))


@pytest.mark.parametrize("module", ["pypdf", "docx", "bs4"])
def test_fallback_parser_dependencies_are_installed_with_ragsearch(module):
    # pypdf, python-docx and beautifulsoup4 are regular dependencies (#100).
    __import__(module)
