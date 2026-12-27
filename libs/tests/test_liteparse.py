"""
Contract tests for the official LiteParse CLI adapter (#102, #83).

A fake ``lit`` executable emits JSON in the shape the official CLI documents
for ``lit parse <file> --format json`` (``{"pages": [{"page", "width",
"height", "text", "text_items"}]}``, verified against @llamaindex/liteparse
2.15.0). No Node.js and no real LiteParse are needed in CI.
"""

import json
import os
import stat
import sys

import pytest

from libs.ragsearch.errors import (
    ParseCorruptError,
    ParseTimeoutError,
    ParserUnavailableError,
    UnsupportedFileTypeError,
)
from libs.ragsearch.parsers import FallbackParser, LiteParseAdapter, get_parser
from libs.ragsearch.parsers._liteparse import INSTALL_COMMAND, TESTED_LITEPARSE_VERSION

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake lit executable is a POSIX script")


def page(number, text, width=612, height=792):
    return {
        "page": number,
        "width": width,
        "height": height,
        "text": text,
        "text_items": [{"text": text, "x": 72, "y": 100, "width": 200, "height": 12}] if text else [],
    }


def write_fake_lit(tmp_path, body, name="lit"):
    """An executable named like the real CLI, running ``body`` as Python."""
    cli = tmp_path / name
    cli.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    return cli


def fake_lit_printing(tmp_path, payload, name="lit"):
    argv_file = tmp_path / "argv.json"
    body = (
        "import json, sys\n"
        f"open({str(argv_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        f"print({json.dumps(payload)!r})"
    )
    return write_fake_lit(tmp_path, body, name), argv_file


@pytest.fixture
def no_liteparse(monkeypatch):
    """No env override and no lit on PATH, whatever the host has installed."""
    monkeypatch.delenv(LiteParseAdapter.ENV_CLI_PATH, raising=False)
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.shutil.which", lambda name: None)


def use_cli(monkeypatch, cli):
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, str(cli))


@pytest.mark.parametrize("suffix", [".pdf", ".docx", ".png"])
def test_one_document_per_page_with_page_metadata(tmp_path, monkeypatch, suffix):
    payload = {"pages": [page(1, "first page text"), page(2, ""), page(3, "third page text")]}
    cli, argv_file = fake_lit_printing(tmp_path, payload)
    use_cli(monkeypatch, cli)
    path = tmp_path / f"scan{suffix}"
    path.write_bytes(b"placeholder")

    documents = list(LiteParseAdapter().parse(path))

    # The blank page is skipped, the page numbers keep the gap.
    assert [document.text for document in documents] == ["first page text", "third page text"]
    assert [document.metadata["page"] for document in documents] == [1, 3]
    assert documents[0].metadata == {
        "page": 1, "page_count": 3, "page_width": 612, "page_height": 792,
    }
    assert all(document.source_path == str(path) for document in documents)
    assert all(document.parser_name == "liteparse" for document in documents)
    # The official command line, exactly: no npx, no download on demand.
    assert json.loads(argv_file.read_text()) == ["parse", str(path), "--format", "json", "--quiet"]


def test_page_text_rebuilt_from_text_items_when_text_missing(tmp_path, monkeypatch):
    payload = {"pages": [{"page": 1, "text_items": [{"text": "line one"}, {"text": "line two"}]}]}
    cli, _ = fake_lit_printing(tmp_path, payload)
    use_cli(monkeypatch, cli)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    documents = list(LiteParseAdapter().parse(path))

    assert documents[0].text == "line one\nline two"
    assert documents[0].metadata == {"page": 1, "page_count": 1}


def test_all_blank_pages_yield_nothing(tmp_path, monkeypatch):
    cli, _ = fake_lit_printing(tmp_path, {"pages": [page(1, "  ")]})
    use_cli(monkeypatch, cli)
    path = tmp_path / "blank.png"
    path.write_bytes(b"placeholder")

    assert list(LiteParseAdapter().parse(path)) == []


def test_lit_on_path_is_detected_and_preferred(tmp_path, monkeypatch):
    cli, _ = fake_lit_printing(tmp_path, {"pages": [page(1, "ocr text")]})
    monkeypatch.delenv(LiteParseAdapter.ENV_CLI_PATH, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))

    assert LiteParseAdapter.available() is True
    assert LiteParseAdapter.resolve_cli() == str(cli)
    for suffix in (".pdf", ".docx", ".png", ".jpg"):
        assert isinstance(get_parser(tmp_path / f"file{suffix}"), LiteParseAdapter)
    # Text, Markdown and HTML stay with the built-in parser.
    for suffix in (".txt", ".md", ".html"):
        assert isinstance(get_parser(tmp_path / f"file{suffix}"), FallbackParser)


def test_env_override_wins_over_path(tmp_path, monkeypatch):
    on_path, _ = fake_lit_printing(tmp_path, {"pages": [page(1, "from path")]})
    override_dir = tmp_path / "elsewhere"
    override_dir.mkdir()
    override, _ = fake_lit_printing(override_dir, {"pages": [page(1, "from override")]})
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    use_cli(monkeypatch, override)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    assert LiteParseAdapter.resolve_cli() == str(override)
    assert list(LiteParseAdapter().parse(path))[0].text == "from override"
    assert on_path != override


def test_without_lit_pdf_and_docx_use_fallback_and_images_explain(tmp_path, no_liteparse):
    assert LiteParseAdapter.available() is False
    assert isinstance(get_parser(tmp_path / "a.pdf"), FallbackParser)
    assert isinstance(get_parser(tmp_path / "a.docx"), FallbackParser)
    with pytest.raises(UnsupportedFileTypeError, match="LiteParse") as excinfo:
        get_parser(tmp_path / "photo.png")
    assert INSTALL_COMMAND in str(excinfo.value)
    assert TESTED_LITEPARSE_VERSION in INSTALL_COMMAND


def test_parse_without_lit_raises_unavailable_naming_the_install(tmp_path, no_liteparse):
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    with pytest.raises(ParserUnavailableError, match="LiteParse CLI not found") as excinfo:
        list(LiteParseAdapter().parse(path))
    assert INSTALL_COMMAND in str(excinfo.value)


def test_broken_env_override_is_an_error_not_a_silent_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, str(tmp_path / "no-such-lit"))

    assert LiteParseAdapter.available() is False
    with pytest.raises(ParserUnavailableError, match="RAGSEARCH_LITEPARSE_CLI"):
        get_parser(tmp_path / "a.pdf")
    path = tmp_path / "a.pdf"
    path.write_bytes(b"placeholder")
    with pytest.raises(ParserUnavailableError, match="no-such-lit"):
        list(LiteParseAdapter().parse(path))


def test_non_executable_cli_is_unavailable_not_corrupt(tmp_path, monkeypatch):
    cli = tmp_path / "lit"
    cli.write_text("not a program", encoding="utf-8")
    use_cli(monkeypatch, cli)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    with pytest.raises(ParserUnavailableError, match="could not be run"):
        list(LiteParseAdapter().parse(path))


def test_timeout(tmp_path, monkeypatch):
    cli = write_fake_lit(tmp_path, "import time\ntime.sleep(30)")
    use_cli(monkeypatch, cli)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    with pytest.raises(ParseTimeoutError, match="timed out after 1s"):
        list(LiteParseAdapter(timeout_s=1).parse(path))


def test_non_zero_exit_carries_stderr(tmp_path, monkeypatch):
    cli = write_fake_lit(
        tmp_path,
        "import sys\nprint('LibreOffice is required for DOCX', file=sys.stderr)\nsys.exit(1)",
    )
    use_cli(monkeypatch, cli)
    path = tmp_path / "report.docx"
    path.write_bytes(b"placeholder")

    with pytest.raises(ParseCorruptError, match="LibreOffice is required"):
        list(LiteParseAdapter().parse(path))


@pytest.mark.parametrize(
    "stdout, message",
    [
        ("not-json", "not valid JSON"),
        ('{"documents": [{"text": "old contract"}]}', "did not contain a pages list"),
        ('{"text": "old contract"}', "did not contain a pages list"),
        ('{"pages": []}', "contained no pages"),
        ('{"pages": ["bad-entry"]}', "invalid page entry"),
        ('{"pages": [{"page": "1", "text": "x"}]}', "invalid page number"),
        ('{"pages": [{"page": 0, "text": "x"}]}', "invalid page number"),
        ('{"pages": [{"page": 1, "text": 123}]}', "invalid text"),
        ('{"pages": [{"page": 1}]}', "neither text nor text_items"),
        ('{"pages": [{"page": 1, "text_items": [{"text": 5}]}]}', "invalid text"),
    ],
)
def test_malformed_output(tmp_path, monkeypatch, stdout, message):
    cli = write_fake_lit(tmp_path, f"print({stdout!r})")
    use_cli(monkeypatch, cli)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"placeholder")

    with pytest.raises(ParseCorruptError, match=message):
        list(LiteParseAdapter().parse(path))


def test_command_never_downloads(tmp_path, monkeypatch, no_liteparse):
    command = LiteParseAdapter()._build_command(tmp_path / "scan.pdf")

    assert command == ["lit", "parse", str(tmp_path / "scan.pdf"), "--format", "json", "--quiet"]
    assert not any("npx" in part or "@llamaindex" in part or "--yes" in part for part in command)


def test_env_off_disables_liteparse_even_with_lit_on_path(tmp_path, monkeypatch):
    fake_lit_printing(tmp_path, {"pages": [page(1, "ocr text")]})
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv(LiteParseAdapter.ENV_CLI_PATH, "off")

    assert LiteParseAdapter.disabled() is True
    assert LiteParseAdapter.available() is False
    assert isinstance(get_parser(tmp_path / "a.pdf"), FallbackParser)
    with pytest.raises(UnsupportedFileTypeError, match="LiteParse"):
        get_parser(tmp_path / "photo.png")


def test_setup_indexes_a_scan_and_citations_name_the_page(tmp_path, monkeypatch):
    """End to end (#83): fake lit OCRs a scanned PDF, setup indexes it page
    by page, and the search citation carries the page number."""
    import importlib

    from libs.ragsearch.setup import setup
    from libs.tests.fakes import KeywordEmbeddingModel

    ragsearch_setup = importlib.import_module("libs.ragsearch.setup")
    monkeypatch.setattr(
        ragsearch_setup, "create_embedding_model",
        lambda **kwargs: KeywordEmbeddingModel(["roof", "water"]),
    )
    payload = {"pages": [page(1, "roof claim settled"), page(2, "water claim denied")]}
    cli, _ = fake_lit_printing(tmp_path, payload)
    use_cli(monkeypatch, cli)
    path = tmp_path / "scan.pdf"
    path.write_bytes(b"scanned placeholder")

    engine = setup(
        path, llm_provider=None, embedding_provider="sentence_transformers",
        embeddings_dir=str(tmp_path / "embeddings"),
    )

    assert engine.ingestion_diagnostics["selected_parser"] == "liteparse"
    results = engine.search("water", top_k=1)
    assert results[0]["citation"]["page"] == 2
    assert results[0]["citation"]["parser_name"] == "liteparse"
    assert results[0]["metadata"]["metadata"]["page"] == 2
