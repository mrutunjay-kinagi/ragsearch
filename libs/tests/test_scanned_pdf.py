"""
A PDF without a text layer (a scan) cannot be indexed, because ragsearch does no OCR (#83).

The error has to say so and say what to do, and a PDF in which only some pages are scans must not lose
them without a sign. The PDFs are built here with pypdf: a page with text has a real content stream,
and a "scanned" page is a page with none.
"""

import importlib
import logging

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from libs.ragsearch.errors import NoDataFoundError, RagSearchError
from libs.ragsearch.parsers._fallback import FallbackParser
from libs.ragsearch.setup import setup
from libs.tests.fakes import KeywordEmbeddingModel

ragsearch_setup = importlib.import_module("libs.ragsearch.setup")


def make_pdf(path, pages):
    """Write a PDF with one page per entry: a string becomes a page of text, None a page with no text."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text is None:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path


@pytest.fixture
def offline_providers(monkeypatch):
    monkeypatch.setattr(ragsearch_setup, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(["roof", "water"]))


def _setup(path, tmp_path):
    return setup(path, llm_provider=None, embedding_provider="sentence_transformers", embeddings_dir=str(tmp_path / "embeddings"))


def test_the_helper_makes_pdfs_with_and_without_text(tmp_path):
    reader = PdfReader(str(make_pdf(tmp_path / "mixed.pdf", ["roof claim", None])))

    assert [(page.extract_text() or "").strip() for page in reader.pages] == ["roof claim", ""]


def test_a_scanned_pdf_says_there_is_no_text_layer_and_what_to_do(tmp_path, offline_providers, monkeypatch):
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.shutil.which", lambda name: None)
    monkeypatch.delenv("RAGSEARCH_LITEPARSE_CLI", raising=False)
    path = make_pdf(tmp_path / "scan.pdf", [None, None])

    with pytest.raises(NoDataFoundError) as excinfo:
        _setup(path, tmp_path)

    message = str(excinfo.value)
    assert f"No data found in parsed input file: {path}" in message  # the earlier wording is kept
    assert "no extractable text" in message and "no text layer" in message
    assert "@llamaindex/liteparse@2.15.0" in message and "ocrmypdf" in message
    assert isinstance(excinfo.value, RagSearchError)


def test_an_upper_case_suffix_gets_the_same_message(tmp_path, offline_providers):
    assert "LiteParse" in ragsearch_setup._no_data_message(tmp_path / "SCAN.PDF")


def test_an_empty_text_file_is_not_told_about_ocr(tmp_path, offline_providers):
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")

    with pytest.raises(NoDataFoundError) as excinfo:
        _setup(path, tmp_path)

    assert "OCR" not in str(excinfo.value)
    assert f"No data found in parsed input file: {path}" in str(excinfo.value)


def test_a_partly_scanned_pdf_is_indexed_and_warns_about_the_lost_pages(tmp_path, offline_providers, caplog, monkeypatch):
    monkeypatch.setattr("libs.ragsearch.parsers._liteparse.shutil.which", lambda name: None)
    monkeypatch.delenv("RAGSEARCH_LITEPARSE_CLI", raising=False)
    path = make_pdf(tmp_path / "report.pdf", ["roof claim", None, "water claim", None])

    with caplog.at_level(logging.WARNING, logger="libs.ragsearch.parsers._fallback"):
        engine = _setup(path, tmp_path)

    warnings = [record.getMessage() for record in caplog.records if "have no text" in record.getMessage()]
    assert len(warnings) == 1
    assert "2 of 4 pages" in warnings[0] and "pages 2, 4" in warnings[0] and "LiteParse" in warnings[0]
    text = " ".join(engine.index_data["combined_text"])
    assert "roof claim" in text and "water claim" in text


def test_a_pdf_with_text_on_every_page_does_not_warn(tmp_path, caplog):
    path = make_pdf(tmp_path / "text.pdf", ["roof claim", "water claim"])

    with caplog.at_level(logging.WARNING, logger="libs.ragsearch.parsers._fallback"):
        documents = list(FallbackParser().parse(path))

    assert len(documents) == 1 and "roof claim" in documents[0].text
    assert not [record for record in caplog.records if "have no text" in record.getMessage()]


def test_a_long_list_of_blank_pages_is_cut_short(tmp_path, caplog):
    path = make_pdf(tmp_path / "long.pdf", ["roof claim"] + [None] * 14)

    with caplog.at_level(logging.WARNING, logger="libs.ragsearch.parsers._fallback"):
        list(FallbackParser().parse(path))

    (message,) = [record.getMessage() for record in caplog.records if "have no text" in record.getMessage()]
    assert "14 of 15 pages" in message and "pages 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, ..." in message
