"""Sprint 5 integration: features combined that no single branch tested.

Multi-source (ADR-0019) with LiteParse page citations (#102), with DOCX
headers (#83), and served through create_app() (#98). Each branch passed
alone; the combinations are new code paths.
"""

import json
import stat
import sys

import pytest

from libs.ragsearch.setup import setup

pytest.importorskip("duckdb", reason="the sql extra is not installed")


def _setup(data_path, **options):
    options.setdefault("llm_provider", None)
    options.setdefault("embedding_provider", None)
    return setup(data_path, **options)


def _claims(tmp_path):
    table = tmp_path / "claims.csv"
    table.write_text("claim_id,status\nCLM-1,open\nCLM-2,closed\n", encoding="utf-8")
    return table


@pytest.mark.skipif(sys.platform == "win32", reason="fake lit executable is a POSIX script")
def test_liteparse_page_citations_inside_a_multi_source_index(tmp_path, monkeypatch):
    folder = tmp_path / "scans"
    folder.mkdir()
    (folder / "scan.pdf").write_bytes(b"placeholder")
    payload = {
        "pages": [
            {"page": 1, "width": 612, "height": 792, "text": "harbour invoice page",
             "text_items": []},
            {"page": 2, "width": 612, "height": 792,
             "text": "the bollard inspection was signed on page two", "text_items": []},
        ]
    }
    cli = tmp_path / "lit"
    cli.write_text(f"#!{sys.executable}\nprint({json.dumps(payload)!r})\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("RAGSEARCH_LITEPARSE_CLI", str(cli))

    engine = _setup([folder, _claims(tmp_path)])
    hit = engine.search("bollard inspection", top_k=1, mode="keyword")[0]
    assert hit["citation"]["source_path"] == "scans/scan.pdf"
    assert hit["citation"]["source_kind"] == "document"
    assert hit["citation"]["page"] == 2
    assert hit["citation"]["parser_name"] == "liteparse"

    toolkit = engine.as_tools(include_sql=True)
    assert toolkit.call("query_table", {"sql": "SELECT count(*) AS n FROM claims"})["rows"] == [[2]]
    described = toolkit.call("describe_index")
    assert [(item["source"], item["kind"]) for item in described["sources"]] == [
        ("scans/scan.pdf", "document"),
        ("claims.csv", "table"),
    ]


def test_docx_header_text_searchable_inside_a_multi_source_index(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGSEARCH_LITEPARSE_CLI", "off")
    docx = pytest.importorskip("docx")
    folder = tmp_path / "letters"
    folder.mkdir()
    document = docx.Document()
    document.sections[0].header.paragraphs[0].text = "Zebrawood Mutual letterhead"
    document.add_paragraph("The claim was settled in full.")
    document.save(folder / "letter.docx")

    engine = _setup([folder, _claims(tmp_path)])
    hit = engine.search("Zebrawood", top_k=1, mode="keyword")[0]
    assert hit["citation"]["source_path"] == "letters/letter.docx"
    assert hit["citation"]["source_kind"] == "document"


def test_create_app_serves_a_multi_source_engine(tmp_path):
    pytest.importorskip("flask", reason="the web extra is not installed")
    folder = tmp_path / "contracts"
    folder.mkdir()
    (folder / "notes.txt").write_text("The harbour bollard was cracked.", encoding="utf-8")

    engine = _setup([folder, _claims(tmp_path)])
    client = engine.create_app().test_client()
    response = client.post("/query", json={"query": "bollard", "top_k": 1})
    assert response.status_code == 200
    assert "bollard" in json.dumps(response.get_json()).lower()
