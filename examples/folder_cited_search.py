"""Cited search over a folder of documents, with no API key.

Run from the repository root after ``pip install ragsearch``:

    python examples/folder_cited_search.py
    python examples/folder_cited_search.py path/to/your/folder "your question"

With no arguments it writes three small sample documents to a temporary
folder and searches them. The engine is embedding-free
(``embedding_provider=None``): keyword (BM25) search and grep only, so
nothing is downloaded and nothing leaves your machine. Keyword search
matches whole words, so use words that appear in the documents.

To search by meaning, or to have an LLM write the answer with
``engine.answer(...)``, call ``setup()`` again on the same folder with an
embedding and LLM provider. See docs/quickstart.md and
docs/advanced-usage.md. The cited passages below are exactly what such an
answer would be grounded in.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from ragsearch import setup

SAMPLE_DOCS = {
    "policies/home-cover.md": (
        "# Home cover\n\n"
        "Water damage from a burst pipe is covered up to the policy limit. "
        "Report a burst pipe within 30 days and keep the plumber invoice.\n"
    ),
    "policies/auto-cover.md": (
        "# Auto cover\n\n"
        "Windshield damage from road debris is not covered unless glass "
        "coverage was bought. Rear-end collision damage is covered.\n"
    ),
    "guides/claims.md": (
        "# Filing a claim\n\n"
        "File a claim with the claim id, photos of the damage and any "
        "invoice. Most claims are decided within ten working days.\n"
    ),
}


def write_sample_folder(root: Path) -> Path:
    for relative, text in SAMPLE_DOCS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        folder = Path(argv[1])
        question = argv[2] if len(argv) > 2 else "burst pipe water damage"
        return run(folder, question)
    with tempfile.TemporaryDirectory(prefix="ragsearch-example-") as tmp:
        folder = write_sample_folder(Path(tmp))
        return run(folder, "burst pipe water damage")


def run(folder: Path, question: str) -> int:
    # No key, no model download, no cache directory: keyword and grep only.
    engine = setup(folder, llm_provider=None, embedding_provider=None)

    files = engine.ingestion_diagnostics.get("files", [])
    indexed = [f["source_path"] for f in files if f.get("status") == "success"]
    skipped = [f for f in files if f.get("status") != "success"]
    print(f"Indexed {len(indexed)} files: {', '.join(indexed)}")
    for item in skipped:
        print(f"Skipped {item.get('source_path')}: {item.get('failure_reason') or item.get('status')}")

    print(f"\nQuestion: {question}")
    results = engine.search(question, top_k=3)
    if not results:
        print("No keyword match. Try words that appear in the documents, "
              "or enable embeddings for search by meaning.")
        return 1

    # An extractive, cited answer: every claim below is a quoted passage
    # with the file it came from. With an LLM provider configured,
    # engine.answer(question) writes this prose for you from the same
    # cited sources.
    print("\nCited answer (extractive, no LLM):")
    for number, result in enumerate(results, start=1):
        citation = result["citation"]
        excerpt = " ".join(citation["excerpt"].split())
        print(f"[{number}] {excerpt}")
        print(f"    source: {citation['source_path']} "
              f"(record {citation.get('record_id', '?')}, "
              f"keyword score {round(result.get('keyword_score', 0), 3)})")

    toolkit = engine.as_tools()
    found = toolkit.call("grep", {"pattern": "burst pipe"})
    print(f"\ngrep 'burst pipe': {found['total_matches']} match(es) in "
          f"{found['records_matched']} record(s)")
    for match in found["matches"]:
        print(f"  record {match['record_id']}: {match['snippet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
