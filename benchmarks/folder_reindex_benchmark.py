"""
Folder re-index benchmark: full re-index versus incremental re-index.

Generates a folder of documents, then measures (embedding-free, so no key
and no model download) a full re-index against incremental runs with no
changes, one changed file and ten changed files, using
ragsearch.folder_reindex. It is not part of the test suite; timings depend
on the machine, so read the ratios, not the milliseconds.

    python benchmarks/folder_reindex_benchmark.py
    python benchmarks/folder_reindex_benchmark.py --docs 200 --words 600 --format pdf
    python benchmarks/folder_reindex_benchmark.py --json results.json

Text files parse almost for free, so hashing every file plus rebuilding the
in-memory keyword index dominate and the incremental win is small. PDFs cost
real parse time, which is what incremental re-indexing avoids. With an
embedding provider the avoided cost also includes embedding requests for
unchanged records, which this offline benchmark does not measure.
"""

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "libs"))

from ragsearch.folder_reindex import reindex_folder  # noqa: E402

WORDS = (
    "harbour bollard invoice payment garden roses contract mooring pier "
    "inspection repair notice clause tenant landlord deposit survey "
    "maintenance schedule budget report meeting minutes action owner"
).split()
FREE = {"llm_provider": None, "embedding_provider": None}


def document_text(rng: random.Random, index: int, words: int, revision: int = 0) -> str:
    body = " ".join(rng.choice(WORDS) for _ in range(words))
    return f"Document {index} revision {revision}. {body}"


def write_pdf(path: Path, text: str) -> None:
    """Write a minimal one-page PDF holding ``text`` (no extra dependencies)."""
    lines = [text[i:i + 90] for i in range(0, len(text), 90)][:45]
    ops = "BT /F1 10 Tf 12 TL 40 800 Td " + " ".join(
        f"({line.replace(chr(92), chr(92) * 2).replace('(', chr(92) + '(').replace(')', chr(92) + ')')}) Tj T*"
        for line in lines
    ) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(ops.encode('latin-1'))} >>\nstream\n{ops}\nendstream",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
        "/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode("latin-1")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode("latin-1")
    path.write_bytes(bytes(out))


def write_document(root: Path, index: int, text: str, fmt: str) -> Path:
    path = root / f"doc-{index:04d}.{fmt}"
    if fmt == "pdf":
        write_pdf(path, text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def median_ms(samples) -> float:
    return round(statistics.median(samples) * 1000.0, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--docs", type=int, default=200)
    parser.add_argument("--words", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--format", choices=("txt", "pdf"), default="txt")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    rng = random.Random(20261222)
    texts = [document_text(rng, index, args.words) for index in range(args.docs)]
    results = {}

    with tempfile.TemporaryDirectory(prefix="ragsearch-reindex-bench-") as tmp:
        root = Path(tmp) / "docs"
        root.mkdir()
        for index, text in enumerate(texts):
            write_document(root, index, text, args.format)

        # Warm up imports and caches, then time each scenario.
        current = reindex_folder(root, **FREE)

        full_times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            current = reindex_folder(root, **FREE)
            full_times.append(time.perf_counter() - started)
        results["full"] = {
            "median_ms": median_ms(full_times),
            "parsed_files": len(current.diagnostics["parsed_files"]),
            "reused_files": len(current.diagnostics["reused_files"]),
        }

        for name, changed_count in (("incremental_no_change", 0),
                                    ("incremental_1_changed", 1),
                                    ("incremental_10_changed", 10)):
            times = []
            for repeat in range(args.repeats):
                for index in range(changed_count):
                    write_document(
                        root, index,
                        document_text(random.Random(1000 + repeat), index, args.words, repeat + 1),
                        args.format,
                    )
                started = time.perf_counter()
                current = reindex_folder(
                    root, current.manifest, previous_engine=current.engine, **FREE
                )
                times.append(time.perf_counter() - started)
            results[name] = {
                "median_ms": median_ms(times),
                "parsed_files": len(current.diagnostics["parsed_files"]),
                "reused_files": len(current.diagnostics["reused_files"]),
                "scan_ms": current.diagnostics["timings_ms"]["scan"],
                "parse_ms": current.diagnostics["timings_ms"]["parse"],
                "build_ms": current.diagnostics["timings_ms"]["build"],
            }

    full_ms = results["full"]["median_ms"]
    print(f"{args.docs} {args.format} documents, about {args.words} words each, "
          f"embedding-free, median of {args.repeats}")
    for name, row in results.items():
        speedup = f"{full_ms / row['median_ms']:.2f}x" if row["median_ms"] else "n/a"
        print(f"{name:26s} {row['median_ms']:9.1f} ms  speedup {speedup:>6s}  "
              f"parsed {row['parsed_files']:3d}  reused {row['reused_files']:3d}")
    if args.json:
        args.json.write_text(
            json.dumps({"docs": args.docs, "words": args.words, "format": args.format,
                        "repeats": args.repeats, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
