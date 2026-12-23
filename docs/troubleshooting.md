# Troubleshooting Guide

Common issues, diagnosis, and solutions.

## Empty Results

**Problem:** `engine.search(query)` returns empty list.

**Decision Tree:**

```
Empty results?
├─ Is the engine initialized?  
│  └─ Check: engine.indexing_diagnostics['embedded_records'] > 0
│     └─ If 0: No data was indexed. Check data_path and DataFrame content.
│
├─ Does the data have text columns?
│  └─ Check: 'text' or 'combined_text' in engine.index_data.columns
│     └─ If No: Ensure DataFrame has textual columns before setup.
│
└─ Is the query covered by the embedding model?
   └─ Try simpler keywords or try different queries.
   └─ Real embedding models work better than keyword-based dummy models.
```

**Solutions:**

1. Verify indexing:
```python
print(f"Indexed rows: {len(engine.index_data)}")
print(engine.index_data[["text"]].head())
print(engine.indexing_diagnostics)
```

2. Try a different query with basic keywords.

3. Use a better embedding model:
```python
from pathlib import Path

engine = setup(
    Path("data.csv"),
    llm_api_key="...",
    embedding_provider="sentence_transformers",  # Better than dummy
)
```

---

(citation-does-not-match-answer)=
## Citation Does Not Match Answer

**Problem:** Generated answer looks correct, but cited source seems wrong.

**Causes:**
1. Embedding model is weak (keyword-based, dummy) → retrieves false positives
2. Multiple similar records → top-k includes ambiguous matches
3. Query is ambiguous → embedding is not distinctive enough

**Why it happens:**
"Answer looks good" ≠ "Source is correct". LLMs can generate plausible text; source ranking is independent.

**Solutions:**

1. Use a stronger embedding model:
```python
# Production: Real semantic embeddings
from pathlib import Path

engine = setup(
    Path("data.csv"),
    llm_api_key="sk-...",
    embedding_provider="openai",
    embedding_model_name="text-embedding-3-small"
)
```

2. Lower `top_k` to reduce false positives:
```python
result = engine.answer(query, top_k=3)  # Instead of 5
```

3. Increase data quality and distinctiveness.

4. **Always verify sources manually** before trusting citations.

---

## Setup Failures

### "ModuleNotFoundError: No module named 'ragsearch'"

**Solution:**
```bash
# From repo root:
pip install -e .
# Or:
pip install /path/to/ragsearch
```

### "API key invalid" or provider not found

**Solution:**
```bash
# Check that required packages are installed:
pip install 'ragsearch[cohere]'  # For Cohere (the default provider; its SDK is an extra)
pip install openai           # For OpenAI
pip install sentence-transformers  # For local embeddings
pip install ollama           # For Ollama
```

### `ModelNotFoundError: Cohere embedding model '...' is not available`

The provider does not recognise the configured model name, or has retired it. The message names the parameter to change: `embedding_model_name` for embeddings, `llm_model_name` for chat. Pick a current model from [Cohere's model list](https://docs.cohere.com/docs/models):

```python
from pathlib import Path
from ragsearch import setup

engine = setup(
    Path("data.csv"),
    llm_api_key="your-cohere-key",
    embedding_model_name="embed-v4.0",
    llm_model_name="command-a-03-2025",
)
```

### Warning: `Embedding cache ... does not match the current embedding model (...). One-time re-embedding of N records; later runs reuse the rebuilt cache.`

This is expected, once, after you change `embedding_provider` or `embedding_model_name`, or after upgrading from ragsearch 0.1.5 or earlier. The cached vectors were produced by a different model (or one with a different vector dimension), so they are discarded and all N records are embedded again. The cause is in the message and in `engine.ingestion_diagnostics["indexing"]["cache_invalidated_reason"]`. Later runs reuse the new cache as usual.

### `EmbeddingProbeError: Could not determine the embedding dimension`

`setup()` embeds one probe text to learn the vector dimension before building the index. The message says which provider failed and why (for example an authentication or network error, or a custom model returning the wrong shape). Fix the cause and call `setup()` again. Earlier versions silently fell back to dimension 4096 here and failed later with `AssertionError: d == self.d`.

### `ValueError: embedding_provider '...' differs from llm_provider '...'`

The embedding and LLM providers differ and no `embedding_api_key` was given. `setup()` refuses to send one provider's API key to another. Pass the embedding provider's own key:

```python
from pathlib import Path
from ragsearch import setup

engine = setup(
    Path("data.csv"),
    llm_api_key="your-openai-key",
    llm_provider="openai",
    embedding_api_key="your-cohere-key",  # Cohere is the default embedding provider
)
```

### `MissingOptionalDependencyError: The Cohere provider needs the optional 'cohere' extra`

Cohere is still the default embedding and LLM provider, but its SDK is no
longer part of the base install. Install it with
`pip install 'ragsearch[cohere]'`, or pass another provider
(`embedding_provider` / `llm_provider`: `openai`, `ollama`, or
`sentence_transformers` for embeddings). The same shape of error for
`engine.run()` / `engine.serve()` / `engine.create_app()` means the web extra is missing: `pip install 'ragsearch[web]'`.

### `MissingOptionalDependencyError: ChromaDB mode needs the optional 'chromadb' extra`

ChromaDB is an optional extra since 0.2.0. Install it with `pip install 'ragsearch[chromadb]'`, or use the default FAISS backend.

### `NoDataFoundError: No data found in parsed input file: ....pdf. The PDF has no extractable text`

The PDF is a scan or photos of pages: it has pictures of text and no text layer, and the built-in parser does no OCR ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)). Install LiteParse so ragsearch OCRs it while indexing (`npm i -g @llamaindex/liteparse@2.15.0`, then check `lit` is on your `PATH`; `RAGSEARCH_LITEPARSE_CLI` can point at a specific `lit`, and `RAGSEARCH_LITEPARSE_CLI=off` disables it). Or run OCR on the file yourself and index the result:

```bash
ocrmypdf scan.pdf scan-ocr.pdf   # OCRmyPDF is a separate tool, not installed with ragsearch
```

A PDF in which only some pages are scans is indexed without them when LiteParse is absent. `setup()` then logs a warning such as `2 of 9 pages of report.pdf have no text and are not indexed (pages 4, 7)`. With LiteParse installed those pages are OCRed instead, and citations name the page.

### "No data found in the provided DataFrame"

**Solution:**
Ensure your CSV/Parquet file loads and has data:
```python
import pandas as pd
df = pd.read_csv("your_file.csv")
print(len(df), df.columns)
# Then pass to setup()
```

---

## Slow Performance

**Problem:** Indexing or search is slow.

**Solutions:**

1. Reduce input size for memory-constrained environments:
```python
from pathlib import Path

engine = setup(Path("data.csv"), llm_api_key="...")
```
    For very large files, pre-split source data and index in smaller chunks.

2. Use FAISS (default) instead of ChromaDB for faster in-memory search.

   If startup indexing is the slow part and the sources rarely change, pass
   `cache_dir=` to `setup()` (or `--cache-dir` to `ragsearch-mcp`): the built
   index is saved and reloaded over unchanged sources, skipping parsing and
   embedding (ADR-0017).

3. For large datasets (>10k rows), consider:
   - Sampling: Index a subset first
   - Pagination: Process in chunks
   - Faster embeddings: sentence-transformers over API-based

---

## Evaluation Gates Failing

**Problem:** `run_regression_gates()` returns `pass=False`.

**Debug:**
```python
summary = run_regression_gates(engine, cases, thresholds)
for result in summary['results']:
    if not result['passed']:
        print(f"Failed: {result['query']}")
        print(f"  Expected {result['expected_min_results']} results, got {result['observed_results']}")
        print(f"  Expected {result['expected_min_citations']} citations, got {result['observed_citations']}")
```

**Solutions:**
1. Lower thresholds in `EvaluationThresholds`
2. Improve data quality or embedding model
3. Adjust test cases to match data coverage

---

## Parser errors

Moved here from the README. For `ModelNotFoundError` see
[Setup Failures](#setup-failures) above.

- **`AssertionError: d == self.d`**: vector dimensions are normally inferred automatically. If this appears with a custom provider, check that your embed response contains consistent numeric vectors in `response.embeddings`.
- **`ValueError: Embedding response must contain an 'embeddings' attribute`**: your custom embedding model does not follow the embedding contract; return an object with an `embeddings` sequence.
- **Scanned PDF gives `NoDataFoundError` / DOCX content missing**: PDFs without a text layer yield no text with the built-in parser because it has no OCR ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83)). Install LiteParse (`npm i -g @llamaindex/liteparse@2.15.0`) and ragsearch OCRs scans and images itself, or run OCR first, for example `ocrmypdf scan.pdf scan-ocr.pdf`, and index the result. The error says so, and a PDF in which only some pages are scans logs a warning that names those pages. DOCX files are read whole by the built-in parser: paragraphs, tables, text boxes, headers, footers, footnotes and endnotes; comments and shape text stored without a text box body (for example SmartArt) are not read. DOCX through LiteParse needs LibreOffice installed; without it `setup()` falls back to the built-in DOCX parser.

| Error | Typical cause | Resolution |
| --- | --- | --- |
| `ParserUnavailableError: Cannot parse PDF files: the 'pypdf' package is not installed` (or `python-docx`, `beautifulsoup4`) | Incomplete installation: these are ragsearch dependencies | Run the `pip install ...` command from the message, or reinstall ragsearch |
| `ParserUnavailableError: LiteParse CLI not found` | No `lit` on `PATH`, `RAGSEARCH_LITEPARSE_CLI` points at a path that does not exist, or it is set to `off` | Install with `npm i -g @llamaindex/liteparse@2.15.0`, fix or unset the variable, or rely on the built-in parser for PDF/DOCX (images and `.doc` need LiteParse). ragsearch never downloads it |
| `ParseTimeoutError` | Large or complex document exceeded the parse timeout | In the default `setup()` flow, a timeout may be recovered automatically by the fallback parser for supported types; otherwise retry with a smaller file and inspect parser logs |
| `ParseCorruptError` | Corrupt file or invalid parser output payload | In the default `setup()` flow, corruption may be recovered automatically by the fallback parser for supported types; if both parsers fail, the primary LiteParse error is raised |
| `UnsupportedFileTypeError` | Extension not supported by the active parser backend; images and `.doc` need LiteParse | Convert to a supported format (`.txt/.md/.html/.htm/.pdf/.docx`), or install LiteParse for images and `.doc` |
| `NoDataFoundError` | File parsed but content was empty or whitespace only | Verify the source file contains readable text |

### Performance notes

- Structured files (CSV, JSON, Parquet) are typically fastest because they bypass parser dispatch.
- Unstructured parsing performance depends on document size and parser backend.
- Very large PDF and DOCX files can hit parser timeouts; split them where possible.
- Empty or whitespace-only parsed documents are dropped before indexing.

---

## Known Limitations

1. **Keyword embeddings** (demo model) are brittle; use real embeddings in production
2. **Source accuracy** depends on embedding model; always verify manually
3. **Benchmark artifacts** in `.benchmarks/` are produced by the benchmark runner scripts, not by search calls
4. **ChromaDB mode:** the named collection is replaced with a fresh index of `data_path` on every `setup()` call, so it cannot be used to accumulate records across files or to query a collection built outside ragsearch; a `setup()` that fails while indexing leaves the new collection empty or partly indexed
5. **Structured numeric aggregation:** numeric columns in CSV/JSON/Parquet are included as `column: value` pairs in the indexed text ([#78](https://github.com/mrutunjay-kinagi/ragsearch/issues/78)); `search()` and `answer()` still cannot filter, count or aggregate reliably. An agent can: `engine.as_tools(include_sql=True)` gives it a read-only SQL tool over the table ([guide](./agent-tools.md)). An `aggregate` strategy inside `answer()` itself is still planned ([ADR-0009](./adr/ADR-0009-structured-aggregation-readonly-sql.md))
6. **Parsing gaps (built-in parser):** DOCX paragraphs, tables, text boxes, headers, footers, footnotes and endnotes are read; DOCX comments and shape text stored without a text box body (for example SmartArt) are not. Scanned PDFs (no text layer) yield no text with the built-in parser, since it has no OCR; the error and a warning for partly scanned files say so, and installing LiteParse closes the OCR gap ([#83](https://github.com/mrutunjay-kinagi/ragsearch/issues/83), [#102](https://github.com/mrutunjay-kinagi/ragsearch/issues/102))

---

**See also:** [API Reference](./reference-api-cheat-sheet.md) | [Quickstart Guide](./quickstart.md) | [Benchmark Interpretation](./benchmark-interpretation.md)
