# ADR-0016: A folder of documents as one index

- Status: accepted and implemented (2026-12-21), for 0.4.0. Proposed 2026-12-08 in PR #178; this record landed with the implementation, so that PR is superseded.
- Date: 2026-12-08
- Related issues: none filed yet. Related records: ADR-0002 (parsing), ADR-0011 (agent toolkit), ADR-0013 (hybrid search), ADR-0015 (ChromaDB removal, itself superseded by the #76 fix, so folder indexes work on both backends).

## Context

One engine covers one file. `setup(data_path)` takes a single path, and a path to a directory fails. The question people bring is rarely about one file: it is "search our contracts folder" or "answer from these forty PDFs". Today that needs one engine per file and code to pick between them.

Most of what a folder needs is already there for documents:

- Every indexed passage carries `source_path`, and search results and tool results report it as `source`.
- The embedding cache keys a record by `source_path`, parser, record and chunk, so records from different files cannot collide, and an unchanged file is not embedded again.
- Keyword search, hybrid search, `grep` and `get_record` work on the indexed passages and do not care how many files they came from.

Tables are different. Each table has its own columns, and `describe_index`, the SQL tool and the numeric-column handling all assume one schema. Two tables in one index would need a design of their own.

## Decision

1. **`setup()` accepts a directory or a list of paths, for documents.** `setup("contracts/")` and `setup(["a.pdf", "b.docx"])` build one engine whose passages come from all the files. A single path keeps working exactly as now.
2. **Documents only in 0.4.0.** PDF, DOCX, HTML, Markdown and text. A CSV, JSON or Parquet file in the folder is skipped and reported; a list that names one raises an error that says to index a table on its own. Several tables, and tables with documents, are a later design (a set of engines behind one toolkit) and are not blocked by this one.
3. **A directory is read recursively, with a filter.** `include` and `exclude` take glob patterns (`include=["**/*.pdf"]`). Hidden files and directories are skipped. Files are ordered by path, so the same folder gives the same record ids.
4. **One bad file does not stop the rest.** A file that fails to parse, is empty or is a scan with no text is skipped. `engine.ingestion_diagnostics` lists every file with its status, parser, passage count and the reason when skipped. `setup()` raises only when no file gave any text, or with `on_error="raise"`.
5. **Results say which file.** `source` is already in every result. The path shown is relative to the folder, so two files with the same name in different subfolders can be told apart; `full_source_paths=True` still gives the full path.
6. **The agent can see and narrow the set of files.**
   - `describe_index` lists the files with their passage counts (the first N, then a count of the rest).
   - `search` and `grep` take an optional `source` argument: a file's path, or a glob. Without it, all files are searched.
   - `get_record` is unchanged; record ids are positions in the whole index.
7. **The cache is one manifest for the folder**, named after the folder. Adding a file embeds only that file; removing one drops its records; an unchanged file costs nothing.
8. **A limit before spending.** `setup()` estimates the tokens to embed before the first request and raises above `max_embedding_tokens` when that is set. A folder is the first input where a user can spend far more than they meant to.

## What this does not do

- No file watching, and no adding a file to a running engine. Changing the folder means calling `setup()` again, which is cheap because of the cache.
- No per-file access control. An agent that can search the engine can read every file in it.
- No OCR. Scanned files are skipped and reported (see #83).
- Ranking is not changed for many files: a long document has more passages and so more chances to match. Whether results should be spread across files is left open below.

## Open questions

1. **Should `search` limit how many results come from one file?** With forty documents, the top five can all come from one. A `max_per_source` option is easy; whether it should be on by default needs measuring on a multi-document dataset.
2. **Record ids change when a file is added or removed**, because they are positions. That is already true when rows change in one file. A stable id (file plus position in the file) would fix citations that outlive a re-index; it is a larger change and may belong in its own record.
3. **How large a folder is in scope?** The index is in memory. A first target of a few thousand files and a few hundred thousand passages should be stated and tested rather than left implied.
4. **Should a folder of only tables with the same columns be read as one table?** It is a common shape (monthly exports). It is left out here to keep the first version small.

## Consequences

Positive:

- The most common real request works with one call, and the agent tools, the MCP server and the evaluation report all get it without their own changes beyond the `source` argument.
- Skipped files are reported, so a folder with a few bad files gives a usable index and an honest list.

Trade-offs:

- `setup()` gets several new options (`include`, `exclude`, `on_error`, `max_embedding_tokens`).
- "Documents only" will surprise someone with a mixed folder; the skip report has to be easy to see.
- Memory use grows with the folder, and there is still no persistent index.

## Implementation notes (2026-12-21)

- Cache keys count records within their source file rather than across the whole index, so adding a file that sorts before the others does not shift their keys and re-embed them. The manifest is named after the folder; two folders with the same name share a manifest name, and the content hash in each entry keeps that correct, at worst re-embedding.
- Removing a file drops its records from the index. Its manifest entries are left in place, unused, so re-adding the same file later is free.
- `max_embedding_tokens` estimates from the source text before chunking, so chunk overlap can embed a little more than the estimate. It is a guard against indexing far more than intended, not an exact budget.
- The agent tools report a folder file by its folder-relative path. An absolute path still collapses to the file name unless `full_source_paths=True`, so a list of absolute paths with duplicate names needs that option to tell them apart in tool results; `engine.search()` citations always carry the path as given.
- Open question 1 (limit results per file) is not implemented and not measured yet; ranking is unchanged. Open question 2 (stable record ids) is unchanged. Open question 3: the stated range is a few thousand files and a few hundred thousand passages, in memory; no hard limit is enforced beyond `max_embedding_tokens` when set. Open question 4 (a folder of same-schema tables as one table) remains out of scope.
- The retrieval measurement on a public multi-document dataset from the verification list below has not been run; the behaviour is covered by offline tests with a fake embedding model (`libs/tests/test_folder_index.py`).

## Verification planned

- A folder of mixed document types indexes into one engine; every result names its file; two files with the same name in different subfolders are distinct.
- A folder with one corrupt file, one empty file and one scan indexes the rest and reports the three.
- `source` narrows `search` and `grep`; an unknown `source` is a structured error that lists close matches.
- Adding a file re-embeds only that file (counted embedding requests).
- A retrieval measurement on a public multi-document dataset, published with the change, including the first open question.
