# Maintainer metadata checklist

Exact replacement text for the repository and package metadata, from the
21 Dec 2026 CTO audit. Nothing here is applied automatically: the GitHub
settings changes need a maintainer with admin access, and the PyPI changes
take effect on the next release. Tick items off as they are done, then delete
this file or keep it as the record.

## GitHub repository description

Done 22 Dec 2026. The description (previously 0.1-era text advertising
ChromaDB as the headline feature) was replaced with exactly:

```text
Search tools for LLM agents over your own CSVs and documents: agent toolkit, MCP server, cited RAG answers, built-in evaluation.
```

That matches the PyPI summary in `pyproject.toml` word for word, so every
surface tells the same story. Set it in Settings, or the gear icon next to
"About" on the repository home page.

Still to do there: set the website field to the live documentation site,
exactly:

```text
https://mrutunjay-kinagi.github.io/ragsearch/
```

## GitHub topics

Not done as of 22 Dec 2026: the live topics still read `ai, augument,
citations, embeddings, faiss, genai, generative-ai, generator, llms, mcp,
mcp-server, mcp-tools, open-table-format, opensource, rag, ragsearch,
retrieval, retrieval-augmented-generation`. Replace them with exactly
these ten:

```text
rag, retrieval-augmented-generation, llm, agents, tool-use, mcp, embeddings, faiss, citations, python
```

Drop `ai`, `genai`, `generative-ai`, `opensource` and `vector-database`:
too generic to help discovery.

## Repository settings that go with the trust pack

- [x] Enable private vulnerability reporting (done 22 Dec 2026) (Settings, Code security and
      analysis). `SECURITY.md` already tells reporters to use it; the route
      must exist before that file is published.
- [x] Replace the enforcement-contact placeholder in `CODE_OF_CONDUCT.md`
      with a real, checked contact address (done 22 Dec 2026).
- [ ] Confirm issues are open to the public with the new templates (#115),
      and that the `bug` and `enhancement` labels the templates apply exist.
- [ ] Add `good first issue` and `help wanted` labels, label a few starter
      tasks, and create a milestone for the next release.
- [ ] Close or convert stale issue #9.
- [ ] Set up Trusted Publishing for PyPI (#110) and delete the long-lived
      API token secrets.

## PyPI and pyproject.toml

- Keywords: `agent-tools`, `hybrid-search` and `bm25` were added in
  `pyproject.toml` alongside the existing set. They describe shipped
  features (the agent toolkit, hybrid search modes, the BM25 keyword index)
  and take effect on the next release. No version bump was made for this.
- Do not add the `Typing :: Typed` classifier or a `py.typed` marker until a
  mypy or pyright gate passes in CI. The code is substantially annotated,
  but the claim must wait for the gate.
- Keep `Development Status :: 3 - Alpha` until the 1.0 API freeze. Honesty
  is a feature here.
- Documentation URL: changed in `pyproject.toml` to the live site
  (https://mrutunjay-kinagi.github.io/ragsearch/) after the 0.4.0 deploy,
  with an MCP Registry project URL alongside it. Both take effect on PyPI
  at the next release; the 0.4.0 PyPI page still shows the old docs-folder
  URL, because published metadata is frozen.
- Author email: decided 22 Dec 2026 to keep the public author email in
  `pyproject.toml` authors. No change.
