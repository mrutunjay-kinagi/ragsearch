# Contributing to ragsearch

Thanks for helping. ragsearch is alpha software with one maintainer, so small,
well-tested changes land fastest. Bug reports and documentation fixes are as
welcome as features.

## Before you start

- Search [existing issues](https://github.com/mrutunjay-kinagi/ragsearch/issues)
  first. For anything beyond a small fix, open an issue and agree the approach
  before writing code, so you do not build something that will not be merged.
- Check [ROADMAP.md](./ROADMAP.md) and the known limitations in
  [docs/troubleshooting.md](./docs/troubleshooting.md#known-limitations).
  Some gaps are already tracked there.
- Security problems do not go in public issues. See [SECURITY.md](./SECURITY.md).

## Development setup

You need Python 3.10 or newer and [Poetry](https://python-poetry.org/).
CI pins Poetry 1.8.3, the version that generated `poetry.lock`; use it if you
can (`pipx install "poetry==1.8.3"`).

```bash
git clone https://github.com/mrutunjay-kinagi/ragsearch.git
cd ragsearch
poetry env use python3.12   # any supported interpreter, 3.10 to 3.14
poetry install
poetry run pytest -rsx
```

If Poetry picks an older interpreter ("Current Python version ... is not
allowed by the project"), point it at a supported one with `poetry env use`
as above.

Optional extras have their own test paths, skipped unless installed:

```bash
poetry install --extras chromadb     # ChromaDB backend tests (#76)
poetry install --extras "mcp sql"    # MCP server and read-only SQL tool tests
poetry install --extras "web cohere" # web interface and Cohere provider tests
```

No test calls a real provider API and no API key is needed to run the suite:
tests use deterministic offline fakes. Keep it that way. A test that needs a
key or the network will not run in CI.

To build the documentation site:

```bash
poetry run sphinx-build -b html -W --keep-going docs/ docs/build
```

Warnings fail that command, the same gate the deploy workflow uses. The API
page (`docs/api.rst`) is generated from docstrings, and `docs/conf.py` mocks
runtime imports that are not installed, so the site also builds with only
the docs dependency group. Deployment to GitHub Pages is described in
`.github/maintainer-docs-site.md`.

## Making a change

- Branch from `develop` and open your pull request against `develop`, not
  `master`. `master` only receives release merges.
- Keep the change small and focused: one issue, one pull request. Link the
  issue in the description and say how you tested the change.
- Add or update tests for behaviour you change. Tests live in `libs/tests/`
  and mirror the module they cover.
- Add a [CHANGELOG.md](./CHANGELOG.md) entry under **Unreleased** in the same
  pull request, in the style of the existing entries. Do not bump the version;
  that happens at release time.
- Update the docs in the same pull request when behaviour changes. Two
  conventions are enforced by tests: `docs/quickstart.md` contains exactly one
  Python block, which is executed offline as written, and every guide in
  `docs/` must be listed in `llms.txt`. If you add a guide, add it to both
  `llms.txt` and `docs/INDEX.md`.
- Architecture-level changes (a new backend, a public API change, a new
  dependency) need an ADR in `docs/adr/` or a discussion in the issue first.
  New runtime dependencies need a justification: the base install is already
  heavy, so prefer an optional extra.
- Breaking changes need a migration note in the pull request and the changelog.

## The embedding identity is a cache compatibility contract

Cached embeddings are reused only while the identity recorded in the user's
manifest matches the current engine's. That identity is built by
`describe_embedding_model()` from the adapter class name and its
`model_name`/`model` attribute, for example `CohereEmbeddingAdapter:embed-v4.0`
(#95, #97; ADR-0006 amendment 2). Renaming an adapter class, renaming its
model attribute, changing the identity format or changing a provider's
default model therefore invalidates every user's cache and makes them
re-embed once, at embedding API cost. Never ship such a change as a quiet
refactor: it needs a CHANGELOG entry under "Changed" saying a one-time
re-embed will happen. The built-in identities are pinned in
`libs/tests/test_embedding_cache_identity.py`; if a pin fails, that is the
signal to write the changelog entry, not to update the pin silently. The
same applies to the persistent index cache fingerprint shape (ADR-0017):
adding a key unconditionally makes every existing entry miss once.

## Code style

There is no formatter or linter gate in CI yet (pylint is a dev dependency but
is not enforced), so match the code around you:

- Type hints on public functions, dataclasses and Protocols where the existing
  code uses them. The public API is deliberately tiny (`setup`,
  `RagSearchEngine`); do not widen it casually.
- Comments explain why, not what. Several modules carry comments recording
  why a dependency floor or a workaround exists; preserve that context when
  you touch those lines.
- Errors a user or an agent can act on should say what to do next, following
  the existing error types in `libs/ragsearch/errors.py`.
- Do not reformat files you are not otherwise changing; it buries the real
  diff.

## Pull request expectations

The template asks for a summary, the linked issue, a test plan and a checklist.
CI must be green: tests on Python 3.10 to 3.14, the chromadb, mcp and sql
extra jobs, the docs build, and a clean wheel install that runs the offline
quickstart. Review is by the maintainer, so expect questions about scope and
about whether a simpler change would do.

By contributing you agree that your contribution is licensed under the MIT
License (see [LICENSE](./LICENSE)) and that you will follow the
[Code of Conduct](./CODE_OF_CONDUCT.md).
