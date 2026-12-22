# Maintainer steps: deploy the docs site (#111)

Status, 22 Dec 2026: done. The workflow and Pages setting are in place and
the site is live at https://mrutunjay-kinagi.github.io/ragsearch/ since the
0.4.0 release merge to `master`, with `llms.txt` served at the site root.
The public links were pointed at it in the post-release housekeeping pull
request (README, `llms.txt`, `pyproject.toml` documentation URL, which
reaches PyPI at the next release). One click remains: set the repository
About website field to https://mrutunjay-kinagi.github.io/ragsearch/ .
The steps below are kept as the record of how it was set up.

The docs site is ready to build and deploy. Two things cannot be done by the
automation that prepared it: it cannot write files under `.github/workflows/`
(the GitHub App has no workflows permission) and it cannot change repository
settings. Both are maintainer clicks, listed below in order. Nothing here is
applied automatically.

## The choice: GitHub Pages, built by Actions, deployed from `master`

- The site already exists as Sphinx + MyST + the Read the Docs theme
  (`docs/conf.py`, `docs/index.rst`, Markdown guides), with the dependencies
  declared in the docs group in `pyproject.toml`. No stack change was needed.
- GitHub Pages needs no new account and no third party, and the URL is
  deterministic: <https://mrutunjay-kinagi.github.io/ragsearch/>.
  `llms.txt` is already copied to the root of the built site, so it will be
  served at <https://mrutunjay-kinagi.github.io/ragsearch/llms.txt>.
- The workflow below deploys on pushes to `master` (the release branch, so
  the site always matches the released package, the same rule `llms.txt`
  follows) and on manual dispatch. It deliberately does not deploy from
  `develop`: unreleased guides would describe features PyPI users do not
  have yet. A `develop` preview would need a second site or a subpath
  deployment; add it only if it earns its keep.
- Read the Docs was the alternative. It would give versioned docs (stable
  and latest) and could go live from `develop` immediately, at the cost of
  an external account linked to the repository and a project name whose
  availability is not confirmed (`ragsearch.readthedocs.io`). For an alpha
  library with one released line, Pages is the lighter path. Revisit Read
  the Docs when versioned docs matter, for example at 1.0.
- The build installs only the three docs packages, not the runtime stack:
  `docs/conf.py` mocks heavy imports that are not installed, so the API
  page renders without pandas, FAISS or provider SDKs. The build runs with
  `-W`, so a warning fails the deploy instead of shipping a broken page.

## Step 1: add the workflow file (on `develop`)

Create `.github/workflows/docs.yml` with exactly this content. In the GitHub
UI: open the `develop` branch, Add file, Create new file, name it
`.github/workflows/docs.yml`, paste, and commit (directly to `develop` or
via a small pull request). It reaches `master` with the next release merge,
which is also the first deploy. Note that a manually dispatched run only
works once the file is on the default branch (`master`).

```yaml
name: Docs site

# Builds the Sphinx site and deploys it to GitHub Pages (#111).
# Deploys from master only, so the site matches the released package;
# develop guides describe unreleased work and are not published.
# Pages must be enabled with source "GitHub Actions" in Settings, Pages.

on:
  push:
    branches: [master]
    paths:
      - "docs/**"
      - "llms.txt"
      - "libs/ragsearch/**"
      - "pyproject.toml"
      - ".github/workflows/docs.yml"
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    name: Build docs site
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - uses: actions/configure-pages@v6
      # Only the docs dependency group from pyproject.toml; keep the pins in
      # sync with it. docs/conf.py mocks runtime imports that are absent,
      # so the API page builds without the full install.
      - name: Install docs dependencies
        run: pip install "sphinx==7.4.7" "sphinx-rtd-theme==3.0.2" "myst-parser==2.0.0"
      - name: Build the site (warnings fail the build)
        run: |
          sphinx-build -b html -W --keep-going docs/ docs/build
          touch docs/build/.nojekyll
      - uses: actions/upload-pages-artifact@v5
        with:
          path: docs/build

  deploy:
    name: Deploy to GitHub Pages
    needs: build
    runs-on: ubuntu-latest
    permissions:
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - name: Deploy to GitHub Pages
        id: deployment
        uses: actions/deploy-pages@v5
```

## Step 2: enable GitHub Pages

Repository Settings, Pages, Build and deployment, Source: select
**GitHub Actions**. There is no branch to pick; the workflow above is the
source. Do this any time before the first deploy run.

## Step 3: first deploy and check

The push to `master` that carries this workflow (the next release merge)
triggers the first deploy. To deploy without waiting for a docs change
after that, use Actions, Docs site, Run workflow, branch `master`.

Then check:

- <https://mrutunjay-kinagi.github.io/ragsearch/> loads, the sidebar shows
  Getting started, Guides, Reference and Architecture decisions, and search
  finds a term from a guide.
- <https://mrutunjay-kinagi.github.io/ragsearch/api.html> shows `setup()`
  and `RagSearchEngine`.
- <https://mrutunjay-kinagi.github.io/ragsearch/llms.txt> serves `llms.txt`.
- Settings, Environments, `github-pages`: deployment branches limited to
  `master` (the default for the default branch; confirm it).

## Step 4: point the public links at the site (done, except the About website field)

Only once the URL above loads, in one small pull request to `develop`:

- `pyproject.toml`: change the `documentation` URL to
  `https://mrutunjay-kinagi.github.io/ragsearch/`. This takes effect on
  PyPI at the next release. Until the site is live, keep the current
  `docs/` folder URL: a raw folder beats a dead link.
- `README.md`: add as the first line under Documentation:
  `- [Documentation site](https://mrutunjay-kinagi.github.io/ragsearch/): every guide below, with search.`
- Repository About gear icon: set the website field to the same URL.
- `llms.txt`: optionally add the site as a Docs link, and add the URL to
  `EXTERNAL_LINKS` in `libs/tests/test_llms_txt.py` in the same change.
- Delete this file, or keep it as the record with the steps ticked off.

## Optional tidy-up, same workflow-editing session

The CI docs job and the publish workflow still run
`sphinx-apidoc -o docs/source libs/ragsearch` before building. That output
is no longer used (the API page is the curated `docs/api.rst`, and
`docs/conf.py` excludes `docs/source/`), so both builds still pass. When
editing workflows anyway, drop the apidoc line from
`.github/workflows/ci.yml` and `.github/workflows/python-publish.yml` and
add `-W --keep-going` to their `sphinx-build` commands so CI catches docs
warnings before merge.
