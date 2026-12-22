# Configuration file for the Sphinx documentation builder.
#
# The site is Sphinx + MyST (Markdown guides) + the Read the Docs theme, the
# stack already declared in the docs dependency group in pyproject.toml.
# Deployment to GitHub Pages is described in .github/maintainer-docs-site.md
# (#111); the workflow file itself needs a maintainer to add it, because the
# automation that prepared this change cannot write .github/workflows/.

import importlib.util
import os
import re
import sys

sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../libs'))

project = 'ragsearch'
copyright = '2024-2026, Mrutunjay Kinagi'
author = 'Mrutunjay Kinagi'

# The version shown on the site is the package version, read from
# pyproject.toml so the two cannot drift (this used to say 0.1.0). Parsed as
# text because tomllib is not available on Python 3.10.
_pyproject = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pyproject.toml')
with open(_pyproject, encoding='utf-8') as _handle:
    _match = re.search(r'^version = "([^"]+)"', _handle.read(), re.MULTILINE)
release = _match.group(1) if _match else 'unknown'
version = release

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autodoc.typehints',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
]

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

templates_path = ['_templates']
# release-*.md are internal release documents, not part of the published docs.
# source/ is where the old CI docs job generated sphinx-apidoc output; the API
# reference is the curated api.rst now, so generated files are never picked up
# (they used to build as orphan pages outside the navigation).
exclude_patterns = ['_build', 'build', 'source', 'Thumbs.db', '.DS_Store', 'release-*.md']

# The API page imports ragsearch.setup and ragsearch.engine, which import the
# runtime stack (pandas, FAISS, provider SDKs). Mock only the packages that
# are not installed, so the docs build with just the docs dependency group
# (fast, and what the Pages workflow installs), while a full poetry install
# still renders the real signatures.
autodoc_mock_imports = []
for _candidate in (
    'anthropic', 'anyio', 'bs4', 'chromadb', 'cohere', 'docx', 'duckdb',
    'faiss', 'fastavro', 'flask', 'mcp', 'numpy', 'ollama', 'openai',
    'pandas', 'pypdf', 'sentence_transformers',
):
    try:
        _found = importlib.util.find_spec(_candidate) is not None
    except (ImportError, ValueError):
        _found = False
    if not _found:
        autodoc_mock_imports.append(_candidate)

# Give Markdown headings anchors (down to ###), so in-page links such as (#limits) resolve in the
# built site the same way they do on GitHub.
myst_heading_anchors = 3

html_theme = 'sphinx_rtd_theme'
html_title = 'ragsearch'
html_short_title = 'ragsearch'
# The GitHub Pages project site for this repository. Set now so canonical
# URLs are right from the first deploy; the site itself goes live when a
# maintainer enables Pages and adds the workflow (#111).
html_baseurl = 'https://mrutunjay-kinagi.github.io/ragsearch/'
html_theme_options = {
    'navigation_depth': 3,
    'collapse_navigation': True,
    'titles_only': False,
    'sticky_navigation': True,
    'prev_next_buttons_location': 'bottom',
}
html_show_sourcelink = False
# Copied as they are to the root of the built site: llms.txt is the docs index for LLM agents
# (https://llmstxt.org). It lives at the repository root so that it is found there too.
html_extra_path = ['../llms.txt']
