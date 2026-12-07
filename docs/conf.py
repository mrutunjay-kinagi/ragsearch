# Configuration file for the Sphinx documentation builder.

import os
import sys

sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../libs'))

project = 'ragsearch'
copyright = '2024, ragsearch'
author = 'Mrutunjay Kinagi'
release = '0.1.0'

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
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'release-*.md']

# Give Markdown headings anchors (down to ###), so in-page links such as (#limits) resolve in the
# built site the same way they do on GitHub.
myst_heading_anchors = 3

html_theme = 'sphinx_rtd_theme'
# Copied as they are to the root of the built site: llms.txt is the docs index for LLM agents
# (https://llmstxt.org). It lives at the repository root so that it is found there too.
html_extra_path = ['../llms.txt']