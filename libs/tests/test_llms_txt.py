"""
Checks for llms.txt, the documentation index for LLM agents (#153, https://llmstxt.org).

The file must keep the llmstxt.org structure, every link into this repository must point to a
file that exists, every published guide and ADR must be listed, and the Sphinx configuration must
copy the file to the root of the built site. Nothing here uses the network.
"""

import re
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LLMS_TXT = REPO_ROOT / "llms.txt"
DOCS = REPO_ROOT / "docs"

# Links into this repository: the raw Markdown an agent should read.
RAW_PREFIX = "https://raw.githubusercontent.com/mrutunjay-kinagi/ragsearch/master/"
# Links that are not files of this repository. Add to this list deliberately.
EXTERNAL_LINKS = {
    "https://github.com/mrutunjay-kinagi/ragsearch/issues",
    "https://pypi.org/project/ragsearch/",
    "https://mrutunjay-kinagi.github.io/ragsearch/",
    "https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch",
}
MAX_BYTES = 10_000

_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_LIST_ITEM = re.compile(r"^- \[[^\]]+\]\([^)\s]+\): \S.*$")


def _text():
    return LLMS_TXT.read_text(encoding="utf-8")


def _links():
    return [url for _, url in _LINK.findall(_text())]


def _repo_paths():
    return [url[len(RAW_PREFIX):] for url in _links() if url.startswith(RAW_PREFIX)]


def test_llms_txt_has_the_llmstxt_org_structure():
    lines = _text().splitlines()

    assert lines[0] == "# ragsearch"
    assert [line for line in lines if line.startswith("# ")] == ["# ragsearch"]  # exactly one H1
    assert lines[1] == "" and lines[2].startswith("> ")  # the summary blockquote follows the title
    sections = [line[3:] for line in lines if line.startswith("## ")]
    assert sections[0] == "Docs" and sections[-1] == "Optional" and len(sections) == len(set(sections))
    first_section = lines.index("## Docs")
    assert not any(line.startswith("- ") for line in lines[:first_section])
    for line in lines[first_section:]:
        if line and not line.startswith("## "):
            assert _LIST_ITEM.match(line), f"not a '- [name](url): description' line: {line!r}"


def test_llms_txt_is_an_index_not_a_dump():
    assert LLMS_TXT.stat().st_size <= MAX_BYTES
    assert "```" not in _text()


def test_every_link_into_the_repository_points_to_an_existing_file():
    paths = _repo_paths()

    assert len(paths) >= 10
    assert len(paths) == len(set(paths)), "a file is linked twice"
    for path in paths:
        target = REPO_ROOT / path
        assert target.is_file(), f"llms.txt links to {path}, which is not in the repository"
        assert REPO_ROOT in target.resolve().parents


def test_every_other_link_is_a_known_external_page():
    others = {url for url in _links() if not url.startswith(RAW_PREFIX)}

    assert others <= EXTERNAL_LINKS, f"unexpected links: {sorted(others - EXTERNAL_LINKS)}"


def test_every_published_guide_and_adr_is_listed():
    # release-*.md are internal release documents; docs/conf.py leaves them out of the site too.
    guides = {f"docs/{path.name}" for path in DOCS.glob("*.md") if not path.name.startswith("release-")}
    adrs = {f"docs/adr/{path.name}" for path in (DOCS / "adr").glob("*.md")}

    missing = (guides | adrs | {"README.md", "CHANGELOG.md"}) - set(_repo_paths())

    assert not missing, f"add these to llms.txt: {sorted(missing)}"


def test_sphinx_copies_llms_txt_to_the_root_of_the_built_site(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # conf.py adds to sys.path; keep that out of other tests
    config = runpy.run_path(str(DOCS / "conf.py"))

    extra = [(DOCS / entry).resolve() for entry in config["html_extra_path"]]

    assert LLMS_TXT.resolve() in extra
