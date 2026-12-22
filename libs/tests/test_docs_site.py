"""
Checks for the documentation site configuration (#111).

The site is Sphinx + MyST + the Read the Docs theme, deployed to GitHub Pages
by a workflow a maintainer adds from .github/maintainer-docs-site.md. These
checks keep the pieces that must agree from drifting: the site version and
the package version, the navigation and the guides on disk, and the workflow
pins and the docs dependency group. Nothing here uses the network or imports
Sphinx.
"""

import re
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = REPO_ROOT / "docs"
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
MAINTAINER = (REPO_ROOT / ".github" / "maintainer-docs-site.md").read_text(encoding="utf-8")


def _config(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # conf.py adds to sys.path
    return runpy.run_path(str(DOCS / "conf.py"))


def test_site_version_is_the_package_version(monkeypatch):
    package_version = re.search(r'^version = "([^"]+)"', PYPROJECT, re.MULTILINE).group(1)

    assert _config(monkeypatch)["release"] == package_version


def test_site_base_url_is_the_github_pages_project_site(monkeypatch):
    config = _config(monkeypatch)

    assert config["html_baseurl"] == "https://mrutunjay-kinagi.github.io/ragsearch/"
    assert config["html_theme"] == "sphinx_rtd_theme"


def test_generated_apidoc_output_is_excluded(monkeypatch):
    # The old CI docs job generates docs/source/; the API page is api.rst.
    assert "source" in _config(monkeypatch)["exclude_patterns"]


def test_navigation_covers_every_guide_and_the_api_page():
    index = (DOCS / "index.rst").read_text(encoding="utf-8")
    guides = {
        path.stem
        for path in DOCS.glob("*.md")
        if not path.name.startswith("release-") and path.name != "INDEX.md"
    }

    missing = {guide for guide in guides if not re.search(rf"^   {re.escape(guide)}$", index, re.MULTILINE)}

    assert not missing, f"add these guides to docs/index.rst: {sorted(missing)}"
    assert re.search(r"^   api$", index, re.MULTILINE), "the API page must be in the navigation"
    assert (DOCS / "api.rst").is_file()


def test_maintainer_workflow_matches_the_docs_dependency_group():
    # The workflow in the maintainer file installs pinned docs packages;
    # each pin must satisfy the constraint declared in pyproject.toml.
    for package in ("sphinx", "sphinx-rtd-theme", "myst-parser"):
        constraint = re.search(rf'^{package} = "([^"]+)"', PYPROJECT, re.MULTILINE).group(1)
        pin = re.search(rf'"{package}==([^"]+)"', MAINTAINER)
        assert pin, f"the maintainer workflow must pin {package}"
        floor = tuple(int(part) for part in constraint.lstrip("^=").split("."))
        pinned = tuple(int(part) for part in pin.group(1).split("."))
        assert pinned >= floor, f"{package} pin {pin.group(1)} is below {constraint}"


def test_maintainer_workflow_deploys_to_pages_from_master():
    for needle in (
        "branches: [master]",
        "actions/configure-pages@",
        "actions/upload-pages-artifact@",
        "actions/deploy-pages@",
        "pages: write",
        "id-token: write",
        "sphinx-build -b html -W --keep-going docs/ docs/build",
    ):
        assert needle in MAINTAINER, f"maintainer workflow is missing: {needle}"
