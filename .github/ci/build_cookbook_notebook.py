"""
Build docs/notebook-dataset-analytics.ipynb from docs/cookbook-dataset-analytics.md.

The cookbook is the source: its text becomes markdown cells and each python block a code cell, so
the notebook cannot drift from the page that the tests run. Run from the repository root:

    python .github/ci/build_cookbook_notebook.py           # write the notebook
    python .github/ci/build_cookbook_notebook.py --check   # exit 1 when it is out of date
"""

import json
import re
import sys
from pathlib import Path

COOKBOOK = Path("docs/cookbook-dataset-analytics.md")
NOTEBOOK = Path("docs/notebook-dataset-analytics.ipynb")

_PYTHON_BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```\n?", re.DOTALL | re.MULTILINE)
_NOTEBOOK_LINK = "The same examples are in a [Jupyter notebook](./notebook-dataset-analytics.ipynb)."
_PAGE_LINK = "This notebook is generated from the [cookbook](./cookbook-dataset-analytics.md); edit that page, not this file."


def _lines(text: str) -> list:
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build_notebook(markdown: str) -> dict:
    if _NOTEBOOK_LINK not in markdown:
        raise ValueError("the cookbook no longer has its link to the notebook")
    markdown = markdown.replace(_NOTEBOOK_LINK, _PAGE_LINK)
    cells = []
    for index, part in enumerate(_PYTHON_BLOCK.split(markdown)):
        if not part.strip():
            continue
        if index % 2:
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(part)})
        else:
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(part)})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(markdown: str) -> str:
    return json.dumps(build_notebook(markdown), indent=1, ensure_ascii=False) + "\n"


def main(argv: list) -> int:
    expected = render(COOKBOOK.read_text(encoding="utf-8"))
    if "--check" in argv:
        if not NOTEBOOK.exists() or NOTEBOOK.read_text(encoding="utf-8") != expected:
            print(f"{NOTEBOOK} is out of date: run python .github/ci/build_cookbook_notebook.py")
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0
    NOTEBOOK.write_text(expected, encoding="utf-8")
    print(f"wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
