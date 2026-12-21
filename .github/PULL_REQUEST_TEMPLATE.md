## Summary

<!-- What changed and why, in a few lines. Link the issue: Closes #123. -->

## Test plan

<!-- Commands you ran and what they showed, for example:
     poetry run pytest -rsx (all passed)
     poetry run pytest libs/tests/test_tools.py -q
     Note any extra you installed (chromadb, mcp, sql) and anything you
     could not test. -->

## Checklist

- [ ] This pull request targets `develop`, not `master`.
- [ ] Tests added or updated for the behaviour changed, and the suite passes
      (`poetry run pytest -rsx`). No test needs an API key or the network.
- [ ] `CHANGELOG.md` entry added under **Unreleased**. Version not bumped.
- [ ] Docs updated if behaviour changed. New guides are listed in `llms.txt`
      and `docs/INDEX.md`; `docs/quickstart.md` still has exactly one Python
      block.
- [ ] Breaking change? Migration note included above and in the changelog.
      (Delete this line if not applicable.)
- [ ] New dependency? Justified above, and behind an optional extra unless it
      is needed by every user. (Delete this line if not applicable.)
