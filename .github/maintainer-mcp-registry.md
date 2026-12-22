# Maintainer: publishing ragsearch to the MCP Registry

The official MCP Registry (`registry.modelcontextprotocol.io`) stores metadata
only: `server.json` in the repository root points at the PyPI package. It is
still in preview, so breaking changes or data resets are possible before
general availability. Publishing needs the maintainer's GitHub identity, so it
is a manual step, like the other files in this folder.

Status, 22 Dec 2026: published. `io.github.mrutunjay-kinagi/ragsearch`
version 0.4.0 is active in the registry, and the exact listing install
(`uvx --from 'ragsearch[mcp]==0.4.0' ragsearch /absolute/path/to/folder`)
was verified from a clean environment. The steps below are the record for
0.4.0 and the procedure for each later release. Note that `server.json`
now points `websiteUrl` at the live docs site MCP page; that reaches the
registry only with the next published listing version, because published
versions are immutable.

Order matters. The registry verifies package ownership by reading the
`mcp-name: io.github.mrutunjay-kinagi/ragsearch` marker from the README that
became the PyPI description of the exact version in `server.json`. So:

1. Release the version named in `server.json` (currently 0.4.0) to PyPI first,
   with the README marker in it. Check the marker survived into the PyPI
   description before continuing.
2. Install `mcp-publisher` (`brew install mcp-publisher`, or the prebuilt
   binary from the modelcontextprotocol/registry releases page).
3. From the repository root: `mcp-publisher validate server.json`
   (schema and registry semantic checks; it does not prove the PyPI version
   exists, which is why step 1 comes first).
4. `mcp-publisher login github` and complete the device flow. GitHub login
   authorises the `io.github.mrutunjay-kinagi/*` namespace that `server.json`
   uses. The name cannot be renamed after publishing.
5. `mcp-publisher publish`
6. Verify the listing:
   `curl "https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.mrutunjay-kinagi/ragsearch"`
   and run the install it describes from a clean environment:
   `uvx --from 'ragsearch[mcp]==0.4.0' ragsearch /absolute/path/to/a/folder`

For each later release, bump `version`, the package `version` and the
`--from ragsearch[mcp]==<version>` value in `server.json` together (a test
checks they agree), release to PyPI, then repeat steps 3 to 6. Published
registry versions are immutable; a mistake means publishing a new version.

The listing deliberately describes the no-key install (`ragsearch[mcp]`,
keyword and grep). The with-key install (`ragsearch[mcp,cohere]` plus
`COHERE_API_KEY`) is documented in `docs/mcp-server.md`; declaring the key in
the listing would make clients prompt for it and, without the Cohere extra,
startup would fail.

Community directories, after the official listing is live: Glama and PulseMCP
ingest the official registry (PulseMCP submissions were paused when checked
on 2026-12-21 and pointed authors at the registry), Glama also accepts a
GitHub repository submission. The Claude Connectors Directory accepts remote
HTTPS servers only, so the local stdio server does not belong there; it would
apply to a future hosted endpoint.
