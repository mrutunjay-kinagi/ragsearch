# Security policy

ragsearch is alpha software (Development Status :: 3 - Alpha), maintained by
one person. It indexes files you point it at and can spend your provider API
credits, so treat it accordingly: do not expose it to untrusted input or
untrusted networks without your own controls in front of it.

## Reporting a vulnerability

Please report security problems privately, not in a public issue:

1. Go to the repository's
   [Security tab](https://github.com/mrutunjay-kinagi/ragsearch/security) and
   choose **Report a vulnerability** (GitHub private vulnerability reporting).
2. Include what you found, the ragsearch version, a minimal reproduction, and
   what an attacker could do with it. Do not include real API keys or private
   documents; a synthetic file that triggers the problem is enough.

If private reporting is not available to you, open a public issue that says
only that you have a security report and how to reach you, without the
details, and the maintainer will arrange a private channel.

You should get an acknowledgement within a week. Fixes are released as a new
version on PyPI; there is no separate security release channel yet, and no
bug bounty.

## Supported versions

Only the latest release on PyPI gets security fixes. There are no maintained
backport branches.

| Version | Supported |
|---|---|
| Latest 0.3.x release | Yes |
| Anything older | No, upgrade first |

## Known risks to be aware of

These are documented limitations, not secrets. Reports that restate them
without a new angle will be closed as duplicates.

- **The web interface has no authentication.** `engine.run()` binds to
  `127.0.0.1` by default and uses Flask's development server. Binding to
  another interface lets anyone who can reach the port read your indexed data
  and spend your API credits. Keep the default, or put an authenticating
  reverse proxy in front. Production serving is tracked in #98.
- **The SQL tool reads the whole table.** `as_tools(include_sql=True)` accepts
  one read-only `SELECT` in a sandbox with no file or network access, a row
  limit and a timeout, but the model can read every column. Leave it off for
  data the agent's user must not see.
- **The ChromaDB extra carries upstream advisories.** ChromaDB mode works
  (`use_chromadb=True` indexes into the named collection, replacing it on
  every `setup()` call; #76), but current chromadb releases have unpatched
  server-side advisories, which is why the extra is not in the base install.
  ragsearch only uses the embedded client, never the Chroma server. Install
  `ragsearch[chromadb]` only if you want the persistent backend and accept
  that scanners will flag it; the default FAISS backend needs no extra.
- **Provider keys.** ragsearch refuses to send one provider's key to another
  and reads MCP keys from environment variables only. Keys you pass to
  `setup()` are your responsibility; never commit them.
- **Parsed documents are untrusted input.** The built-in parsers (pypdf,
  python-docx, beautifulsoup4) process files you supply. Keep ragsearch and
  its dependencies updated, and be careful with documents from strangers.
