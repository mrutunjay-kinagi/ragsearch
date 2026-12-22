# ADR-0017: Connectors, local folder watch first, Drive by design note

- Status: proposed (2026-12-22), with a working local-watch prototype in `ragsearch.watch`. The Google Drive half is a design note only; no Drive code ships until the maintainer decision at the end is taken.
- Date: 2026-12-22
- Related records: ADR-0016 (a folder of documents as one index; its "no file watching" line is what this record revisits), ADR-0012 (MCP server), ADR-0006 (incremental indexing manifest and changed-file detection).

## Context

The roadmap sequences connectors as "local folder sync first, then one or two
remote sources if users ask", with the first remote connector "chosen by user
asks, not by fashion". This record assesses the two candidates for the first
connector, local folder watch and Google Drive read-only, prototypes the
safer one, and writes down what Drive would honestly require.

## Demand assessment

**Local folder watch.** The folder index is the 0.4.0 headline and the MCP
server serves one file or folder per process. The first thing a folder user
hits after the first session is staleness: edit a contract, add a PDF, and
the running index still answers from yesterday until someone calls `setup()`
again or restarts the MCP server. ADR-0016 named this gap explicitly ("no
file watching, and no adding a file to a running engine"). Every current
folder and MCP user is a candidate user; nobody needs an account, a key or a
network connection; and the privacy story ("your files stay on your machine")
is untouched. The cost is small because the embedding cache already makes a
rebuild incremental: unchanged files are not embedded again.

**Google Drive read-only.** The theoretical audience is larger (teams whose
documents live in Drive), and it is the natural first remote source for the
hosted tier later. But today there is no recorded user ask for it, and the
honest cost is dominated by auth, not by indexing: a restricted OAuth scope,
app verification, token storage liability, Google-native format export, and
change-feed polling, all detailed below. Shipping a half-broken version
(unverified app warning screen, tokens in a plaintext file, silent quota
failures) would spend the trust 0.4.0 just earned. It also cannot be tested
honestly without a real Google account and a registered OAuth client, which
only the maintainer can create under his identity.

**Call:** prototype local folder watch now; keep Drive as a design note with
a named maintainer decision. This matches the roadmap order and the
monetisation rule that connectors which stay in sync are a paid-tier feature
later, while the local library stays complete.

## Decision: local folder watch prototype

`ragsearch.watch` (standard library only, no new dependency, no extra):

- `watch_folder(folder, **setup_options)` builds the engine with
  `setup(folder, **setup_options)`, then polls the folder on a daemon thread
  and keeps `watcher.engine` pointing at the latest successful index.
  `FolderWatcher(folder, rebuild, ...)` is the same machine with an injected
  rebuild callable and clock, which is how the tests drive it.
- A snapshot is `{relative_path: (size, mtime_ns)}` over exactly the
  candidate files the folder index would read (discovery is shared with
  `setup()`), so hidden files, tables, unsupported types and
  include/exclude misses never trigger a rebuild. `content_hash=True` swaps
  the signature for a SHA-256 of the contents, catching same-size,
  same-mtime edits at the cost of reading every file each poll.
- Debounce: a changed snapshot must stay unchanged for `debounce` seconds
  (default 1.0) before rebuilding, so a burst of edits or a half-copied
  file rebuilds once. `max_wait` (default 30 seconds) caps how long
  continuous change can postpone a rebuild. Polling every `poll_interval`
  seconds (default 2.0) is the only timing knob; there are no OS file-event
  dependencies and behaviour is identical on every platform.
- Failure is honest and non-fatal: if a rebuild raises (for example every
  file was deleted), the previous engine keeps serving, `watcher.last_error`
  records the exception, `on_error` is called, and the retry waits for the
  next folder change instead of failing on every poll. The initial build is
  synchronous and raises at startup, like `setup()`.
- `on_rebuild(engine, changed_paths)` fires after each successful swap, so
  agent-tool users can point a toolkit at the new engine today
  (`toolkit.engine = engine`). Searches already running finish on the
  engine they started with.

Prototype limits, stated plainly:

- The whole index is rebuilt on any change. The embedding cache keeps that
  cheap, but parsing and keyword indexing repeat; per-file incremental
  updates are future work (and interact with the persistent-index work).
- Record ids are positions and can move when files are added or removed,
  the same as calling `setup()` again (ADR-0016, open question 2).
- Staleness is up to `poll_interval + debounce` plus rebuild time, and each
  poll walks the folder tree. Fine for document folders; not a design for
  huge trees or sub-second freshness.
- No MCP `--watch` flag yet. Wiring the watcher into the MCP server (swap
  the toolkit's engine on rebuild, surface staleness in `describe_index`)
  is the obvious next step once the prototype shape is accepted.
- Keep `embeddings_dir` outside the watched folder; cache files inside it
  are mostly ignored by discovery, but there is no reason to invite loops.

## Design note: Google Drive read-only connector (not built)

Nothing in this section is implemented. It exists so the maintainer decision
is informed and the eventual build starts from an honest design.

### Auth model

Two honest shapes, and they serve different users:

1. **User OAuth (personal and small-team use).** An OAuth 2.0 client
   registered in a Google Cloud project owned by the maintainer. For a
   local library or MCP server this is an installed-app flow: loopback
   redirect (`http://127.0.0.1:<port>`) with PKCE, consent in the user's
   browser, refresh token stored locally (below). For a hosted tier it
   becomes a web-server flow with the same scopes and server-side token
   storage, which is a different liability and belongs to that tier.
2. **Service account (Workspace teams).** A service account the team shares
   a folder or shared drive with, or domain-wide delegation granted by a
   Workspace admin. No per-user consent and no refresh tokens to guard, but
   it only reaches what is explicitly shared with it, and personal Gmail
   accounts cannot use it meaningfully. This is the right shape for the
   insurance and regulated-workflow specialisation, not for consumers.

A "bring your own OAuth client" escape hatch (user registers their own
Cloud project and passes client id and secret) avoids verification entirely
for technical users and is how several open source tools ship Drive support.
It is a real option, with real onboarding friction.

### Scopes

- `https://www.googleapis.com/auth/drive.readonly` reads and downloads every
  file the user can see. It is a **restricted scope**: a public app needs
  Google's OAuth verification and, when restricted data is stored or
  transmitted on servers, an annual security assessment (CASA). An
  unverified app shows a warning screen and is capped at 100 users. This is
  the scope a "search my Drive folder" feature actually wants, and the
  verification burden is the single largest cost of this connector.
- `https://www.googleapis.com/auth/drive.metadata.readonly` is also
  restricted and does not authorise content download, so it does not avoid
  the burden.
- `https://www.googleapis.com/auth/drive.file` is non-sensitive and needs
  no restricted-scope verification, but it only reaches files the app
  created or the user explicitly opened or shared with the app (typically
  via the Google Picker). That breaks the "point it at my existing folder"
  experience unless the user picks files one by one. It is the cheap scope
  with the wrong product shape.
- Never request full `drive` scope; ragsearch is read-only by design.

### Token storage

- Refresh tokens are credentials equivalent to read access to the user's
  Drive. Locally: the OS keychain (via an optional `keyring` extra) is the
  default; a fallback file must be owner-only (0600), outside the watched
  or indexed tree, and never inside a repository. No tokens in environment
  variables by default, none in logs, none in diagnostics output.
- Access tokens live in memory only. Revocation and "disconnect" must
  delete the stored refresh token and call Google's revoke endpoint.
- Hosted tier: tokens encrypted at rest with per-tenant keys, access
  audited; that design belongs to the hosted decision, not this note.
- Client secret for an installed app is not meaningfully secret (it ships
  in the package); PKCE is what protects the flow. The maintainer still
  owns the Cloud project, its quota and its verification status.

### Sync and rate limits

- Change detection: poll the Drive `changes.list` feed with a stored page
  token per account (push notification channels expire after about a day
  for files and a week for changes and need a public HTTPS endpoint, so
  they suit the hosted tier, not a local library). Map changes onto the
  same snapshot-and-debounce machine as local watch: a Drive folder becomes
  a snapshot of `{path: (file_id, modified_time, md5)}`, and only changed
  files download.
- Google-native files (Docs, Sheets, Slides) have no downloadable original;
  they export (Docs to Markdown, PDF or DOCX; export size capped at 10 MB
  per file). Export format choice changes citation quality and must be a
  stated decision, with Markdown the likely default for Docs.
- Quotas (Drive API usage limits as published in December 2026; verify in
  the Cloud console before building): 1,000,000 quota units per minute per
  project and 325,000 per minute per user per project, with per-method
  costs such as 100 units for `files.list`, 5 for `files.get` and 200 for a
  download, plus a daily egress threshold. A folder sync is nowhere near
  these limits; the failure mode to design for is 403/429 responses with
  truncated exponential backoff, and per-project quota being shared by
  every user of a maintainer-registered client.
- Permissions: Drive sharing means the connector can read files owned by
  other people. The index must record owner and sharing state per file, and
  a file whose access is revoked must leave the index on the next sync.
  Per-file access control inside one index remains out of scope, as in
  ADR-0016.

### Decision the maintainer must make

Before any Drive code is written, choose one:

1. **Register and verify**: create the Google Cloud project and OAuth
   client under the maintainer identity, request `drive.readonly`, and go
   through restricted-scope verification (and the annual security
   assessment if a hosted tier stores Drive data). Best user experience,
   largest ongoing obligation, and only the maintainer can do it.
2. **Bring your own client**: ship the connector behind an extra, document
   how a user registers their own OAuth client, and accept the onboarding
   friction. No verification burden on the project; suitable for technical
   early adopters and a way to measure demand before option 1.
3. **Service account only**: target Workspace teams who share a folder with
   a service account. No consumer story; aligns with the regulated-workflow
   specialisation and the paid tier.
4. **Defer**: keep local watch as the only connector until recorded user
   asks (issues, waitlist, design partners) justify the auth burden. This
   is the roadmap's current position and the recommendation until demand
   evidence exists.

## Consequences

Positive:

- The folder index stays current in a running process with no account, no
  network and no new dependency; the MCP staleness gap has a tested path to
  closing.
- The Drive decision is priced honestly before code exists, including the
  verification obligation that only the maintainer can take on.

Trade-offs:

- Polling trades freshness and a directory walk per poll for portability.
- Whole-index rebuilds repeat parsing work; incremental update is deferred.
- Two connector shapes (local snapshot, Drive change feed) must converge on
  one snapshot abstraction, or the second connector will fork the first.
