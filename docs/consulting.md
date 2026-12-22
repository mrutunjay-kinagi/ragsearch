# Consulting and support

ragsearch is free and open source. If you want help putting retrieval over
your own tables and documents into production, you can also hire its
maintainer, Mrutunjay Kinagi, for a fixed-scope review, an integration
sprint, or ongoing support.

You are buying time and judgement: help choosing an architecture, proving
retrieval quality, wiring ragsearch into an agent or MCP client, and
avoiding the failure modes that only show up on real documents. You are
not buying the library, a licence, or access to features. See
[The library stays free](#the-library-stays-free) below.

## Who this is for

The strongest fit is insurance and other document-heavy workflows, where
an answer has to cite its source and an exact identifier matters as much
as a similar-sounding paragraph:

- Claims, policy, underwriting and servicing teams whose agents or
  copilots must search a mix of structured records (claims tables,
  exports, registers) and documents (policy wordings, endorsements,
  correspondence, guidelines).
- Teams in regulated or audit-sensitive settings who need citations,
  token budgets, a weak-result signal instead of a confident guess, and
  evaluation numbers they can show a reviewer.
- Product and platform teams evaluating ragsearch, or reviewing a
  retrieval system they already run, who want an outside read before
  committing to a design.
- Agent builders who need search, exact-match grep and read-only SQL
  over their own files exposed as agent tools or over MCP, with costs
  and errors under control.

Typical problems this work addresses: retrieval quality nobody has
measured, answers that cannot be traced to a source, exact identifiers
(claim numbers, policy numbers, clause references) lost in semantic
search, tables and documents living in separate systems, token spend
with no budget, and an MCP integration that works in a demo but has no
evaluation behind it.

## Who this is not for

- A generic hosted chatbot over uploaded files. Model providers bundle
  that cheaply, and ragsearch is deliberately not that product.
- A hosted service, uptime commitment or 24/7 on-call cover. There is
  no ragsearch cloud today, and consulting does not create one.
- A large platform rebuild, a data labelling programme, or staff
  augmentation with no defined outcome. Engagements here are small,
  fixed in scope, and end with a written deliverable or working code.
- Work that needs production secrets or unredacted sensitive documents
  shared before a data handling arrangement is agreed in writing.
  Redacted, sampled or synthetic data is preferred wherever it can
  answer the question.

## Offers

| Offer | Price (USD) | What you get |
|---|---|---|
| Production RAG review | $250 fixed | A written review of one retrieval system or planned design, with prioritised findings |
| Integration sprint | $1,500 to $3,000 fixed | A working integration of ragsearch (or a comparable retrieval layer) into your agent, application or MCP setup, with evaluation |
| Support retainer | $499 per month | A named contact for questions, small fixes and design checks, with an agreed response time |

Prices are confirmed in writing, with scope, before any work starts.
Taxes, payment method and payment schedule are agreed at the same time.
If none of these shapes fits, say so in your first message and the
answer will be a fixed quote or an honest no.

### Production RAG review: $250

A focused outside read of one system or one planned design. You share
the material that describes it: architecture notes, the code or
configuration that does retrieval, example documents or tables (redacted
or sampled), and the queries that matter, including the ones that
currently fail.

You receive a written report covering:

- Retrieval quality: how it is measured today, what an evaluation set
  should contain, and the gaps most likely to hurt answer quality.
- Citations and grounding: whether every claim can be traced to a
  source record or document, and where that chain breaks.
- Exact match and structured data: identifier lookup, filters and
  aggregation, and whether semantic search is being asked to do a job
  that grep or SQL should do.
- Cost and control: token budgets, context size, provider choices and
  where spend can surprise you.
- Failure modes: empty or weak results, stale indexes, ingestion
  errors, and what the system does when it does not know.
- A prioritised list of changes, ordered by expected effect, with the
  ones not worth doing named as such.

Boundaries: one system or design, reviewed from the material you
provide, plus one follow-up call to walk through the findings. The
review does not include implementing the changes, reviewing unrelated
systems, or a security audit or compliance certification. If the
material is not enough to judge something, the report says so instead
of guessing.

### Integration sprint: $1,500 to $3,000

A fixed-scope build, quoted within this range once the scope is clear,
that ends with working code in your environment rather than a slide
deck. A typical sprint integrates ragsearch over one data source or one
folder of documents, for example:

- Indexing a claims table plus a policy document folder as searchable
  agent tools, or serving the same index over MCP to the client your
  team already uses.
- Adding citations, token budgets, usage tracking and structured errors
  to an existing agent loop.
- Building an evaluation set from your real queries and wiring it into
  your checks, so a retrieval change has to prove itself before it
  ships.
- Moving a prototype from demo data to your real files, including the
  ingestion diagnostics and weak-result handling that real files need.

You receive the code, a short handover note covering how it is run,
configured and evaluated, and the evaluation results on the agreed
queries.

Boundaries: one integration, one data source or folder, and the
evaluation queries agreed at the start. New data sources, new
applications and production hosting are separate scopes. You provide
access to a development environment and test data; production
deployment stays with your team unless it is explicitly in the agreed
scope. The sprint can also advise on a stack that is not ragsearch, but
it will not quietly become a rewrite of your platform.

### Support retainer: $499 per month

Ongoing help for a team running ragsearch, or a retrieval system built
in a sprint, in production:

- A named contact who knows your setup, instead of a public issue queue.
- Answers to design and usage questions, small fixes and configuration
  help, and a second pair of eyes on retrieval changes before they
  ship.
- A response within two business days, and up to four hours of work per
  month, agreed in writing at the start.

Boundaries: the retainer is advice and small fixes within the agreed
hours. It is not an uptime SLA, not on-call cover, and not a bucket for
feature development; larger work is quoted as a sprint. Unused hours do
not roll over unless that is agreed in writing. Either side can end the
retainer at the end of a paid month.

## How an engagement works

1. **First message.** Email
   [mrutunjay.kinagi@gmail.com](mailto:mrutunjay.kinagi@gmail.com) with
   what you are building, the data involved (tables, documents, or
   both), what is not working, and which offer you have in mind. Public
   questions about the library belong in
   [GitHub Issues](https://github.com/mrutunjay-kinagi/ragsearch/issues)
   instead, where the answer helps the next person too. Do not send
   sensitive documents or secrets in the first message.
2. **Fit check.** You get a straight answer on whether the work fits,
   including when ragsearch is the wrong tool and something else would
   serve you better. Availability is limited: this is one maintainer,
   not an agency bench.
3. **Fixed scope in writing.** Scope, deliverables, price, timeline,
   data handling and payment terms are agreed before work starts. If
   the scope needs to change mid-engagement, the change is quoted and
   agreed first, not billed after the fact.
4. **The work.** Reviews are delivered as a written report with a
   follow-up call. Sprints are delivered as code in your environment
   with evaluation results and a handover note. Retainer work is
   tracked against the agreed hours.
5. **Afterwards.** General fixes to ragsearch itself found during an
   engagement are proposed upstream like any other contribution, so
   every user benefits. Your data, your documents and your application
   code remain yours and are not shared.

## The library stays free

ragsearch is MIT licensed and complete. The library, local MCP serving,
every search mode, citations, budgets and local evaluation are free for
everyone, including commercial use, and none of that is gated behind
consulting or support. Paying for help does not buy a different licence,
private features, or control of the roadmap. It buys the maintainer's
time on your problem.

That separation is deliberate. The library is the product most people
should use on their own, starting with the [quickstart](./quickstart.md)
and the [agent tools guide](./agent-tools.md). Consulting exists for
the teams who want the same ideas applied to their documents, their
identifiers and their audit trail, faster than they would get there
alone.

## Contact

- Email: [mrutunjay.kinagi@gmail.com](mailto:mrutunjay.kinagi@gmail.com)
  for consulting and support enquiries.
- GitHub: [mrutunjay-kinagi](https://github.com/mrutunjay-kinagi) for
  the maintainer profile, and
  [ragsearch Issues](https://github.com/mrutunjay-kinagi/ragsearch/issues)
  for bugs, questions and feature requests about the library itself.
