# Benchmarks

How ragsearch's own search modes compare with each other, and what the first
run costs. Every number on this page comes from a run of the two scripts in
`benchmarks/` on the machine described below; the commands to reproduce them
are at the end. This page compares ragsearch modes only. It makes no claim
about LangChain, LlamaIndex, a vector database or any other library, because
none was measured here; [the comparison page](./comparison.md) covers when to
use those instead.

## The short version

- Hybrid is the best default when embeddings are configured. It is the only
  mode that is strong on paraphrases, natural questions and identifiers at
  once: hit@1 0.900 on the cookbook tickets, 0.567 on SciFact, 0.455 on
  NFCorpus and 1.000 on identifiers inside a sentence.
- Semantic alone collapses on identifiers (hit@1 0.003, 1 of 300) and keyword
  alone collapses on paraphrases (cookbook hit@1 0.300, 3 of 10). That is the
  trade the hybrid fusion exists to remove.
- Embedding-free keyword search has exactly the keyword numbers, because it
  is the keyword ranking with no model behind it. What it buys is the first
  run: no key, no download, and a first cited result in a median 0.61 seconds
  from process start on the measuring machine.
- The base install is 16 distributions and 261 MB on disk, most of it pandas,
  numpy and FAISS. With the `mcp` extra it is 43 distributions and 303 MB, and
  the MCP server answers `initialize` in about 1.5 seconds once installed.

## Retrieval quality by mode

The four modes a user can pick:

- **hybrid**: semantic and keyword rankings fused with the evidence-weighted
  fusion of ADR-0013. This is the agent tool and MCP default when embeddings
  are configured.
- **keyword**: BM25 over the record text. Exact words, identifiers and codes.
- **semantic**: cosine similarity over embeddings only. This is the
  `search()` and `answer()` default when embeddings are configured.
- **embedding-free**: an engine built with `embedding_provider=None`. It has
  no vector index and no model, so its search is the keyword ranking. Its
  retrieval numbers therefore equal keyword by construction; what differs is
  operational: no API key, no model download, a smaller install, and a first
  cited result in about a second (measured below). It is listed as its own
  row so that equality is measured and visible rather than asserted.

### Datasets

| Dataset | Records | Queries | What it is |
| --- | ---: | ---: | --- |
| cookbook | 24 | 10 | The support tickets in `samples/cookbook`, with the labelled cases in `eval_cases.json`: 7 paraphrases and 3 exact values, one relevant record each |
| scifact | 5,183 | 300 | BEIR SciFact test split: scientific claims against abstracts, relevance from the BEIR qrels |
| nfcorpus | 3,633 | 323 | BEIR NFCorpus test split: medical questions against documents, relevance from the BEIR qrels |
| scifact+idsent | 5,000 | 300 | Synthetic: the first 5,000 SciFact records, each prefixed with an identifier such as `REC-10007`, and 300 questions that name one identifier inside a sentence, for example "What is the status of REC-10007?" |

BEIR datasets are downloaded once from the BEIR project site into
`.benchmarks/retrieval/`. The identifier set is constructed by the benchmark
script itself, deterministically: identifiers are `REC-(10000 + 7 * index)`,
the 300 questioned records are evenly spaced through the 5,000, and the
sentence templates cycle through six fixed forms. The cookbook set is in the
repository.

### Method

Rankings come from ragsearch's own code: `BM25Index` for keyword and
embedding-free, `evidence_weighted_fusion` for hybrid, and cosine similarity
for semantic. Embeddings are from a local `sentence-transformers/all-MiniLM-L6-v2`
model (384 dimensions), loaded offline from the local cache; no hosted
provider was used, because no provider key was available in the measuring
environment, and none was invented. Candidate depth matches the engine: the
top `max(4 * top_k, 20)` of each ranking are fused. Metrics are hit@1 and
hit@3 from a `top_k=5` search, and MRR@10 and nDCG@10 from a `top_k=10`
search. A query counts when its qrels contain at least one relevant record;
the query counts in the tables are the denominators, and the raw hit counts
are given under each table.

Environment for the run recorded here, 2026-12-22: a shared Linux virtual
machine (AMD EPYC 9D25, 4 vCPUs visible, x86_64), Python 3.12.3,
sentence-transformers 6.3.0 with CPU torch 2.16.0, ragsearch at develop
`5c5fa5b` (the 0.4.0 code). The model was already in the local Hugging Face
cache (about 88 MB) and was loaded offline.

### Results

hit@1, the share of queries whose first result is relevant:

| Dataset | Queries | hybrid | keyword | semantic | embedding-free |
| --- | ---: | ---: | ---: | ---: | ---: |
| cookbook | 10 | 0.900 | 0.300 | 0.700 | 0.300 |
| scifact | 300 | 0.567 | 0.563 | 0.503 | 0.563 |
| nfcorpus | 323 | 0.455 | 0.433 | 0.418 | 0.433 |
| scifact+idsent | 300 | 1.000 | 0.897 | 0.003 | 0.897 |

Raw hit@1 counts, in the same order: cookbook 9, 3, 7 and 3 of 10; scifact
170, 169, 151 and 169 of 300; nfcorpus 147, 140, 135 and 140 of 323;
scifact+idsent 300, 269, 1 and 269 of 300.

hit@3, the share with a relevant result in the top 3:

| Dataset | Queries | hybrid | keyword | semantic | embedding-free |
| --- | ---: | ---: | ---: | ---: | ---: |
| cookbook | 10 | 1.000 | 0.400 | 0.900 | 0.400 |
| scifact | 300 | 0.737 | 0.703 | 0.683 | 0.703 |
| nfcorpus | 323 | 0.619 | 0.576 | 0.570 | 0.576 |
| scifact+idsent | 300 | 1.000 | 1.000 | 0.003 | 1.000 |

Raw hit@3 counts: cookbook 10, 4, 9 and 4 of 10; scifact 221, 211, 205 and
211 of 300; nfcorpus 200, 186, 184 and 186 of 323; scifact+idsent 300, 300,
1 and 300 of 300.

MRR@10 and nDCG@10:

| Dataset | hybrid MRR@10 | keyword MRR@10 | semantic MRR@10 | embedding-free MRR@10 | hybrid nDCG@10 | keyword nDCG@10 | semantic nDCG@10 | embedding-free nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cookbook | 0.950 | 0.367 | 0.825 | 0.367 | 0.963 | 0.399 | 0.869 | 0.399 |
| scifact | 0.658 | 0.646 | 0.605 | 0.646 | 0.698 | 0.675 | 0.645 | 0.675 |
| nfcorpus | 0.549 | 0.517 | 0.506 | 0.517 | 0.352 | 0.311 | 0.317 | 0.311 |
| scifact+idsent | 1.000 | 0.948 | 0.005 | 0.948 | 1.000 | 0.961 | 0.007 | 0.961 |

Reading it:

- Hybrid leads or ties every dataset on hit@1 and hit@3 among the four modes
  a user can pick, and its worst case is the point: no mode that beats it
  anywhere survives the identifier set or the paraphrase set.
- Keyword and embedding-free are identical in every cell, as they must be:
  one BM25 ranking, with and without a vector index beside it. Choose between
  them on operations, not quality. If you have embeddings configured and want
  exact words only, keyword mode on that engine and an embedding-free engine
  rank the same.
- Semantic is the paraphrase mode and nothing else here: second on the
  cookbook, last on both natural sets, and 1 of 300 on identifiers. An agent
  that queries by identifier, code or exact phrase should not be on semantic
  alone, which is why the agent tools and MCP default to hybrid.
- The old reciprocal rank fusion (`rrf`, the hybrid of 0.3.0 and earlier) is
  still in the script output for reference: it edges hybrid on the two
  natural sets (scifact hit@1 0.573 against 0.567, nfcorpus 0.477 against
  0.455) and collapses where agents query most (cookbook paraphrases hit@1
  0.300, identifiers in a sentence 0.777). ADR-0013 records that trade; this
  run reproduces it.

## Install size and time to first cited result

Measured 2026-12-22 on the same machine, Python 3.12.3, in fresh virtual
environments, installing the released package from PyPI with
`pip install --no-cache-dir`, so every wheel was downloaded:

| Install | Distributions | site-packages size | pip install time |
| --- | ---: | ---: | ---: |
| `pip install ragsearch==0.4.0` | 16 | 261.2 MB | 49.5 s |
| `pip install 'ragsearch[mcp]==0.4.0'` | 43 | 302.7 MB | 86.0 s |

The distribution count includes the venv's own pip, so the base install is
ragsearch plus 14 dependencies. The size is mostly the data stack, not
ragsearch: in the base install pandas is about 74 MB, numpy and its bundled
libraries about 65 MB, and FAISS and its bundled libraries about 72 MB. The
install times are one run each on this network and include downloading; treat
them as a scale. No provider SDK and no web server are in either install:
`flask` and `cohere` are absent until their extras are asked for.

Time to first cited result, embedding-free, measured with
`benchmarks/first_run_benchmark.py` in the base install: a fresh Python
process builds an embedding-free engine over a three-document folder and runs
one keyword search ("burst pipe water damage"), timed from process start
until the cited result is printed, with provider keys removed from the
environment. Five runs: 0.672, 0.607, 0.572, 0.608 and 0.603 seconds, median
0.607 seconds. The top result was `policies/home-cover.md` with its excerpt,
as in `examples/folder_cited_search.py`. Indexing a larger folder takes
longer; this is the small-folder first run a new user tries.

## MCP start

Measured with the same script in the `ragsearch[mcp]==0.4.0` install, serving
the same three-document folder with no API key in the environment, so the
server is embedding-free. Each run starts a fresh
`python -m ragsearch.mcp_server <folder>` process and times from process start
until the `initialize` response, then lists tools and runs one `search` call.

- Cold start, the first start in the fresh environment: 1.591 seconds to the
  `initialize` response.
- Warm starts, the next four: 1.464, 1.471, 1.512 and 1.465 seconds, median
  1.468 seconds.
- Tools listed: `search`, `get_record`, `describe_index`, `grep`.
- The `search` call itself: median 0.002 seconds over the five runs.

Cold here means first process start with the package already installed. It
does not include installing the package: a client that launches through `uvx`
pays the download and install on its first run as well, which is the 86.0
second pip install above on this network, once, and then the warm start.

## Limits

- One embedding model, and a small local one. A hosted model (Cohere, OpenAI)
  has stronger semantics and a different similarity range; the fusion rescales
  similarity over candidates, which should transfer, but that is reasoning,
  not measurement. No provider keys were available in the measuring
  environment, so the hosted run remains undone.
- The cookbook set is 10 hand-written cases. It shows the behaviour on the
  small-table, paraphrase-versus-identifier split that agents hit, not a
  population estimate. The BEIR sets carry the statistical weight, and they
  are long documents, not the small tables and folders agents often search.
- The identifier set is synthetic. Real tables have messier identifiers and
  near-duplicate rows.
- A difference of a few thousandths between two modes on a few hundred
  queries is noise. The raw counts are printed so the reader can see how many
  queries a difference is worth.
- Timings are from one shared virtual machine, repeated and reported with
  every run and the median. They are a scale, not a promise: your machine,
  network and cache state will move them. Install timings include downloading
  from PyPI on this network; the MCP start timings do not include installing
  the package, which is timed separately.
- Nothing here measures answer quality, LLM cost, indexing a large corpus, or
  any other library.

## Reproduce it

Retrieval quality (downloads the BEIR sets and, if not cached, the model):

```bash
pip install sentence-transformers
python benchmarks/retrieval_benchmark.py \
  --datasets cookbook scifact nfcorpus scifact+idsent \
  --model all-MiniLM-L6-v2 --json retrieval-results.json
```

Install footprint, first cited result and MCP start, in a fresh environment
with the released package installed the way a new user would:

```bash
python -m venv /tmp/ragsearch-venv
/tmp/ragsearch-venv/bin/pip install 'ragsearch[mcp]==0.4.0'
/tmp/ragsearch-venv/bin/python benchmarks/first_run_benchmark.py \
  --repeats 5 --json first-run.json
```

Drop `[mcp]` for the base install; the MCP timings then report themselves as
skipped. See also the [benchmark interpretation guide](./benchmark-interpretation.md)
for reading evaluation summaries, and ADR-0013 for why hybrid fuses the way it
does.
