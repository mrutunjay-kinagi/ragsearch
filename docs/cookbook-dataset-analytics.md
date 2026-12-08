# Dataset Analytics Cookbook

A walkthrough on one table: 24 support tickets for home network products. It shows which questions search answers, which need SQL, how to tell when the data holds no answer, and how to measure the result.

Every example on this page runs as written, in order, from the root of a clone of the repository. All but the last need no API key: they use a local embedding model. The outputs shown are from the default `sentence_transformers` model (`all-MiniLM-L6-v2`); another embedding model gives other scores and can give another order. They are from the version after 0.3.0, which changed hybrid search: in 0.3.0 the `hybrid` line of section 6 reads `0.4` and `0.7`, and the first example of section 4 returns other tickets.

```bash
pip install 'ragsearch[sql]' sentence-transformers
```

The same examples are in a [Jupyter notebook](./notebook-dataset-analytics.ipynb).

## The data

[`samples/cookbook/support_tickets.csv`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/samples/cookbook/support_tickets.csv) has one ticket per row:

| Column | Example | Kind |
| --- | --- | --- |
| `ticket_id` | `TCK-2011` | Identifier |
| `product` | `router`, `mesh`, `camera`, `app` | Category |
| `priority` | `low`, `medium`, `high` | Category |
| `status` | `open`, `resolved`, `escalated` | Category |
| `hours_to_resolve` | `9` (empty until resolved) | Number |
| `summary` | "Customer was charged twice for the yearly cloud storage plan; one payment was refunded." | Free text |

People ask three kinds of question about a table like this, and each needs a different tool:

| Question | Example | What answers it |
| --- | --- | --- |
| By meaning | "Was anyone billed two times?" | Semantic search |
| By exact value | "Show me TCK-2017" | Keyword search |
| By counting or calculating | "How many high-priority tickets are not resolved?" | SQL |

## 1. Build the index

`llm_provider=None` builds a search-only engine, so no LLM key is needed. Every column of a row is indexed as one record.

```python
from pathlib import Path

from ragsearch import setup

DATA = Path("samples/cookbook/support_tickets.csv")

engine = setup(DATA, llm_provider=None, embedding_provider="sentence_transformers")
print(len(engine.data), "tickets indexed")
```

```text
24 tickets indexed
```

The first run downloads the embedding model (about 90 MB) and writes the index to `./embeddings/`. Later runs reuse both.

## 2. Questions by meaning

Semantic search finds a ticket whose wording differs from the question. No ticket says "billed" or "two times":

```python
for result in engine.search("customer billed two times", top_k=3):
    row = result["metadata"]
    print(row["ticket_id"], round(result["similarity"], 2), row["summary"][:70])
```

```text
TCK-2011 0.48 Customer was charged twice for the yearly cloud storage plan; one paym
TCK-2003 0.21 Password reset email never arrives; it was caught by the customer's sp
TCK-2023 0.2 Customer cannot log in after enabling two-factor authentication and lo
```

The first result is right, and its similarity stands clear of the rest. Search always returns `top_k` results, so the second and third are only the next-closest tickets, not further answers.

## 3. Questions by exact value

An identifier has no meaning for an embedding model to work with. Semantic search for `TCK-2017` puts that ticket third. Keyword mode matches the exact word:

```python
for mode in ("semantic", "keyword"):
    found = [result["metadata"]["ticket_id"] for result in engine.search("TCK-2017", top_k=3, mode=mode)]
    print(mode, found)
```

```text
semantic ['TCK-2014', 'TCK-2018', 'TCK-2017']
keyword ['TCK-2017']
```

Keyword mode returns only records that contain a query word, so it can return fewer than `top_k` results. It makes no embedding request.

## 4. Questions that count or calculate

"How many high-priority tickets are not resolved?" is not a search question. Search returns the three tickets closest to the sentence, which is neither a count nor the right tickets:

```python
toolkit = engine.as_tools(include_sql=True)

result = toolkit.call("search", {"query": "how many high priority tickets are not resolved", "top_k": 3})
print([(row["fields"]["ticket_id"], row["fields"]["priority"], row["fields"]["status"]) for row in result["results"]])
```

```text
[('TCK-2011', 'high', 'resolved'), ('TCK-2013', 'low', 'resolved'), ('TCK-2017', 'high', 'resolved')]
```

`engine.as_tools()` gives the engine as tools for an LLM agent, and `include_sql=True` adds `query_table`, which runs one read-only SQL query over the table. The table is always named `data`:

```python
result = toolkit.call(
    "query_table",
    {"sql": "SELECT count(*) AS tickets FROM data WHERE priority = 'high' AND status <> 'resolved'"},
)
print(result["columns"], result["rows"])

result = toolkit.call(
    "query_table",
    {
        "sql": "SELECT product, count(*) AS resolved, round(avg(hours_to_resolve), 1) AS avg_hours "
        "FROM data WHERE status = 'resolved' GROUP BY product ORDER BY avg_hours DESC"
    },
)
for row in result["rows"]:
    print(row)
```

```text
['tickets'] [[4]]
['camera', 4, 18.3]
['mesh', 4, 14.0]
['router', 5, 7.6]
['app', 4, 5.0]
```

You call the tool yourself here. In an application the model writes the SQL: the tool's description gives it the table name and every column with its type. The query runs in a sandbox that cannot change your data or read files; see [Filters, counts and aggregates with SQL](./agent-tools.md#filters-counts-and-aggregates-with-sql) for what it allows and what it does not protect against.

## 5. Questions the data cannot answer

Search returns its closest records even when nothing fits. The toolkit's `search` tool flags that case, so an agent can say "the data does not cover this" instead of answering from unrelated tickets:

```python
result = toolkit.call("search", {"query": "refund policy for international shipping", "top_k": 3})
print(result["weak_results"], result["weak_reason"])
print(result["hint"])
```

```text
True no_keyword_overlap_low_similarity
These results may be irrelevant: none contains a query word and the similarity is low. Rephrase, use mode='keyword' for an exact name or id, or conclude that the data does not contain this.
```

The flag is advice, and it has limits: it depends on the embedding model's score range, it can flag a correct result found by paraphrase alone, and it can miss a wrong result that shares one uncommon word with the question. [Weak results](./agent-tools.md#weak-results) lists the rules and how to tune them.

## 6. Measure it

Do not judge search by a handful of tries. [`samples/cookbook/eval_cases.json`](https://github.com/mrutunjay-kinagi/ragsearch/blob/master/samples/cookbook/eval_cases.json) holds ten questions with the ticket each should find: seven paraphrases and three exact values. `run_retrieval_eval` runs them through `search()` and makes no LLM request:

```python
import json

from ragsearch.evaluation import run_retrieval_eval

cases = json.loads(Path("samples/cookbook/eval_cases.json").read_text(encoding="utf-8"))

for mode in ("semantic", "keyword", "hybrid"):
    summary = run_retrieval_eval(engine, cases, k_values=(1, 3), mode=mode)
    print(f"{mode:<9} hit rate at 1: {summary['hit_rate']['1']}  at 3: {summary['hit_rate']['3']}  missed: {len(summary['missed_queries'])}")
```

```text
semantic  hit rate at 1: 0.5  at 3: 1.0  missed: 0
keyword   hit rate at 1: 0.4  at 3: 0.4  missed: 6
hybrid    hit rate at 1: 0.8  at 3: 1.0  missed: 0
```

Read the numbers with their limits in mind:

- **They describe these ten questions, not search in general.** Seven of the ten are paraphrases, which favours semantic mode. A set made of identifiers would favour keyword mode.
- **Hybrid combined both here, and that is not guaranteed.** It kept semantic search's paraphrase hits and keyword search's exact-value hits: on the three exact-value questions hybrid and keyword find the right ticket first, and semantic does not. On public benchmarks where keyword search is the stronger side, hybrid scores a little below the simpler fusion it replaced; [ADR-0013](./adr/ADR-0013-hybrid-search.md#amendment-the-fusion-after-030) has the numbers.
- **Ten cases is a small set.** One question changes a hit rate by 0.1.

So measure with your own questions before you choose a mode. Pass `RetrievalThresholds(min_hit_rate=...)` to turn the measurement into a pass or fail for CI; see [Retrieval evaluation](https://github.com/mrutunjay-kinagi/ragsearch#evaluation) in the README. An agent does not have to choose once: the `search` tool takes a `mode` per call, and its description tells the model when to use each.

## 7. A cited answer

`answer()` retrieves records and has an LLM write an answer that cites them. This is the one example that needs a key (Cohere is the default provider):

```python
import os

answer_engine = setup(DATA, os.environ["COHERE_API_KEY"])

response = answer_engine.answer("Why did the camera go offline in the rain?", top_k=3)
print(response["answer"])
for number, citation in enumerate(response["citations"], start=1):
    print(f"[{number}] record {citation['record_id']}: {citation['excerpt'][:60]}")
```

The answer's `[1]`, `[2]` markers refer to the numbered citations. The wording changes between runs and models, so no output is shown here. Check the cited records before you rely on an answer: an answer can read well and cite the wrong record.

## Give it to an agent

The calls above are the ones a model makes. To let a model make them:

- **In your own code:** pass `toolkit.anthropic_tools()` or `toolkit.openai_tools()` to the model and run its tool calls with `toolkit.call(name, arguments)`. See [Agent tools](./agent-tools.md) for complete loops, budgets and usage tracking.
- **In an MCP client** such as Claude Desktop or Claude Code: serve the same tools with `ragsearch-mcp`. See [MCP server](./mcp-server.md).
- **To measure the agent**, not only the search: [Agent evaluation](./agent-evaluation.md).

## Limits

1. **One table, read whole.** Each row is one record. A very long text column is not split into passages for a table.
2. **SQL reads everything.** `query_table` does not restrict which rows or columns a model can read. Do not offer it over data the agent's user must not see.
3. **Scores are model-specific.** The similarities and the weak-result threshold shown here belong to `all-MiniLM-L6-v2`.
4. **Small sample.** 24 rows show the behaviour; they say nothing about speed or quality at scale.

---

**See also:** [Quickstart](./quickstart.md) | [Agent tools](./agent-tools.md) | [API reference](./reference-api-cheat-sheet.md) | [Troubleshooting](./troubleshooting.md)
