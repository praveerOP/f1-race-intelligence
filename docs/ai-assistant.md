# Race engineer assistant

Ask about 77 seasons of Formula 1 in plain language. The answer comes from this project's own tables, with sources.

## How a question is answered

1. The question goes to a Claude agent with two read-only tools.
2. `search_race_knowledge` handles "what happened" questions. It runs BM25 and vector search, merges both rankings with reciprocal rank fusion and reorders the top 20 with a cross-encoder.
3. `query_gold_tables` handles "how many" and "which is the most" questions. The model writes one SQL SELECT for DuckDB.
4. The agent may call both, several times, up to 8 steps.
5. The page shows the sources, every tool call with its SQL, the time and the cost.

## Decisions

| Decision | Reason |
|---|---|
| RAG and SQL, not RAG alone | Retrieval returns five documents. "Who has the most podiums" needs all 27,631 results, so it is a query, not a search |
| One document per idea, generated from tables | Fixed-size chunks cut facts in half. Each document names its race, year and circuit, so it makes sense on its own |
| Embed inside Spark executors with `mapInPandas` | Embedding is CPU work that needs no shuffle. The first build took 182 s on 4 cores. Unchanged documents are skipped, so a rebuild with no changes takes about 7 s |
| `repartition(1)` before the write, not `coalesce(1)` | `coalesce` is a narrow step. It would pull the embedding into a single task |
| Exact vector search in NumPy, no vector database | About 5,000 vectors take under a millisecond to scan. An approximate index would lose recall and add a service |
| Local embedding and reranking models | No key, no cost per query, and search works when the language model is unavailable |
| No automatic season filter | Reading the year out of the question was tested. It lowered hit@5 without the reranker and changed nothing with it, so it was removed |

## Security

The language model writes SQL, so the SQL is treated as untrusted input:

* DuckDB runs in memory on a copy of the tables
* external access is off and the configuration is locked, so a query cannot read files, use the network or load extensions
* exactly one statement, which must be a SELECT, inside a read-only transaction
* limits of 50 rows, 5 seconds and 256 MB

The read-only transaction is there because of a real finding. `WITH x AS (DELETE FROM race_results RETURNING *) SELECT * FROM x` counts as a SELECT and passed the first version of the check. It is now one of 13 attacks in `tests/test_ai.py`.

Citations are checked in code. An id that was never retrieved is shown as not verified.

## Evaluation

**Retrieval** (`make eval-retrieval`): 68 questions, of which 23 are for tuning and 45 are held out. Relevance is a rule on metadata, and race labels are checked against the results table. CI fails when hit@5 drops below 0.85.

| Pipeline, 45 held-out questions | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|
| Keywords (BM25) | 0.42 | 0.62 | 0.53 |
| Dense vectors | 0.53 | 0.80 | 0.65 |
| Hybrid (rank fusion) | 0.58 | 0.84 | 0.69 |
| **Hybrid and reranker** | **0.80** | **0.91** | **0.85** |

One question is worth about 2 points, so read small differences with care. These documents are part of the index too, so editing them can move a score by a question.

**Agent** (`make eval-agent`): 19 questions. Expected values are computed with SQL at run time, four questions cannot be answered from the data, and a second model checks that each claim is supported by the tool outputs. This calls the Claude API and costs money, so it does not run in CI. No scores are published here until it has been run.

## Run it

```bash
pip install -r requirements-ai.txt     # Python 3.11 or newer
make test                              # no API key
make eval-retrieval                    # no API key
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
make eval-agent
```

The default model is `claude-opus-5-6`. Set `F1_AGENT_MODEL` to use another one.

For the hosted page, add `ANTHROPIC_API_KEY` to the Streamlit app secrets. Visitors are then limited to 5 questions per visit and 50 per day in total. The counters live in memory and reset when the app restarts, so also set a spend limit on the key. Visitors can use their own key instead, which is kept for the session only.

## Use it from an MCP client

```json
{
  "mcpServers": {
    "f1-race-intelligence": {
      "command": "python",
      "args": ["-m", "f1.ai.mcp_server"],
      "env": { "PYTHONPATH": "/absolute/path/to/f1-race-intelligence/src" }
    }
  }
}
```

Use the full path of the Python that has `requirements-ai.txt` installed as `command`. The server offers both tools, marked read-only, and the table schema as the resource `schema://gold`.
