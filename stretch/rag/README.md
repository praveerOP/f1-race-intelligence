# Stretch goal: RAG race engineer (only if time permits)

The professor's feedback says the project is graded on data distribution, not on generative AI. So RAG is not part of the core build. If the core is finished early, this is the smallest useful version.

## Plan

1. Report generation (Spark). Read the gold tables and write one short text report per race (pace ranking, stint degradation, pit stops, strategy outcome). This is a distributed `groupBy(race_id)` that builds one string per race. Store as `lake/gold/race_reports` (Parquet with columns race_id, year, circuit, text).
2. Embeddings. Embed each report with a local model (for example sentence-transformers all-MiniLM-L6-v2) or a hosted embedding API.
3. Vector store. Load the vectors into ChromaDB (local, no server needed).
4. Question answering. For a question, retrieve the top 5 reports and send them with the question to an LLM. Show the retrieved reports next to the answer so it stays grounded.
5. Exact numbers. Questions such as "fastest median pit stop in 2023" should be answered by a Spark SQL query on gold, not by the LLM.

## Why it stays a stretch

It adds two new technologies (vector DB, LLM API) and an API key, and none of it shows data distribution. Every hour spent here is an hour not spent on the experiments that are graded.
