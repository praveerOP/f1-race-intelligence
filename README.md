# F1 Race Intelligence

Ask anything about 77 seasons of Formula 1. Built on an Apache Spark data lake, with a RAG assistant that shows its sources.

[![Live demo](https://img.shields.io/badge/Live%20demo-E10600?style=flat&logo=streamlit&logoColor=white)](https://praveer-f1-race-intelligence.streamlit.app)
[![CI](https://github.com/praveerOP/f1-race-intelligence/actions/workflows/smoke.yml/badge.svg)](https://github.com/praveerOP/f1-race-intelligence/actions/workflows/smoke.yml)

![The assistant finds a race from a description](docs/images/ask.png)

## What it does

- **Data platform.** Spark jobs turn raw CSVs into a bronze, silver and gold Parquet lake on a two-worker cluster: 891,000 laps from 45 seasons and results from 77.
- **Race engineer.** A Claude agent chooses between hybrid search over 5,300 race reports and read-only SQL, and cites every document it uses. Without an API key the page still works as semantic search.
- **MCP server.** The same two tools work in Claude Desktop, Claude Code, Cursor and other MCP clients.
- **Measured, not guessed.** Seven Spark experiments, a scaling study, and a retrieval test set that gates every push.

## How it works

```mermaid
flowchart LR
    CSV[Ergast CSVs] --> B[(Bronze)] --> S[(Silver)] --> G[(Gold)]
    G -->|embed on Spark| D[(Documents)]
    D --> H[Keywords + vectors<br/>+ reranker]
    G --> Q[Read-only SQL]
    H --> A{Agent}
    Q --> A
    A --> UI[Dashboard]
    H -.-> M[MCP clients]
    Q -.-> M
```

## Results

| | Before | After |
|---|---|---|
| First search result is right (45 held-out questions) | 42% with keywords | **80%** with hybrid search and reranking |
| Data read for one season | 5.7 MB | **0.14 MB** with partition pruning |
| Shuffle for an average per driver | 3.58 MB | **0.011 MB** with map-side combiners |
| Shuffles in a repeated join | 2 | **0** with bucketing |
| 6M rows, 1 core to 4 cores | 5.5 s | **3.9 s** |

The lap pace model (Spark MLlib) does not beat a simple average yet: error 1.84% against 1.80%. Tyre compound, traffic and weather are not in the data.

![Race page with podium and pace in team colours](docs/images/races.png)

## Run it

Needs Docker Desktop with 6 GB of memory.

```bash
make up         # Spark master and two workers
make data       # download the CSVs
make pipeline   # lake, search index, model and experiments
make dashboard  # http://localhost:8501
```

Only the assistant, without Spark (Python 3.11 or newer):

```bash
pip install -r requirements-ai.txt
streamlit run dashboard/app.py
```

## Stack

Apache Spark, Parquet, MLlib · Claude, RAG, Model Context Protocol, ONNX embeddings, DuckDB · Streamlit, Docker, GitHub Actions

## More

- [Assistant: design, security, evaluation, MCP setup](docs/ai-assistant.md)
- [Architecture: data, jobs, experiments, limitations](docs/architecture.md)

Data: Ergast Formula 1 tables (CC0). Started as a course project for CS-GY 6513 Big Data at NYU Tandon, Fall 2026. Unofficial, not associated with Formula 1.
