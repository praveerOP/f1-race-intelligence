# F1 Race Intelligence

**Distributed Formula 1 analytics on Apache Spark.** 77 seasons of race results and 45 seasons of lap times (891,000 laps, 1982 to 2026) go into a bronze, silver and gold Parquet data lake on a multi-node Spark cluster. The pipeline produces race pace, tyre degradation, pit stop and strategy analytics, trains a Spark MLlib model, and measures how data distribution techniques (partitioning, join strategies, combiners, skew handling, bucketing, caching, scale-out) change performance.

**[Live demo: praveer-f1-race-intelligence.streamlit.app](https://praveer-f1-race-intelligence.streamlit.app)**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://praveer-f1-race-intelligence.streamlit.app)
[![Spark pipeline smoke test](https://github.com/praveerOP/f1-race-intelligence/actions/workflows/smoke.yml/badge.svg)](https://github.com/praveerOP/f1-race-intelligence/actions/workflows/smoke.yml)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.8-E25A1C?logo=apachespark&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Parquet](https://img.shields.io/badge/Apache%20Parquet-data%20lake-50ABF1?logo=apache&logoColor=white)
![Docker](https://img.shields.io/badge/Docker%20Compose-cluster-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Kafka](https://img.shields.io/badge/Apache%20Kafka-streaming%20(stretch)-231F20?logo=apachekafka&logoColor=white)

Course project for CS-GY 6513 Big Data (NYU Tandon, Fall 2026) 

## Highlights

- **Medallion data lake:** raw Ergast CSVs become typed bronze Parquet, cleaned silver tables (lap times partitioned by season) and gold analytics tables.
- **Runs on a real cluster:** Spark standalone with 1 master and 2 workers in Docker Compose. The same code runs against Amazon S3 by changing one variable.
- **7 controlled distribution experiments:** partition pruning, broadcast vs sort-merge vs shuffle-hash joins, shuffle partition tuning, skew (salting and AQE), map-side combiners, caching and bucketing. Each records the median time plus Spark stage metrics.
- **Scaling study:** strong scaling and data-size scaling on 1, 2 and 4 executor cores.
- **Distributed ML:** a Spark MLlib gradient-boosted trees model for lap pace and tyre degradation, compared with a baseline.
- **RAG race engineer:** ask questions in plain language. A Claude agent chooses between hybrid search over 5,353 generated race reports and guarded SQL on the gold tables, and cites its sources. Embeddings are computed in parallel inside the Spark executors.
- **Measured retrieval:** on held-out questions, hybrid search with a reranker puts a right document first 80% of the time, against 44% for keyword search.
- **MCP server:** the same two tools work in Claude Desktop, Claude Code, Cursor or any other MCP client.
- **Interactive dashboard:** a Streamlit app covering race pace, tyre degradation, pit stops, strategy, the ML model and the experiment results.
- **Streaming (stretch):** live lap replay through Kafka into Spark Structured Streaming.

## Tech stack

| Layer | Technologies |
|---|---|
| Processing | Apache Spark 3.5.8 (PySpark, Spark SQL, DataFrames), Java 17 |
| Machine learning | Spark MLlib (GBTRegressor, Pipelines, TrainValidationSplit) |
| GenAI | Claude (Anthropic SDK tool runner), RAG, bge-small embeddings and MiniLM reranker (ONNX, local), BM25, Model Context Protocol |
| Storage | Apache Parquet data lake, partitioned and bucketed tables, optional Amazon S3 (`s3a://`) |
| Streaming (stretch) | Apache Kafka 3.8 (KRaft), Spark Structured Streaming, kafka-python |
| Analysis and visuals | DuckDB, pandas, NumPy, PyArrow, Matplotlib, Streamlit |
| Infrastructure | Docker, Docker Compose, Make, Bash |
| Data | Ergast Formula 1 tables, 1950 to 2026 (Kaggle dataset or its GitHub mirror, CC0) |
| CI and hosting | GitHub Actions, Streamlit Community Cloud |

## Quickstart

Needs Docker Desktop with at least 6 GB of memory.

```bash
git clone https://github.com/praveerOP/f1-race-intelligence.git
cd f1-race-intelligence
make up        # build images, start the Spark master and 2 workers (UI: http://localhost:8080)
make smoke     # end-to-end test on synthetic sample data (writes data/lake_sample)
make data      # download the F1 CSVs (Kaggle CLI if set up, otherwise the GitHub mirror)
make pipeline  # bronze, silver, gold, ML model and experiments on the real data
make dashboard # http://localhost:8501
```

See [How to run](#how-to-run) for the scaling study, single stages, streaming and S3.

## Screenshots

| Race pace | Tyre degradation |
|---|---|
| ![Race pace](docs/images/race_pace.png) | ![Tyre degradation](docs/images/tyre_degradation.png) |
| **ML model** | **Distribution experiments** |
| ![ML model](docs/images/ml_model.png) | ![Distribution experiments](docs/images/experiments.png) |

## Results

Measured on the Docker cluster (2 workers, 4 executor cores) with the full dataset: 891,467 laps, 23,014 pit stops and 1,172 races. Times are medians of 3 runs.

| Experiment | Result |
|---|---|
| E1 partition pruning | Partitioning by season cut the data scanned for a one-season query from **5.7 MB to 0.14 MB (40x less)**. Time is about the same at this size. |
| E2 join strategy | A broadcast join shuffled **0.02 MB vs 5.2 MB** for sort-merge, and ran in 0.25 s vs 0.33 s. |
| E3 shuffle partitions | Fastest at **8 partitions (0.20 s)**, about 2x the cores. 800 partitions took 0.99 s (5x slower) from scheduling overhead. |
| E5 map-side combiners | `groupByKey` shuffled **3.58 MB**, while `reduceByKey` and `aggregateByKey` shuffled **0.011 MB (about 300x less)**. |
| E6 caching | Three follow-up queries dropped from **0.57 s to 0.21 s** once the table was cached. |
| E7 bucketing | Bucketing both tables by (race, driver) removed **both shuffle exchanges** from the join plan (8.6 MB shuffled down to 0). |
| Scaling | On the x16 dataset (6.0M rows), 4 cores ran **1.43x faster** than 1 core (5.54 s to 3.87 s). On the x1 data, more cores were slower: fixed overhead dominates small inputs. |
| ML model | The GBT lap-pace model (train up to 2022, test 2023 onwards) reached RMSE 1.84 vs **1.80 for the mean baseline**. It does not beat the baseline yet, so the features need more work. |

Full numbers, physical plans and figures: `results/experiments.json`, `results/scaling.csv` and `results/figures/`. A copy is committed in [`snapshot/results`](snapshot/results).

## Race engineer assistant (RAG and agent)

```mermaid
flowchart LR
    G[(gold + silver)] -->|07 render text,<br/>embed in executors| D[(rag_documents<br/>5,353 docs)]
    Q[Question] --> A{Claude agent}
    A -->|search_race_knowledge| H[BM25 + vectors<br/>rank fusion<br/>cross-encoder rerank]
    D --> H --> A
    A -->|query_gold_tables| SQL[DuckDB<br/>read-only sandbox]
    G --> SQL --> A
    A --> R[Answer with<br/>checked citations]
    M[Any MCP client] -.-> H
    M -.-> SQL
```

Retrieval quality on 45 held-out questions (`make eval-retrieval`, no API key needed):

| Pipeline | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|
| BM25 keywords | 0.44 | 0.64 | 0.55 |
| Dense vectors | 0.56 | 0.78 | 0.66 |
| Hybrid (rank fusion) | 0.62 | 0.82 | 0.71 |
| **Hybrid + rerank** | **0.80** | **0.93** | **0.86** |

With 45 questions the uncertainty is real: the 95% interval for the best hit@5 is 0.84 to 1.00.

Without an API key the page works as a semantic search engine. Design decisions, security model, evaluation and MCP setup are in [docs/ai-assistant.md](docs/ai-assistant.md).

## Hosted dashboard

The dashboard runs without Spark from a committed snapshot of the pipeline outputs (`snapshot/`: all gold tables, results and figures, plus lap-by-lap data from 2018 on). To refresh it after a new pipeline run:

```bash
make snapshot   # copies data/lake/gold, recent silver laps and results/ into snapshot/
```

Live at https://praveer-f1-race-intelligence.streamlit.app (redeploys on every push to main). To deploy your own copy on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repo with main file `dashboard/app.py`. It installs `dashboard/requirements.txt`, which needs no Spark.

---

## Dataset

**Formula 1 World Championship** on Kaggle by Vopani (Rohan Rao).
Link: https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020
License: CC0 Public Domain. The data is compiled from the Ergast motor racing database, which is the standard historical F1 source. The TracingInsights RaceData repository named in our proposal publishes the same Ergast table layout, so it can be used as a mirror. The results above use that mirror (github.com/TracingInsights/RaceData, updated through the 2026 season), and `make data` falls back to it when the Kaggle CLI is not set up.

Tables we use:

| File | Rows (approx.) | Content | Role |
|---|---|---|---|
| lap_times.csv | ~891,000 | every lap of every driver since 1982 (since 1996 in the Kaggle version) | main fact table |
| pit_stops.csv | ~23,000 | pit stops since 1994 (since 2011 in the Kaggle version) | fact |
| results.csv | ~28,000 | final result of every driver in every race | fact |
| races.csv | ~1,170 | race, season, round, circuit, date | dimension |
| drivers.csv | ~885 | driver names and codes | dimension |
| constructors.csv | ~210 | team names | dimension |
| circuits.csv | ~77 | circuit names and locations | dimension |
| status.csv | ~140 | finish status (Finished, Engine, +1 Lap ...) | dimension |

The exact counts are written to `results/bronze_report.json` when the pipeline runs. Use those numbers in the report.

**Is it big enough?** The raw files are small (tens of MB). That is fine for learning, but distribution effects only show at larger sizes. So `jobs/06_scaling_job.py` builds scaled copies of lap_times (x1, x4, x16 and more, about 6 million rows at x16) inside Spark and the scaling study runs on those. This is a standard way to do weak scaling tests, and the README and report say clearly that the scaled rows are replicas.

---

## System design

### Architecture

```mermaid
flowchart LR
    K[Kaggle CSVs<br/>data/raw] -->|01 ingest| B[(Bronze<br/>typed Parquet)]
    B -->|02 clean, broadcast joins,<br/>stint logic| S[(Silver<br/>lap_times partitioned by year<br/>+ dims and facts)]
    S -->|03 groupBy, windows,<br/>percentile sketches| G[(Gold<br/>analytics tables)]
    S -->|04 MLlib GBT| M[(Model +<br/>predictions)]
    S -->|05 experiments E1..E7| R[results/*.json]
    S -->|06 scaled copies x1..x16| R
    G --> D[Streamlit dashboard]
    M --> D
    R --> P[report figures] --> D
    S -.stretch.-> KF[Kafka topic f1.laps<br/>6 partitions] -.-> SS[Structured Streaming] -.-> L[(lake/stream)]
```

### Cluster

All services run in Docker Compose. The project folder is mounted at `/opt/project` in every container, so the driver and every executor see the same data lake path, which is how a shared file system (HDFS or S3) behaves.

| Container | Role | Resources | UI |
|---|---|---|---|
| spark-master | standalone cluster manager, also runs the driver | 1 GB driver | http://localhost:8080 (master), http://localhost:4040 (running job) |
| spark-worker-1 | executors | 2 cores, 2 GB | http://localhost:8081 |
| spark-worker-2 | executors | 2 cores, 2 GB | http://localhost:8082 |
| dashboard | Streamlit, report figures | small | http://localhost:8501 |
| kafka (stretch) | KRaft single broker | small | port 9092 |

Jobs are submitted with `--executor-cores 1 --total-executor-cores N`. With N = 4 Spark starts 4 one core executors spread over both workers. The scaling study changes N to 1, 2 and 4.

Image: official Apache Spark image `spark:3.5.8-scala2.12-java17-python3-ubuntu` plus numpy, pandas and pyarrow.

### Data lake layout

```
data/lake/
├── bronze/<table>/                typed copy of each CSV + _source_file, _ingested_at
├── silver/
│   ├── dim_races/ dim_drivers/ dim_constructors/ dim_circuits/
│   ├── fact_results/ fact_pit_stops/
│   └── lap_times/year=1982/ ... year=2026/     one folder per season
├── gold/
│   ├── driver_race_pace/  stint_degradation/  circuit_degradation/
│   ├── pit_stop_summary/  strategy_by_circuit/  driver_season_summary/
│   └── ml_test_predictions/  ml_deg_curves/
├── models/lap_pace_gbt/
├── experiments/                   flat copy, scaled copies (x1, x4, x16)
└── warehouse/                     bucketed tables for experiment E7
```

Why three layers: bronze keeps the raw data untouched so we can always rebuild. Silver is the single clean version everybody queries. Gold holds small precomputed answers, so the dashboard never has to run Spark.

### Silver lap_times (main table)

| Column | Meaning |
|---|---|
| race_id, driver_id, constructor_id, circuit_id, year | keys (year is the partition column) |
| lap, position, lap_ms | raw lap data |
| race_median_ms | median racing lap of that race (reference pace) |
| pace_delta_pct | percent slower than the reference |
| fuel_corr_ms | lap_ms + 55 ms x (lap - 1). Removes the fuel burn effect so slopes show tyre wear |
| stint, stint_start_lap, lap_in_stint | stint number and tyre age, derived from pit stop laps (2011 onwards) |
| is_pit_in, is_pit_out | pit lane laps |
| is_clean | not lap 1, not a pit lap, and at most 107% of the reference (removes safety car laps) |
| lap_frac, race_laps, grid | race progress and starting slot |

Tyre compound is not in the Ergast data, so degradation is measured per stint, not per compound.

### Data distribution techniques used and measured

| Technique (course topic) | Where in the code | What we measure |
|---|---|---|
| Horizontal partitioning of storage, partition pruning | 02 writes `partitionBy("year")`. E1 | bytes scanned and time, partitioned vs flat |
| Columnar storage, projection and predicate pushdown | Parquet everywhere | input bytes in E1 |
| Hash partitioning and the shuffle | 03 groupBy, E3 | time and task count for 2 to 800 shuffle partitions |
| Broadcast hash join vs sort merge join vs shuffle hash join | 02 broadcasts every dimension. E2 | time, shuffle bytes, physical plan |
| MapReduce combiners (map side aggregation) | 03 stint slopes from algebraic sums. E5 | shuffle bytes: groupByKey vs reduceByKey vs aggregateByKey vs DataFrame |
| Data skew, salting, Adaptive Query Execution | E4 | partition imbalance (max/mean rows) and time: plain vs salted vs AQE skew join |
| Bucketing (pre shuffled storage) | E7 | number of Exchange (shuffle) nodes in the plan and time |
| In memory caching / persistence | 01 caches parsed CSV. E6 | time of 3 queries with and without persist |
| Approximate distributed algorithms | 03 `percentile_approx` (mergeable quantile sketches) | used for medians and p90 |
| Window functions partitioned by key | 03 ranking per race and per season | |
| Distributed ML (tree aggregation) | 04 MLlib GBT, TrainValidationSplit parallelism=2 | RMSE vs baseline |
| Scale out | 06 + `run_scaling.sh` | strong scaling (speedup on 1, 2, 4 cores) and data size scaling |
| Partitioned log, parallel consumers (stretch) | Kafka topic with 6 partitions keyed by driver | messages per partition |

Every measurement records the median of several runs plus Spark stage metrics (input bytes, shuffle read and write bytes, tasks) taken from the Spark REST API, the same numbers the Spark UI shows.

---

## Files: what, how and when

Run order is the number in the job name. "When" says when you run it or when it runs.

### Pipeline jobs (`jobs/`)

| File | What it does | How it does it | When |
|---|---|---|---|
| `01_ingest_bronze.py` | Reads the 8 CSVs, casts columns, adds `_source_file` and `_ingested_at`, writes bronze Parquet, counts cast failures | Columns are read as strings and cast by name, so column order or extra columns in new dataset versions do not break it. Parsed data is cached and reused for the write and the quality counters | First. Rerun after a new download |
| `02_build_silver.py` | Builds dimension and fact tables and the enriched lap_times table | Broadcast joins for all small tables, stints from a broadcast array of pit laps with Spark higher order functions (no UDF, no shuffle), one shuffle for the race reference lap, `repartition("year")` + `partitionBy("year")` so each season is one well sized file | After 01 |
| `03_build_gold.py` | Builds 6 gold tables: driver_race_pace, stint_degradation, circuit_degradation, pit_stop_summary, strategy_by_circuit, driver_season_summary | groupBy aggregations with map side partial aggregation, percentile sketches, window ranks, least squares slope from mergeable sums (n, Σx, Σy, Σxy, Σx²) | After 02 |
| `04_train_model.py` | Trains a GBT regressor that predicts lap pace from tyre age, stint, race progress, grid, season, circuit and team. Saves model, test predictions, degradation curves and metrics | Spark MLlib Pipeline (StringIndexer, VectorAssembler, GBTRegressor). Train on seasons up to 2022, test on 2023 onwards. Compared with a mean baseline. `--tune` adds TrainValidationSplit with parallelism 2 | After 02 |
| `05_experiments.py` | Runs experiments E1 to E7 and saves `results/experiments.json` | AQE off and auto broadcast off so plans are exactly what each variant asks for. Each variant runs `--repeats` times. Use `--only E1,E4` to rerun some | After 03 |
| `06_scaling_job.py` | Builds a scaled copy (xN) of lap_times once, then times the core workload and appends a row to `results/scaling.csv` | Replication is a distributed crossJoin with a broadcast range. Generation time is not counted | After 02, through `scripts/run_scaling.sh` |
| `07_build_rag_corpus.py` | Renders race, season and circuit reports and embeds them. Unchanged documents keep their vector | `collect_list` per race, `mapInPandas` runs the embedding model inside the executors | After 03 |

### Shared library (`src/f1/`)

| File | What | When |
|---|---|---|
| `config.py` | All paths (raw, bronze, silver, gold, models, experiments) and constants (107% rule, fuel correction, minimum stint laps, train split year). Paths come from env vars, so local folder or S3 works | Imported by every job |
| `spark_session.py` | Builds the SparkSession with shared settings: AQE, Kryo, Snappy, shuffle partitions, warehouse dir, S3 settings when needed | Start of every job |
| `schemas.py` | Column names and types per CSV | Used by 01 |
| `metrics.py` | `measure()` timing with job groups, Spark REST stage metrics, physical plan text, JSON result files | Used by 05 and 06 |

### Scripts (`scripts/`)

| File | What | When |
|---|---|---|
| `download_data.sh` | Downloads and unzips the Kaggle dataset into `data/raw` and checks the 8 files | Once, before the pipeline |
| `make_sample_data.py` | Writes small synthetic CSVs with the exact Kaggle layout (36 races, about 26,000 laps) | For a quick smoke test before the real data is in place |
| `submit.sh` | Wraps `spark-submit` inside the master container with the right master URL, cores, memory, env vars and packages (hadoop-aws for S3, Kafka connector for streaming) | Called for every job |
| `run_pipeline.sh` | Runs 01 to 05 in order. `--sample` runs on the synthetic data into a separate lake | Main entry point |
| `run_scaling.sh` | Runs 06 for every scale factor and core count (default scales 1 4 16, cores 1 2 4) | After the pipeline |

### Presentation and report

| File | What | When |
|---|---|---|
| `report/plot_results.py` | Makes black and grey PNG figures for every experiment and both scaling plots into `results/figures/` | After 05 and 06 |
| `dashboard/app.py` | Streamlit app with pages: Overview, Race pace, Tyre degradation, Pit stops, Strategy, ML model, Distribution experiments | Demo and presentation |

### Infrastructure

| File | What |
|---|---|
| `docker-compose.yml` | Spark master, 2 workers, dashboard, and Kafka under the `streaming` profile |
| `docker/spark/Dockerfile` | Official Spark 3.5.8 image plus Python libraries |
| `docker/dashboard/Dockerfile` | Python 3.11 with Streamlit, pandas, pyarrow, matplotlib |
| `.env.example` | Lake path, worker size, shuffle partitions, cores, AWS keys for S3 mode |
| `Makefile` | Short commands for everything (`make help`) |

### Stretch (`stretch/`)

| File | What | How | When |
|---|---|---|---|
| `streaming/producer.py` | Replays one race into Kafka topic `f1.laps` at N times real speed | Topic has 6 partitions, messages keyed by driver_id so each driver stays ordered in one partition | Only if time permits |
| `streaming/stream_job.py` | Structured Streaming job with rolling 5 minute pace windows per driver and live messages per partition | Each Kafka partition is one Spark task. Watermark of 2 minutes lets Spark drop old state and append results to Parquet | Run before the producer |

---

## How to run

### Requirements

* Docker Desktop with at least 6 GB memory for Docker (Settings > Resources)
* Python 3 on your laptop (only for the sample generator and the Kaggle CLI)
* A Kaggle account and API token for the download (or download the zip by hand)

### Steps

```bash
# 0. one time setup
cp .env.example .env
make up                      # builds the image and starts master + 2 workers
                             # check http://localhost:8080 shows 2 workers, 4 cores

# 1. quick smoke test on synthetic data (about 3 to 5 minutes)
make smoke                   # writes data/lake_sample and results_sample/

# 2. real data
pip install kaggle           # and put kaggle.json in ~/.kaggle/
make data                    # downloads into data/raw

# 3. full pipeline (bronze, silver, gold, ML, experiments)
make pipeline

# 4. scalability study (takes the longest, about 20 to 40 minutes)
make scaling
#    bigger run: SCALES="1 4 16 32" make scaling

# 5. figures and dashboard
make figures                 # results/figures/*.png
make dashboard               # http://localhost:8501

# single stages
make bronze | make silver | make gold | make ml | make experiments
bash scripts/submit.sh 05_experiments.py --only E4 --repeats 5
```

Without Docker (single machine, local mode) you can also run the jobs directly. This is slower to set up and does not show multiple workers, so use it only for debugging:

```bash
pip install -r requirements.txt     # needs Java 17
export PYTHONPATH=src
python jobs/01_ingest_bronze.py     # and so on, in order
```

### Stretch: streaming

```bash
make stream-up                              # start Kafka
make stream-job                             # terminal 1, runs for 10 minutes
make stream-producer YEAR=2023 ROUND=1      # terminal 2
```

### Using Amazon S3 instead of the local folder

Set in `.env`:

```
LAKE_PATH=s3a://your-bucket/f1-lake
RAW_PATH=s3a://your-bucket/f1-raw
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
```

Upload `data/raw/*.csv` to the RAW_PATH prefix, then `docker compose up -d --force-recreate` and run the pipeline. `submit.sh` adds the hadoop-aws package automatically. The dashboard reads the local lake only, so for the demo keep a local run as well. Full deployment steps can be added later.

---

## Experiments: what each one shows

| ID | Question | Variants | Expected result to discuss |
|---|---|---|---|
| E1 | Does partitioning by season help? | lap_times partitioned by year vs the same data in 16 flat files | partitioned version reads one folder, much fewer bytes, faster. The plan shows `PartitionFilters: [... year = ...]` |
| E2 | Which join strategy is best for fact x dimension? | broadcast hash, sort merge, shuffle hash | broadcast has zero shuffle of the big table and wins. Sort merge shuffles both sides |
| E3 | How many shuffle partitions? | 2, 4, 8, 16, 32, 64, 200, 800 | U shape: too few partitions leave cores idle, too many add scheduling overhead. Best near 2 to 4 x cores |
| E4 | What does skew do and how do we fix it? | plain sort merge on a hot key, salted key (16 salts), AQE skew join | plain has one huge partition (high max/mean). Salting spreads it out. AQE splits it automatically (`skew=true` in the plan) |
| E5 | Why combiners matter (MapReduce) | groupByKey, reduceByKey, aggregateByKey, DataFrame avg | groupByKey shuffles every value. The others shuffle one partial per key per partition, so shuffle bytes drop by orders of magnitude |
| E6 | When is caching worth it? | 3 queries without cache vs with persist | cache costs once, then later queries are faster |
| E7 | Can storage layout remove a shuffle? | normal join vs both tables bucketed by (race_id, driver_id) | bucketed plan has 0 Exchange nodes instead of 2 |
| Scaling | Does it scale out? | x1, x4, x16 data on 1, 2, 4 cores | speedup closer to ideal for bigger data. Small data is dominated by fixed overhead |

E4 note: the natural skew of the data (some drivers have far more laps than others) is reported first. To make the effect clear on laptop sized data the busiest driver's laps are copied 20 times (an injected hot key). The report must say this.

Results to quote are in `results/experiments.json` (with plans), `results/scaling.csv` and `results/figures/`.

---

## Troubleshooting

* **Workers do not show up in the master UI.** `docker compose logs spark-worker-1`. Usually Docker memory is too low.
* **Job stuck at "Initial job has not accepted any resources".** CORES is larger than the free cores. Use `CORES=4` or less, and make sure no other job is running.
* **OutOfMemoryError in the scaling job.** Use smaller scales (`SCALES="1 4 8"`) or `EXECUTOR_MEMORY=1500m` with `WORKER_MEMORY=3g`.
* **Port already in use.** Change the left side of the port mapping in `docker-compose.yml`.
* **Experiment metrics show 0 bytes.** The Spark REST API was not reachable. Times are still valid. Check http://localhost:4040 while a job runs.
* **Apple Silicon.** The official Spark image has arm64 builds, so it runs natively.

---

## Limitations

* Tyre compound is not in the Ergast data, so degradation is per stint, not per compound.
* Stints, tyre degradation and strategy cover 2011 onwards, where pit stop data is complete. Lap pace covers 1982 onwards.
* The assistant only knows this dataset. It has no tyre compounds, weather, telemetry or qualifying times, and points exclude sprint races.
* Pit stop time in the data is pit lane time, not the stationary time shown on TV.
* The fuel correction (55 ms per lap) is a common rule of thumb, not a measured value per car.
* Scaled datasets are replicas with a small random jitter. They test the system, not F1 insight.
