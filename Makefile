# F1 Race Intelligence: shortcuts. Run `make help` for the list.
.PHONY: help up down build data sample smoke bronze silver gold ml experiments pipeline scaling figures dashboard stream-up stream-job stream-producer snapshot rag eval-retrieval eval-agent mcp test clean-lake logs

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | sed 's/:.*## /\t/'

build: ## build the Spark and dashboard images
	docker compose build

up: ## start Spark master + 2 workers
	docker compose up -d --build spark-master spark-worker-1 spark-worker-2
	@echo "Spark master UI: http://localhost:8080"

down: ## stop everything
	docker compose --profile streaming down

logs: ## follow cluster logs
	docker compose logs -f spark-master spark-worker-1 spark-worker-2

data: ## download the Kaggle dataset into data/raw
	bash scripts/download_data.sh

sample: ## create synthetic sample CSVs in data/sample_raw
	python3 scripts/make_sample_data.py --out data/sample_raw

smoke: ## full pipeline on the synthetic sample (quick end to end test)
	REPEATS=1 bash scripts/run_pipeline.sh --sample

bronze: ## stage 1 raw CSV -> bronze Parquet
	bash scripts/submit.sh 01_ingest_bronze.py

silver: ## stage 2 bronze -> silver (partitioned lap_times)
	bash scripts/submit.sh 02_build_silver.py

gold: ## stage 3 silver -> gold analytics
	bash scripts/submit.sh 03_build_gold.py

ml: ## stage 4 train the MLlib model
	bash scripts/submit.sh 04_train_model.py

rag: ## stage 7 build and embed the RAG corpus
	bash scripts/submit.sh 07_build_rag_corpus.py

experiments: ## stage 5 distribution experiments E1..E7
	bash scripts/submit.sh 05_experiments.py --repeats 3

pipeline: ## stages 1 to 5 and 7 in order
	bash scripts/run_pipeline.sh

scaling: ## stage 6 scale x cores grid
	bash scripts/run_scaling.sh

figures: ## build report figures from results/
	docker compose run --rm --no-deps dashboard python report/plot_results.py

dashboard: ## start the Streamlit dashboard on http://localhost:8501
	docker compose up -d --build dashboard
	@echo "Dashboard: http://localhost:8501"

eval-retrieval: ## score the retrieval pipeline on the golden set (no API key)
	PYTHONPATH=src python3 eval/run_retrieval_eval.py

eval-agent: ## score the agent end to end (calls the Claude API, costs money)
	PYTHONPATH=src python3 eval/run_agent_eval.py

mcp: ## serve the data to MCP clients over stdio
	PYTHONPATH=src python3 -m f1.ai.mcp_server

test: ## unit tests of the AI layer (no API key)
	python3 -m pytest -q tests

snapshot: ## copy gold tables + results into snapshot/ for the hosted dashboard
	bash scripts/make_snapshot.sh

stream-up: ## stretch: start Kafka
	docker compose --profile streaming up -d kafka

stream-job: ## stretch: start the Structured Streaming consumer (10 min)
	SPARK_PACKAGES=org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8 bash scripts/submit.sh stretch/streaming/stream_job.py --timeout 600

stream-producer: ## stretch: replay a race into Kafka (YEAR=2023 ROUND=1)
	docker compose exec spark-master python3 /opt/project/stretch/streaming/producer.py --year $${YEAR:-2023} --round $${ROUND:-1}

clean-lake: ## delete the generated data lake and results
	rm -rf data/lake data/lake_sample results/* results_sample
