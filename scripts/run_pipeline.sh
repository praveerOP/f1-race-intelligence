#!/usr/bin/env bash
# Run the whole core pipeline in order: bronze -> silver -> gold -> ML -> experiments.
# Usage:  bash scripts/run_pipeline.sh            (real Kaggle data in data/raw)
#         bash scripts/run_pipeline.sh --sample   (synthetic smoke test data)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--sample" ]; then
  python3 scripts/make_sample_data.py --out data/sample_raw
  export RAW_PATH=/opt/project/data/sample_raw
  export LAKE_PATH=/opt/project/data/lake_sample
  export RESULTS_DIR=/opt/project/results_sample
  echo "Smoke test mode: sample data, lake at data/lake_sample, results at results_sample/"
else
  if [ ! -f data/raw/lap_times.csv ]; then
    echo "data/raw/lap_times.csv not found. Run: bash scripts/download_data.sh"; exit 1
  fi
fi

bash scripts/submit.sh 01_ingest_bronze.py
bash scripts/submit.sh 02_build_silver.py
bash scripts/submit.sh 03_build_gold.py
bash scripts/submit.sh 07_build_rag_corpus.py
bash scripts/submit.sh 04_train_model.py
bash scripts/submit.sh 05_experiments.py --repeats "${REPEATS:-3}"

echo "Pipeline done. Next: bash scripts/run_scaling.sh, then make figures and make dashboard."
