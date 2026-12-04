#!/usr/bin/env bash
# Submit one PySpark job to the Docker Spark cluster.
# Usage:  bash scripts/submit.sh 02_build_silver.py [job args]
# Env:    CORES (total executor cores, default 4), EXECUTOR_MEMORY (default 1g),
#         LAKE_PATH, RAW_PATH, RESULTS_DIR, SHUFFLE_PARTITIONS, SPARK_PACKAGES
set -euo pipefail
cd "$(dirname "$0")/.."

# Load .env but never override variables that are already set in the shell
# (run_pipeline.sh --sample exports its own paths).
if [ -f .env ]; then
  while IFS='=' read -r key value || [ -n "$key" ]; do
    key="$(echo "$key" | tr -d '[:space:]')"
    if [ -z "$key" ] || [ "${key:0:1}" = "#" ]; then continue; fi
    if [ -z "${!key:-}" ]; then export "$key=$value"; fi
  done < .env
fi

if [ $# -lt 1 ]; then
  echo "usage: $0 <job.py> [args]"; exit 1
fi
JOB="$1"; shift

# Jobs live in jobs/, stretch jobs can be given with their relative path.
if [ -f "jobs/$JOB" ]; then
  JOB_PATH="/opt/project/jobs/$JOB"
elif [ -f "$JOB" ]; then
  JOB_PATH="/opt/project/$JOB"
else
  echo "job not found: $JOB"; exit 1
fi

CORES="${CORES:-4}"
LAKE_PATH="${LAKE_PATH:-/opt/project/data/lake}"
RAW_PATH="${RAW_PATH:-/opt/project/data/raw}"
RESULTS_DIR="${RESULTS_DIR:-/opt/project/results}"
SHUFFLE_PARTITIONS="${SHUFFLE_PARTITIONS:-16}"

PKGS="${SPARK_PACKAGES:-}"
if [[ "$LAKE_PATH" == s3a://* || "$RAW_PATH" == s3a://* ]]; then
  # Hadoop 3.3.4 matches the Hadoop client bundled with Spark 3.5.x
  PKGS="${PKGS:+$PKGS,}org.apache.hadoop:hadoop-aws:3.3.4"
fi

echo ">>> spark-submit $JOB  (cores=$CORES, lake=$LAKE_PATH)"
START=$(date +%s)

docker compose exec -T \
  -e LAKE_PATH="$LAKE_PATH" \
  -e RAW_PATH="$RAW_PATH" \
  -e RESULTS_DIR="$RESULTS_DIR" \
  -e SHUFFLE_PARTITIONS="$SHUFFLE_PARTITIONS" \
  spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --deploy-mode client \
  --conf spark.driver.host=spark-master \
  --conf spark.driver.bindAddress=0.0.0.0 \
  --conf spark.jars.ivy=/tmp/.ivy2 \
  --driver-memory 1g \
  --executor-memory "${EXECUTOR_MEMORY:-1g}" \
  --executor-cores 1 \
  --total-executor-cores "$CORES" \
  ${PKGS:+--packages "$PKGS"} \
  "$JOB_PATH" "$@"

echo "<<< $JOB finished in $(( $(date +%s) - START )) s"
