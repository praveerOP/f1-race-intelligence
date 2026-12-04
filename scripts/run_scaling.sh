#!/usr/bin/env bash
# Scalability grid: every scale factor x every core count.
# Usage:  bash scripts/run_scaling.sh
#         SCALES="1 4 16 32" CORES_LIST="1 2 4" bash scripts/run_scaling.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SCALES="${SCALES:-1 4 16}"
CORES_LIST="${CORES_LIST:-1 2 4}"

for scale in $SCALES; do
  for cores in $CORES_LIST; do
    CORES="$cores" bash scripts/submit.sh 06_scaling_job.py --scale "$scale" --repeats "${REPEATS:-2}"
  done
done

echo "Scaling results appended to results/scaling.csv"
