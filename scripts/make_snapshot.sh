#!/usr/bin/env bash
# Copy the pipeline outputs the dashboard needs into snapshot/, so the
# dashboard can be hosted without Spark (Streamlit Community Cloud).
# Usage:  bash scripts/make_snapshot.sh          (after make pipeline / scaling / figures)
#         SNAPSHOT_FROM_YEAR=2018 bash scripts/make_snapshot.sh
set -euo pipefail
cd "$(dirname "$0")/.."

FROM_YEAR="${SNAPSHOT_FROM_YEAR:-2018}"
LAKE="data/lake"
OUT="snapshot"

if [ ! -d "$LAKE/gold" ] || [ ! -f results/bronze_report.json ]; then
  echo "Run the pipeline first (make pipeline)."; exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT/lake/silver/lap_times" "$OUT/results"

# Gold analytics tables (small, all seasons).
cp -R "$LAKE/gold" "$OUT/lake/gold"

# Silver lap_times only for recent seasons, to keep the repo small.
for dir in "$LAKE"/silver/lap_times/year=*; do
  year="${dir##*=}"
  if [ "$year" -ge "$FROM_YEAR" ]; then
    cp -R "$dir" "$OUT/lake/silver/lap_times/"
  fi
done

# Reports, experiment results, scaling numbers and figures.
cp results/*.json "$OUT/results/"
[ -f results/scaling.csv ] && cp results/scaling.csv "$OUT/results/"
[ -d results/figures ] && cp -R results/figures "$OUT/results/figures"

# Spark bookkeeping files are not needed by pandas.
find "$OUT" \( -name "_SUCCESS" -o -name ".*.crc" \) -delete

du -sh "$OUT"
echo "Snapshot written to $OUT/ (lap_times from $FROM_YEAR onwards)"
