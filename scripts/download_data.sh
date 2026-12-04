#!/usr/bin/env bash
# Download the Kaggle dataset "Formula 1 World Championship (1950 - 2024)"
# https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020
# License: CC0 Public Domain. Source data compiled from the Ergast API.
#
# Without the Kaggle CLI and token it downloads the same tables from the
# GitHub mirror TracingInsights/RaceData instead. To use Kaggle:
#   pip install kaggle
#   Kaggle website > Settings > API > Create New Token  (saves kaggle.json)
#   put it at ~/.kaggle/kaggle.json  (chmod 600)
# Manual option: download the zip from the page above and unzip into data/raw/
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="data/raw"
mkdir -p "$DEST"

REQUIRED="circuits constructors drivers races results lap_times pit_stops status"
MIRROR="https://raw.githubusercontent.com/TracingInsights/RaceData/main/data"

if command -v kaggle >/dev/null 2>&1 && [ -f "$HOME/.kaggle/kaggle.json" ]; then
  kaggle datasets download -d rohanrao/formula-1-world-championship-1950-2020 -p "$DEST" --unzip --force
else
  # Same Ergast tables, same CSV layout, CC0. No account needed.
  echo "Kaggle CLI or token not found, downloading from the GitHub mirror (TracingInsights/RaceData)"
  for t in $REQUIRED; do
    curl -sSfL -o "$DEST/$t.csv" "$MIRROR/$t.csv"
  done
fi

for t in $REQUIRED; do
  if [ ! -f "$DEST/$t.csv" ]; then
    echo "Missing $DEST/$t.csv after download"; exit 1
  fi
done

echo "Downloaded files:"
ls -lh "$DEST"/*.csv
wc -l "$DEST"/lap_times.csv "$DEST"/pit_stops.csv "$DEST"/results.csv
