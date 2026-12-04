#!/usr/bin/env bash
# Download the Kaggle dataset "Formula 1 World Championship (1950 - 2024)"
# https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020
# License: CC0 Public Domain. Source data compiled from the Ergast API.
#
# Needs the Kaggle CLI and an API token:
#   pip install kaggle
#   Kaggle website > Settings > API > Create New Token  (saves kaggle.json)
#   put it at ~/.kaggle/kaggle.json  (chmod 600)
# Manual option: download the zip from the page above and unzip into data/raw/
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="data/raw"
mkdir -p "$DEST"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI not found. Install with: pip install kaggle"
  echo "Or download manually from the Kaggle page and unzip into $DEST"
  exit 1
fi

kaggle datasets download -d rohanrao/formula-1-world-championship-1950-2020 -p "$DEST" --unzip --force

REQUIRED="circuits constructors drivers races results lap_times pit_stops status"
for t in $REQUIRED; do
  if [ ! -f "$DEST/$t.csv" ]; then
    echo "Missing $DEST/$t.csv after download"; exit 1
  fi
done

echo "Downloaded files:"
ls -lh "$DEST"/*.csv
wc -l "$DEST"/lap_times.csv "$DEST"/pit_stops.csv "$DEST"/results.csv
