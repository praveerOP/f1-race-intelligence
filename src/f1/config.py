"""Central configuration: data lake paths and analysis constants.

Every path can be overridden with an environment variable, so the same code
runs on the local Docker cluster (shared folder) or against Amazon S3
(LAKE_PATH=s3a://bucket/prefix).
"""
import os

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", _REPO_ROOT)
RAW_PATH = os.environ.get("RAW_PATH", os.path.join(PROJECT_ROOT, "data", "raw"))
LAKE_PATH = os.environ.get("LAKE_PATH", os.path.join(PROJECT_ROOT, "data", "lake"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))


def _join(*parts):
    return "/".join(p.rstrip("/") for p in parts)


def raw(table):
    """Raw CSV file exactly as downloaded from Kaggle."""
    return _join(RAW_PATH, f"{table}.csv")


def bronze(table):
    """Typed copy of the raw CSV plus ingestion metadata (Parquet)."""
    return _join(LAKE_PATH, "bronze", table)


def silver(table):
    """Cleaned, conformed, enriched tables (Parquet, lap_times partitioned by year)."""
    return _join(LAKE_PATH, "silver", table)


def gold(table):
    """Aggregated analytical tables used by the dashboard and the report."""
    return _join(LAKE_PATH, "gold", table)


def experiments(name):
    """Scratch area for the distribution experiments."""
    return _join(LAKE_PATH, "experiments", name)


def models(name):
    return _join(LAKE_PATH, "models", name)


WAREHOUSE_PATH = _join(LAKE_PATH, "warehouse")

# ---------------------------------------------------------------------------
# Analysis constants
# ---------------------------------------------------------------------------
# A lap counts as "clean" (racing pace) when it is not lap 1, not a pit in or
# out lap and is at most 107% of the race reference lap. This removes safety
# car and VSC laps.
CLEAN_LAP_THRESHOLD = float(os.environ.get("CLEAN_LAP_THRESHOLD", "1.07"))

# Cars get faster as fuel burns off. We add this many ms per lap back so that a
# stint slope measures tyre degradation and not fuel burn. Roughly 0.055 s/lap.
FUEL_CORRECTION_MS_PER_LAP = float(os.environ.get("FUEL_CORRECTION_MS_PER_LAP", "55"))

# Minimum clean laps for a stint to get a degradation slope.
MIN_STINT_LAPS = int(os.environ.get("MIN_STINT_LAPS", "5"))

# The Ergast / Kaggle dataset has lap times from 1996 and pit stops from 2011.
PIT_DATA_FIRST_YEAR = int(os.environ.get("PIT_DATA_FIRST_YEAR", "2011"))

# Pit lane time filter (ms). Longer values are red flags or penalties.
PIT_MIN_MS = 10_000
PIT_MAX_MS = 60_000

# ML split: train on seasons up to this year, test on later seasons.
TRAIN_LAST_YEAR = int(os.environ.get("TRAIN_LAST_YEAR", "2022"))
