"""Find the gold tables without Spark: a local lake first, else the committed snapshot."""
import os

ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))


def gold_dir():
    local = os.path.join(os.environ.get("LAKE_PATH", os.path.join(ROOT, "data", "lake")), "gold")
    return local if os.path.isdir(os.path.join(local, "rag_documents")) else os.path.join(ROOT, "snapshot", "lake", "gold")
