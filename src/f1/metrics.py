"""Timing and Spark stage metrics for the distribution experiments.

Each measured action runs inside its own Spark "job group". After the action
finishes we ask the driver's REST API (the same data you see in the Spark UI)
for every stage of that job group and sum input bytes, shuffle bytes and task
counts. This turns the Spark UI into numbers we can put in the report.
"""
import json
import os
import statistics
import time
import urllib.request
import uuid

from f1 import config


class StageMetrics:
    def __init__(self, spark):
        self.sc = spark.sparkContext
        self.base = self.sc.uiWebUrl  # e.g. http://spark-master:4040
        self.app_id = self.sc.applicationId

    def _get(self, path):
        url = f"{self.base}/api/v1/applications/{self.app_id}{path}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def collect(self, group):
        empty = {
            "stages": 0, "tasks": 0, "input_bytes": 0, "input_records": 0,
            "shuffle_read_bytes": 0, "shuffle_write_bytes": 0,
            "executor_run_time_ms": 0, "metrics_available": False,
        }
        if not self.base:
            return empty

        mine = []
        # The UI store is updated asynchronously, so poll for a few seconds.
        for _ in range(20):
            try:
                jobs = self._get("/jobs")
            except Exception:
                return empty
            mine = [j for j in jobs if j.get("jobGroup") == group]
            if mine and all(j.get("status") in ("SUCCEEDED", "FAILED") for j in mine):
                break
            time.sleep(0.5)

        totals = dict(empty)
        totals["metrics_available"] = True
        stage_ids = sorted({sid for job in mine for sid in job.get("stageIds", [])})
        for sid in stage_ids:
            try:
                attempts = self._get(f"/stages/{sid}?details=false")
            except Exception:
                continue
            for st in attempts:
                if st.get("status") != "COMPLETE":
                    continue  # skipped stages reuse earlier shuffle output
                totals["stages"] += 1
                totals["tasks"] += st.get("numTasks", 0)
                totals["input_bytes"] += st.get("inputBytes", 0)
                totals["input_records"] += st.get("inputRecords", 0)
                totals["shuffle_read_bytes"] += st.get("shuffleReadBytes", 0)
                totals["shuffle_write_bytes"] += st.get("shuffleWriteBytes", 0)
                totals["executor_run_time_ms"] += st.get("executorRunTime", 0)
        return totals


def measure(spark, name, action, repeats=3, stage_metrics=None):
    """Run `action` (a zero arg function that triggers a Spark action)
    `repeats` times. Returns median wall time plus stage metrics of the last run.
    """
    sm = stage_metrics or StageMetrics(spark)
    sc = spark.sparkContext
    times = []
    metrics = {}
    for i in range(repeats):
        group = f"{name}-{i}-{uuid.uuid4().hex[:8]}"
        sc.setJobGroup(group, name)
        start = time.perf_counter()
        action()
        times.append(round(time.perf_counter() - start, 3))
        if i == repeats - 1:
            metrics = sm.collect(group)
    sc.setLocalProperty("spark.jobGroup.id", None)
    sc.setLocalProperty("spark.job.description", None)
    result = {
        "name": name,
        "seconds_median": round(statistics.median(times), 3),
        "seconds_all": times,
    }
    result.update(metrics)
    print(f"[measure] {name}: median {result['seconds_median']} s, "
          f"shuffle write {result.get('shuffle_write_bytes', 0):,} B, "
          f"input {result.get('input_bytes', 0):,} B")
    return result


def noop_write(df):
    """Force full computation of a DataFrame without writing output."""
    df.write.format("noop").mode("overwrite").save()


def physical_plan(df):
    """Executed physical plan as a string (used to prove which join ran)."""
    return df._jdf.queryExecution().executedPlan().toString()


def save_json(name, data):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=str)
    print(f"[results] wrote {path}")
    return path


def load_json(name, default=None):
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)
