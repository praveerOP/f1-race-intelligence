"""Stage 6: scalability experiment (data size x number of cores).

What:  Builds a scaled copy of lap_times (scale factor N = N replicas of every
       race with new race ids and a tiny random jitter on lap time), then runs
       the core analytical workload (clean pace + stint degradation per race
       and driver) and appends one row to results/scaling.csv.
How:   The replication itself is distributed (crossJoin with a broadcast
       range). The workload is timed only after the scaled data exists, so
       generation cost is not counted. scripts/run_scaling.sh calls this job
       for several scale factors and several --total-executor-cores values,
       which gives strong scaling (same data, more cores) and weak scaling
       (more data, same cores) curves.
When:  After 02_build_silver.py. Usually via scripts/run_scaling.sh.
Output: lake/experiments/scaled_x<N>, results/scaling.csv
"""
import argparse
import csv
import os
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F

from f1 import config
from f1.metrics import StageMetrics, measure, noop_write
from f1.spark_session import get_spark


def path_exists(spark, path):
    jvm = spark.sparkContext._jvm
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    return fs.exists(hpath)


def build_scaled(spark, scale, path):
    base = spark.read.parquet(config.silver("lap_times")).where("has_pit_data")
    replicas = spark.range(scale).withColumnRenamed("id", "replica")
    scaled = (
        base.crossJoin(F.broadcast(replicas))
        .withColumn("race_id", F.col("race_id") + F.col("replica") * F.lit(100000))
        .withColumn("lap_ms", (F.col("lap_ms") * (1 + (F.rand(7) - 0.5) * 0.002)).cast("long"))
        .drop("replica")
    )
    files = max(8, scale * 4)
    scaled.repartition(files).write.mode("overwrite").parquet(path)


def workload(laps):
    clean = laps.where("is_clean AND stint IS NOT NULL")
    x = F.col("lap_in_stint").cast("double")
    y = (
        F.col("lap_ms") + F.lit(config.FUEL_CORRECTION_MS_PER_LAP) * (F.col("lap") - 1)
        - F.col("race_median_ms")
    ).cast("double")
    stints = clean.groupBy("race_id", "driver_id", "stint").agg(
        F.count(F.lit(1)).alias("n"), F.sum(x).alias("sx"), F.sum(y).alias("sy"),
        F.sum(x * y).alias("sxy"), F.sum(x * x).alias("sxx"),
    )
    denom = F.col("n") * F.col("sxx") - F.col("sx") * F.col("sx")
    stints = stints.where((F.col("n") >= config.MIN_STINT_LAPS) & (denom != 0)).withColumn(
        "deg", (F.col("n") * F.col("sxy") - F.col("sx") * F.col("sy")) / denom
    )
    pace = clean.groupBy("race_id", "driver_id").agg(
        F.percentile_approx("lap_ms", 0.5, 1000).alias("median_ms"), F.count(F.lit(1)).alias("laps")
    )
    return pace.join(
        stints.groupBy("race_id", "driver_id").agg(F.avg("deg").alias("avg_deg")),
        ["race_id", "driver_id"], "left",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    spark = get_spark(f"f1-06-scaling-x{args.scale}")
    sc = spark.sparkContext
    path = config.experiments(f"scaled_x{args.scale}")

    if args.rebuild or not path_exists(spark, path):
        t0 = time.perf_counter()
        build_scaled(spark, args.scale, path)
        print(f"[scaling] built x{args.scale} in {time.perf_counter() - t0:.1f} s")

    laps = spark.read.parquet(path)
    rows = laps.count()

    # Give executors a moment to register before reading the core count.
    time.sleep(2)
    executors = sc._jsc.sc().getExecutorMemoryStatus().size() - 1
    cores = sc.getConf().get("spark.cores.max", str(sc.defaultParallelism))

    res = measure(spark, f"scaling_x{args.scale}_c{cores}",
                  lambda: noop_write(workload(laps)), args.repeats, StageMetrics(spark))

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "scaling.csv")
    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["timestamp", "scale", "rows", "cores", "executors",
                             "default_parallelism", "seconds_median", "shuffle_write_bytes",
                             "input_bytes", "tasks"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"), args.scale, rows, cores,
            executors, sc.defaultParallelism, res["seconds_median"],
            res.get("shuffle_write_bytes", 0), res.get("input_bytes", 0), res.get("tasks", 0),
        ])
    print(f"[scaling] x{args.scale} rows={rows:,} cores={cores} -> {res['seconds_median']} s")
    spark.stop()


if __name__ == "__main__":
    main()
