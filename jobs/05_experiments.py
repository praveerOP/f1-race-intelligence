"""Stage 5: data distribution experiments (the centrepiece of the project).

What:  Runs seven controlled experiments on the silver lap_times table and
       records wall time plus Spark stage metrics (input bytes, shuffle bytes,
       task counts) and physical plans for each variant:
         E1  partition pruning      partitioned by year  vs  flat files
         E2  join strategies        broadcast hash  vs  sort merge  vs  shuffle hash
         E3  shuffle partitions     2 ... 800 reduce side partitions
         E4  data skew              hot key: plain  vs  salted  vs  AQE skew join
         E5  combiners (MapReduce)  groupByKey  vs  reduceByKey  vs  aggregateByKey  vs  DataFrame
         E6  caching                recompute  vs  persist(MEMORY_AND_DISK)
         E7  bucketing              shuffle join  vs  bucketed join (no Exchange)
How:   AQE is switched OFF for this job so every plan is the one we asked for
       (E4 turns it on for the AQE variant only). Every variant runs
       --repeats times and we keep the median.
When:  After 03_build_gold.py (E7 uses a gold table). Run any subset with
       --only E1,E3. Results are merged into results/experiments.json.
"""
import argparse
import re

from pyspark import StorageLevel
from pyspark.sql import functions as F

from f1 import config
from f1.metrics import (StageMetrics, load_json, measure, noop_write,
                        physical_plan, save_json)
from f1.spark_session import get_spark

PLAN_CHARS = 2500


def delete_path(spark, path):
    jvm = spark.sparkContext._jvm
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    if fs.exists(hpath):
        fs.delete(hpath, True)


def join_strategy(plan):
    for name in ("BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin", "BroadcastNestedLoopJoin"):
        if name in plan:
            return name
    return "unknown"


def count_exchanges(plan):
    return len(re.findall(r"Exchange hashpartitioning", plan))


def partition_imbalance(df, num_partitions, *keys):
    """Hash partition df by keys and report how evenly rows land."""
    counts = [
        r["count"]
        for r in df.repartition(num_partitions, *keys)
        .groupBy(F.spark_partition_id().alias("pid")).count().collect()
    ]
    counts += [0] * (num_partitions - len(counts))  # empty partitions
    mean = sum(counts) / num_partitions
    return {
        "partitions": num_partitions,
        "max_rows": max(counts),
        "min_rows": min(counts),
        "mean_rows": round(mean, 1),
        "max_over_mean": round(max(counts) / mean, 2) if mean else None,
    }


# ---------------------------------------------------------------------------
def e1_partition_pruning(spark, sm, laps, repeats):
    flat_path = config.experiments("lap_times_flat")
    # Same data, no year folders, rows of every year spread over 16 files.
    laps.repartition(16).write.mode("overwrite").parquet(flat_path)
    flat = spark.read.parquet(flat_path)

    year = laps.agg(F.max("year")).collect()[0][0]

    def query(df):
        return df.where(F.col("year") == year).groupBy("driver_id").agg(F.avg("lap_ms"))

    part = measure(spark, "E1_partitioned_by_year", lambda: noop_write(query(laps)), repeats, sm)
    flat_r = measure(spark, "E1_flat_no_partitions", lambda: noop_write(query(flat)), repeats, sm)
    plan = physical_plan(query(laps))
    pf = re.search(r"PartitionFilters: \[[^\]]*\]", plan)
    return {
        "question": f"Average lap per driver in {year}",
        "year_folders_total": laps.select("year").distinct().count(),
        "year_folders_read_partitioned": 1,
        "partition_filter_in_plan": pf.group(0) if pf else None,
        "variants": [part, flat_r],
        "plan_partitioned": plan[:PLAN_CHARS],
    }


def e2_join_strategies(spark, sm, laps, repeats):
    drivers = spark.read.parquet(config.silver("dim_drivers"))
    out = {"question": "lap_times JOIN dim_drivers, then average lap per driver", "variants": []}
    for hint in ("broadcast", "merge", "shuffle_hash"):
        df = laps.join(drivers.hint(hint), "driver_id").groupBy("driver_name").agg(F.avg("lap_ms"))
        plan = physical_plan(df)
        res = measure(spark, f"E2_join_{hint}", lambda df=df: noop_write(df), repeats, sm)
        res["hint"] = hint
        res["strategy_in_plan"] = join_strategy(plan)
        res["exchanges"] = count_exchanges(plan)
        res["plan"] = plan[:PLAN_CHARS]
        out["variants"].append(res)
    return out


def e3_shuffle_partitions(spark, sm, laps, repeats):
    original = spark.conf.get("spark.sql.shuffle.partitions")
    out = {"question": "groupBy(race, driver) median, mean, count", "variants": []}
    for n in (2, 4, 8, 16, 32, 64, 200, 800):
        spark.conf.set("spark.sql.shuffle.partitions", str(n))
        df = laps.groupBy("race_id", "driver_id").agg(
            F.percentile_approx("lap_ms", 0.5, 1000), F.avg("lap_ms"), F.count(F.lit(1))
        )
        res = measure(spark, f"E3_shuffle_partitions_{n}", lambda df=df: noop_write(df), repeats, sm)
        res["shuffle_partitions"] = n
        out["variants"].append(res)
    spark.conf.set("spark.sql.shuffle.partitions", original)
    return out


def e4_skew(spark, sm, laps, repeats, hot_copies=20, salts=16):
    drivers = spark.read.parquet(config.silver("dim_drivers"))
    num_parts = int(spark.conf.get("spark.sql.shuffle.partitions"))

    # 1) Natural skew of the data: laps per driver.
    per_driver = laps.groupBy("driver_id").count()
    stats = per_driver.agg(
        F.count(F.lit(1)).alias("drivers"), F.max("count").alias("max"),
        F.percentile_approx("count", 0.5).alias("median"), F.avg("count").alias("mean"),
    ).collect()[0].asDict()
    top = (
        per_driver.join(F.broadcast(drivers.select("driver_id", "driver_name")), "driver_id")
        .orderBy(F.desc("count")).limit(5).collect()
    )
    natural = {
        "laps_per_driver": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in stats.items()},
        "max_over_median": round(stats["max"] / stats["median"], 2) if stats["median"] else None,
        "top5": [{"driver": r["driver_name"], "laps": r["count"]} for r in top],
        "hash_partition_imbalance": partition_imbalance(laps, num_parts, "driver_id"),
    }

    # 2) Injected hot key: copy the busiest driver's laps hot_copies times.
    hot_id = top[0]["driver_id"]
    hot_rows = laps.where(F.col("driver_id") == hot_id)
    copies = spark.range(hot_copies).withColumnRenamed("id", "copy")
    skewed = (
        laps.select("driver_id", "race_id", "lap", "lap_ms")
        .unionByName(hot_rows.crossJoin(F.broadcast(copies)).select("driver_id", "race_id", "lap", "lap_ms"))
        .cache()
    )
    total = skewed.count()
    hot_total = skewed.where(F.col("driver_id") == hot_id).count()

    salted_big = skewed.withColumn("salt", (F.rand(42) * salts).cast("int"))
    salted_small = drivers.crossJoin(
        F.broadcast(spark.range(salts).select(F.col("id").cast("int").alias("salt")))
    )

    plain_df = (
        skewed.join(drivers.hint("merge"), "driver_id")
        .groupBy("race_id").agg(F.avg("lap_ms").alias("avg_lap_ms"))
    )
    salted_df = (
        salted_big.join(salted_small.hint("merge"), ["driver_id", "salt"])
        .groupBy("race_id").agg(F.avg("lap_ms").alias("avg_lap_ms"))
    )

    variants = []
    res = measure(spark, "E4_skew_plain_sort_merge", lambda: plain_df.collect(), repeats, sm)
    res["partition_imbalance"] = partition_imbalance(skewed, num_parts, "driver_id")
    variants.append(res)

    res = measure(spark, "E4_skew_salted", lambda: salted_df.collect(), repeats, sm)
    res["salts"] = salts
    res["partition_imbalance"] = partition_imbalance(salted_big, num_parts, "driver_id", "salt")
    variants.append(res)

    # AQE skew join: Spark detects the oversized shuffle partition at runtime
    # and splits it. Thresholds lowered so it triggers on laptop sized data.
    aqe_conf = {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.skewJoin.enabled": "true",
        "spark.sql.adaptive.skewJoin.skewedPartitionFactor": "2",
        "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes": "256k",
        "spark.sql.adaptive.advisoryPartitionSizeInBytes": "256k",
        "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1",
    }
    saved = {k: spark.conf.get(k, None) for k in aqe_conf}
    for k, v in aqe_conf.items():
        spark.conf.set(k, v)
    aqe_df = (
        skewed.join(drivers.hint("merge"), "driver_id")
        .groupBy("race_id").agg(F.avg("lap_ms").alias("avg_lap_ms"))
    )
    res = measure(spark, "E4_skew_aqe_skew_join", lambda: aqe_df.collect(), repeats, sm)
    final_plan = physical_plan(aqe_df)
    res["aqe_split_skew"] = "skew=true" in final_plan
    res["plan"] = final_plan[:PLAN_CHARS]
    variants.append(res)
    for k, v in saved.items():
        if v is None:
            spark.conf.unset(k)
        else:
            spark.conf.set(k, v)

    skewed.unpersist()
    return {
        "natural_skew": natural,
        "injected_hot_key": {
            "driver_id": hot_id,
            "driver": top[0]["driver_name"],
            "copies": hot_copies,
            "rows_total": total,
            "rows_hot_key": hot_total,
            "hot_key_share": round(hot_total / total, 3),
        },
        "question": "skewed lap_times JOIN dim_drivers (sort merge), average lap per race",
        "variants": variants,
    }


def e5_combiners(spark, sm, laps, repeats):
    num_parts = int(spark.conf.get("spark.sql.shuffle.partitions"))
    pairs = laps.select("driver_id", "lap_ms").rdd.map(lambda r: (r[0], r[1])).cache()
    pairs.count()

    def group_by_key():
        return (
            pairs.groupByKey(num_parts)
            .mapValues(lambda v: sum(v) / len(v))
            .count()
        )

    def reduce_by_key():
        return (
            pairs.mapValues(lambda x: (x, 1))
            .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]), num_parts)
            .mapValues(lambda t: t[0] / t[1])
            .count()
        )

    def aggregate_by_key():
        return (
            pairs.aggregateByKey(
                (0, 0),
                lambda acc, x: (acc[0] + x, acc[1] + 1),
                lambda a, b: (a[0] + b[0], a[1] + b[1]),
                num_parts,
            )
            .mapValues(lambda t: t[0] / t[1])
            .count()
        )

    def dataframe_avg():
        noop_write(laps.groupBy("driver_id").agg(F.avg("lap_ms")))

    variants = [
        measure(spark, "E5_rdd_groupByKey", group_by_key, repeats, sm),
        measure(spark, "E5_rdd_reduceByKey", reduce_by_key, repeats, sm),
        measure(spark, "E5_rdd_aggregateByKey", aggregate_by_key, repeats, sm),
        measure(spark, "E5_dataframe_groupBy_avg", dataframe_avg, repeats, sm),
    ]
    pairs.unpersist()
    return {
        "question": "Average lap time per driver (MapReduce style)",
        "note": "groupByKey ships every value across the network. reduceByKey and "
                "aggregateByKey combine on the map side first (a combiner), so only one "
                "partial (sum, count) per key per partition is shuffled.",
        "variants": variants,
    }


def e6_caching(spark, sm, laps, repeats):
    drivers = spark.read.parquet(config.silver("dim_drivers")).select("driver_id", "driver_name")
    races = spark.read.parquet(config.silver("dim_races")).select("race_id", "race_name")
    enriched = (
        laps.where("is_clean")
        .join(F.broadcast(drivers), "driver_id")
        .join(F.broadcast(races), "race_id")
    )

    def three_queries(df):
        noop_write(df.groupBy("driver_name").agg(F.avg("lap_ms")))
        noop_write(df.groupBy("year", "constructor_id").count())
        noop_write(df.groupBy("circuit_id").agg(F.percentile_approx("lap_ms", 0.5, 1000)))

    no_cache = measure(spark, "E6_three_queries_no_cache", lambda: three_queries(enriched), repeats, sm)

    cached = enriched.persist(StorageLevel.MEMORY_AND_DISK)
    materialize = measure(spark, "E6_cache_materialize", lambda: cached.count(), 1, sm)
    with_cache = measure(spark, "E6_three_queries_cached", lambda: three_queries(cached), repeats, sm)
    cached.unpersist()
    return {
        "question": "Three aggregations over the same enriched DataFrame",
        "variants": [no_cache, materialize, with_cache],
    }


def e7_bucketing(spark, sm, laps, repeats, buckets=16):
    keys = ["race_id", "driver_id"]
    laps_sel = laps.select("race_id", "driver_id", "lap", "lap_ms")
    pace = spark.read.parquet(config.gold("driver_race_pace")).select(
        "race_id", "driver_id", "median_lap_ms"
    )

    for table, df in (("laps_bucketed", laps_sel), ("pace_bucketed", pace)):
        spark.sql(f"DROP TABLE IF EXISTS {table}")
        delete_path(spark, f"{config.WAREHOUSE_PATH}/{table}")
        (
            df.write.mode("overwrite")
            .bucketBy(buckets, *keys)
            .sortBy(*keys)
            .saveAsTable(table)
        )

    def joined(left, right):
        return left.join(right.hint("merge"), keys).withColumn(
            "delta_ms", F.col("lap_ms") - F.col("median_lap_ms")
        )

    plain_df = joined(laps_sel, pace)
    bucket_df = joined(spark.table("laps_bucketed"), spark.table("pace_bucketed"))
    plain_plan, bucket_plan = physical_plan(plain_df), physical_plan(bucket_df)

    plain = measure(spark, "E7_join_not_bucketed", lambda: noop_write(plain_df), repeats, sm)
    plain["exchanges"] = count_exchanges(plain_plan)
    plain["plan"] = plain_plan[:PLAN_CHARS]
    bucketed = measure(spark, "E7_join_bucketed", lambda: noop_write(bucket_df), repeats, sm)
    bucketed["exchanges"] = count_exchanges(bucket_plan)
    bucketed["plan"] = bucket_plan[:PLAN_CHARS]
    return {
        "question": "lap_times JOIN driver_race_pace on (race_id, driver_id), sort merge",
        "buckets": buckets,
        "variants": [plain, bucketed],
    }


EXPERIMENTS = {
    "E1": ("partition_pruning", e1_partition_pruning),
    "E2": ("join_strategies", e2_join_strategies),
    "E3": ("shuffle_partitions", e3_shuffle_partitions),
    "E4": ("data_skew", e4_skew),
    "E5": ("combiners", e5_combiners),
    "E6": ("caching", e6_caching),
    "E7": ("bucketing", e7_bucketing),
}


def cluster_info(spark):
    sc = spark.sparkContext
    return {
        "spark_version": spark.version,
        "master": sc.master,
        "default_parallelism": sc.defaultParallelism,
        "executors": sc._jsc.sc().getExecutorMemoryStatus().size() - 1,
        "cores_max": sc.getConf().get("spark.cores.max", "all"),
        "executor_memory": sc.getConf().get("spark.executor.memory", "1g"),
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma separated list, e.g. E1,E4")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    selected = [e.strip().upper() for e in args.only.split(",") if e.strip()] or list(EXPERIMENTS)

    spark = get_spark(
        "f1-05-experiments",
        extra_conf={
            "spark.sql.adaptive.enabled": "false",
            # Disable automatic broadcast so the join hints decide the strategy.
            "spark.sql.autoBroadcastJoinThreshold": "-1",
        },
    )
    sm = StageMetrics(spark)
    laps = spark.read.parquet(config.silver("lap_times"))

    results = load_json("experiments", default={}) or {}
    results["cluster"] = cluster_info(spark)
    results.setdefault("experiments", {})

    for key in selected:
        name, fn = EXPERIMENTS[key]
        print(f"\n===== {key} {name} =====")
        results["experiments"][key] = {"name": name, **fn(spark, sm, laps, args.repeats)}
        save_json("experiments", results)  # save after each experiment

    spark.stop()


if __name__ == "__main__":
    main()
