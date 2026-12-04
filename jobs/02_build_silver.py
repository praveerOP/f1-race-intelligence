"""Stage 2: bronze  ->  silver (clean, conformed, enriched).

What:  Builds dimension tables (drivers, constructors, circuits, races) and
       fact tables (results, pit_stops, lap_times). lap_times is enriched with
       year, circuit, constructor, stint number, pit in/out flags, a clean lap
       flag and a fuel corrected lap time.
How:   Small dimensions are BROADCAST to every executor so the large lap_times
       table never shuffles for those joins. Stints are derived without a
       shuffle by broadcasting a per driver array of pit laps and using Spark
       higher order functions. The race reference lap needs one shuffle
       (groupBy race). lap_times is written PARTITIONED BY year (one folder per
       season) so later queries on a season read only that folder.
When:  After 01_ingest_bronze.py. Rerun after any bronze change.
Output: lake/silver/*, results/silver_report.json
"""
from pyspark.sql import functions as F

from f1 import config
from f1.metrics import save_json
from f1.spark_session import get_spark


def build_dimensions(spark):
    races = spark.read.parquet(config.bronze("races")).select(
        F.col("raceId").alias("race_id"),
        "year",
        "round",
        F.col("circuitId").alias("circuit_id"),
        F.col("name").alias("race_name"),
        F.col("date").alias("race_date"),
    )
    circuits = spark.read.parquet(config.bronze("circuits")).select(
        F.col("circuitId").alias("circuit_id"),
        F.col("circuitRef").alias("circuit_ref"),
        F.col("name").alias("circuit_name"),
        "location", "country", "lat", "lng",
    )
    drivers = spark.read.parquet(config.bronze("drivers")).select(
        F.col("driverId").alias("driver_id"),
        F.col("driverRef").alias("driver_ref"),
        F.col("code").alias("driver_code"),
        F.concat_ws(" ", "forename", "surname").alias("driver_name"),
        F.col("nationality").alias("driver_nationality"),
        "dob",
    )
    constructors = spark.read.parquet(config.bronze("constructors")).select(
        F.col("constructorId").alias("constructor_id"),
        F.col("constructorRef").alias("constructor_ref"),
        F.col("name").alias("constructor_name"),
        F.col("nationality").alias("constructor_nationality"),
    )
    return races, circuits, drivers, constructors


def build_results(spark, races):
    status = spark.read.parquet(config.bronze("status")).select(
        F.col("statusId").alias("status_id"), "status"
    )
    results = (
        spark.read.parquet(config.bronze("results"))
        .select(
            F.col("resultId").alias("result_id"),
            F.col("raceId").alias("race_id"),
            F.col("driverId").alias("driver_id"),
            F.col("constructorId").alias("constructor_id"),
            "grid",
            F.col("position").alias("finish_position"),
            F.col("positionOrder").alias("position_order"),
            "points",
            F.col("laps").alias("laps_completed"),
            F.col("milliseconds").alias("race_time_ms"),
            F.col("statusId").alias("status_id"),
        )
        .dropDuplicates(["race_id", "driver_id"])
        .join(F.broadcast(status), "status_id", "left")
        .join(F.broadcast(races.select("race_id", "year", "circuit_id")), "race_id", "inner")
        .withColumn(
            "finished",
            F.coalesce(
                (F.col("status") == "Finished") | F.col("status").rlike(r"^\+\d+ Laps?$"),
                F.lit(False),
            ),
        )
    )
    return results


def build_pit_stops(spark, races):
    return (
        spark.read.parquet(config.bronze("pit_stops"))
        .select(
            F.col("raceId").alias("race_id"),
            F.col("driverId").alias("driver_id"),
            "stop",
            F.col("lap").alias("pit_lap"),
            F.col("milliseconds").alias("pit_duration_ms"),
        )
        .join(F.broadcast(races.select("race_id", "year", "circuit_id")), "race_id", "inner")
    )


def build_lap_times(spark, races, results, pit_stops):
    laps = (
        spark.read.parquet(config.bronze("lap_times"))
        .select(
            F.col("raceId").alias("race_id"),
            F.col("driverId").alias("driver_id"),
            "lap",
            "position",
            F.col("milliseconds").alias("lap_ms"),
        )
        .where(F.col("lap_ms").isNotNull() & (F.col("lap_ms") > 0))
    )

    # Per (race, driver) sorted array of pit laps. Tiny table, broadcast it.
    pit_laps = pit_stops.groupBy("race_id", "driver_id").agg(
        F.sort_array(F.collect_list("pit_lap")).alias("pit_laps")
    )

    # Broadcast hash joins: lap_times stays where it is, the small side is
    # copied to every executor.
    laps = (
        laps
        .join(F.broadcast(races.select("race_id", "year", "circuit_id")), "race_id", "inner")
        .join(
            F.broadcast(results.select("race_id", "driver_id", "constructor_id", "grid")),
            ["race_id", "driver_id"], "left",
        )
        .join(F.broadcast(pit_laps), ["race_id", "driver_id"], "left")
        .withColumn("pit_laps", F.coalesce(F.col("pit_laps"), F.expr("cast(array() as array<int>)")))
        .withColumn("has_pit_data", F.col("year") >= F.lit(config.PIT_DATA_FIRST_YEAR))
    )

    # Stint logic with higher order functions (no UDF, no shuffle).
    laps = (
        laps
        .withColumn("is_pit_in", F.expr("array_contains(pit_laps, lap)"))
        .withColumn("is_pit_out", F.expr("array_contains(pit_laps, lap - 1)"))
        .withColumn(
            "stint",
            F.when(F.col("has_pit_data"), F.expr("1 + size(filter(pit_laps, x -> x < lap))")),
        )
        .withColumn(
            "stint_start_lap",
            F.when(
                F.col("has_pit_data"),
                F.coalesce(F.expr("array_max(filter(pit_laps, x -> x < lap)) + 1"), F.lit(1)),
            ),
        )
        .withColumn("lap_in_stint", F.col("lap") - F.col("stint_start_lap") + 1)
        .drop("pit_laps")
    )

    # Race reference lap = median of racing laps (one shuffle by race_id).
    racing = laps.where((F.col("lap") > 1) & ~F.col("is_pit_in") & ~F.col("is_pit_out"))
    race_ref = racing.groupBy("race_id").agg(
        F.percentile_approx("lap_ms", 0.5, 1000).alias("race_median_ms"),
        F.max("lap").alias("race_laps"),
    )

    laps = (
        laps.join(F.broadcast(race_ref), "race_id", "left")
        .withColumn(
            "is_clean",
            (F.col("lap") > 1)
            & ~F.col("is_pit_in")
            & ~F.col("is_pit_out")
            & (F.col("lap_ms") <= F.col("race_median_ms") * F.lit(config.CLEAN_LAP_THRESHOLD)),
        )
        .withColumn("is_clean", F.coalesce(F.col("is_clean"), F.lit(False)))
        .withColumn(
            "fuel_corr_ms",
            F.col("lap_ms") + F.lit(config.FUEL_CORRECTION_MS_PER_LAP) * (F.col("lap") - 1),
        )
        .withColumn("pace_delta_pct", (F.col("lap_ms") / F.col("race_median_ms") - 1) * 100)
        .withColumn("lap_frac", F.col("lap") / F.col("race_laps"))
    )

    return laps.select(
        "race_id", "driver_id", "constructor_id", "circuit_id", "lap", "position",
        "lap_ms", "fuel_corr_ms", "race_median_ms", "pace_delta_pct", "race_laps",
        "lap_frac", "grid", "has_pit_data", "stint", "stint_start_lap", "lap_in_stint",
        "is_pit_in", "is_pit_out", "is_clean", "year",
    )


def main():
    spark = get_spark("f1-02-build-silver")
    report = {}

    races, circuits, drivers, constructors = build_dimensions(spark)
    results = build_results(spark, races)
    pit_stops = build_pit_stops(spark, races)

    # Dimensions and small facts: one file each (avoids the small files problem).
    small_tables = {
        "dim_races": races,
        "dim_circuits": circuits,
        "dim_drivers": drivers,
        "dim_constructors": constructors,
        "fact_results": results,
        "fact_pit_stops": pit_stops,
    }
    for name, df in small_tables.items():
        df.coalesce(1).write.mode("overwrite").parquet(config.silver(name))
        report[name] = {"rows": spark.read.parquet(config.silver(name)).count()}
        print(f"[silver] {name}: {report[name]['rows']:,} rows")

    # Re-read the written small tables so the lap_times plan starts from Parquet.
    races_s = spark.read.parquet(config.silver("dim_races"))
    results_s = spark.read.parquet(config.silver("fact_results"))
    pits_s = spark.read.parquet(config.silver("fact_pit_stops"))

    laps = build_lap_times(spark, races_s, results_s, pits_s)

    # Partitioned write. repartition("year") puts every season in exactly one
    # task, so each year folder gets one well sized file instead of many tiny
    # ones. sortWithinPartitions improves Parquet compression and min/max stats.
    (
        laps.repartition("year")
        .sortWithinPartitions("race_id", "driver_id", "lap")
        .write.mode("overwrite")
        .partitionBy("year")
        .parquet(config.silver("lap_times"))
    )

    lap_df = spark.read.parquet(config.silver("lap_times"))
    per_year = {r["year"]: r["count"] for r in lap_df.groupBy("year").count().collect()}
    report["lap_times"] = {
        "rows": int(sum(per_year.values())),
        "year_partitions": len(per_year),
        "rows_per_year": dict(sorted(per_year.items())),
        "clean_laps": lap_df.where("is_clean").count(),
        "input_files": len(lap_df.inputFiles()),
    }
    print(f"[silver] lap_times: {report['lap_times']['rows']:,} rows in "
          f"{report['lap_times']['year_partitions']} year partitions")

    save_json("silver_report", report)
    spark.stop()


if __name__ == "__main__":
    main()
