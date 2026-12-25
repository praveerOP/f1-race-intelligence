"""Stage 3: silver  ->  gold analytical tables.

What:  Builds the tables the dashboard and the report read:
         driver_race_pace       pace of every driver in every race
         stint_degradation      tyre degradation slope of every stint
         circuit_degradation    how hard each circuit is on tyres per season
         pit_stop_summary       pit lane time per team per season
         strategy_by_circuit    1 stop vs 2 stop vs 3 stop outcomes per circuit
         driver_season_summary  points, wins, podiums and pace per season
         race_results           finishing order of every race, with names
How:   Distributed groupBy aggregations (map side partial aggregation, then a
       hash shuffle), approximate percentiles (Greenwald Khanna sketches that
       merge across partitions), window functions partitioned by race, and
       the stint slope computed with ALGEBRAIC aggregates (n, sum x, sum y,
       sum xy, sum x^2). Those sums can be combined in any order on any
       partition, which is exactly the MapReduce combiner idea.
When:  After 02_build_silver.py.
Output: lake/gold/*, results/gold_report.json
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

from f1 import config
from f1.metrics import save_json
from f1.spark_session import get_spark


def driver_race_pace(laps, drivers, constructors, races, circuits):
    clean = laps.where("is_clean")
    pace = (
        clean.groupBy("year", "race_id", "circuit_id", "driver_id", "constructor_id")
        .agg(
            F.count(F.lit(1)).alias("clean_laps"),
            F.percentile_approx("lap_ms", 0.5, 1000).alias("median_lap_ms"),
            F.avg("lap_ms").alias("mean_lap_ms"),
            F.min("lap_ms").alias("best_lap_ms"),
            F.stddev("lap_ms").alias("lap_std_ms"),
            F.max("race_median_ms").alias("race_median_ms"),
        )
        .where(F.col("clean_laps") >= 10)
        .withColumn("pace_delta_pct", (F.col("median_lap_ms") / F.col("race_median_ms") - 1) * 100)
    )
    w = Window.partitionBy("race_id").orderBy("median_lap_ms")
    pace = pace.withColumn("pace_rank", F.rank().over(w))
    return (
        pace.join(F.broadcast(drivers.select("driver_id", "driver_code", "driver_name")), "driver_id", "left")
        .join(F.broadcast(constructors.select("constructor_id", "constructor_name")), "constructor_id", "left")
        .join(F.broadcast(races.select("race_id", "round", "race_name", "race_date")), "race_id", "left")
        .join(F.broadcast(circuits.select("circuit_id", "circuit_name", "country")), "circuit_id", "left")
    )


def stint_degradation(laps, drivers, constructors, races, circuits):
    stints = laps.where("is_clean AND has_pit_data AND stint IS NOT NULL")
    # x = lap number inside the stint, y = fuel corrected lap time centred on
    # the race reference (centering keeps the sums numerically small).
    x = F.col("lap_in_stint").cast("double")
    y = (F.col("fuel_corr_ms") - F.col("race_median_ms")).cast("double")
    agg = stints.groupBy("year", "race_id", "circuit_id", "driver_id", "constructor_id", "stint").agg(
        F.count(F.lit(1)).alias("n"),
        F.sum(x).alias("sx"),
        F.sum(y).alias("sy"),
        F.sum(x * y).alias("sxy"),
        F.sum(x * x).alias("sxx"),
        F.min("lap").alias("first_clean_lap"),
        F.max("lap").alias("last_clean_lap"),
        F.max("lap_in_stint").alias("stint_age_laps"),
        F.avg("lap_ms").alias("mean_lap_ms"),
    )
    denom = F.col("n") * F.col("sxx") - F.col("sx") * F.col("sx")
    slope = (F.col("n") * F.col("sxy") - F.col("sx") * F.col("sy")) / denom
    result = (
        agg.where((F.col("n") >= config.MIN_STINT_LAPS) & (denom != 0))
        .withColumn("deg_ms_per_lap", slope)
        .withColumn("intercept_ms", (F.col("sy") - F.col("deg_ms_per_lap") * F.col("sx")) / F.col("n"))
        .drop("sx", "sy", "sxy", "sxx")
        .withColumnRenamed("n", "clean_laps")
    )
    return (
        result.join(F.broadcast(drivers.select("driver_id", "driver_code", "driver_name")), "driver_id", "left")
        .join(F.broadcast(constructors.select("constructor_id", "constructor_name")), "constructor_id", "left")
        .join(F.broadcast(races.select("race_id", "round", "race_name")), "race_id", "left")
        .join(F.broadcast(circuits.select("circuit_id", "circuit_name")), "circuit_id", "left")
    )


def circuit_degradation(stints):
    return stints.groupBy("circuit_id", "circuit_name", "year").agg(
        F.count(F.lit(1)).alias("stints"),
        F.percentile_approx("deg_ms_per_lap", 0.5, 1000).alias("median_deg_ms_per_lap"),
        F.avg("deg_ms_per_lap").alias("mean_deg_ms_per_lap"),
        F.avg("stint_age_laps").alias("avg_stint_length"),
    )


def pit_stop_summary(pit_stops, results, constructors):
    pits = (
        pit_stops.where(F.col("pit_duration_ms").between(config.PIT_MIN_MS, config.PIT_MAX_MS))
        .join(F.broadcast(results.select("race_id", "driver_id", "constructor_id")), ["race_id", "driver_id"], "left")
    )
    return (
        pits.groupBy("year", "constructor_id")
        .agg(
            F.count(F.lit(1)).alias("stops"),
            F.percentile_approx("pit_duration_ms", 0.5, 1000).alias("median_pit_ms"),
            F.percentile_approx("pit_duration_ms", 0.9, 1000).alias("p90_pit_ms"),
            F.avg("pit_duration_ms").alias("mean_pit_ms"),
            F.min("pit_duration_ms").alias("fastest_pit_ms"),
        )
        .join(F.broadcast(constructors.select("constructor_id", "constructor_name")), "constructor_id", "left")
    )


def strategy_by_circuit(results, pit_stops, circuits):
    stops_per_driver = pit_stops.groupBy("race_id", "driver_id").agg(F.count(F.lit(1)).alias("n_stops"))
    base = (
        results.where(F.col("year") >= config.PIT_DATA_FIRST_YEAR)
        .join(stops_per_driver, ["race_id", "driver_id"], "left")
        .withColumn("n_stops", F.coalesce(F.col("n_stops"), F.lit(0)))
        .withColumn(
            "positions_gained",
            F.when(F.col("grid") > 0, F.col("grid") - F.col("position_order")),
        )
    )
    return (
        base.groupBy("circuit_id", "year", "n_stops")
        .agg(
            F.count(F.lit(1)).alias("drivers"),
            F.avg("positions_gained").alias("avg_positions_gained"),
            F.avg("position_order").alias("avg_finish"),
            F.avg(F.col("finished").cast("double")).alias("finish_rate"),
            F.sum(F.when(F.col("position_order") == 1, 1).otherwise(0)).alias("wins"),
        )
        .join(F.broadcast(circuits.select("circuit_id", "circuit_name")), "circuit_id", "left")
    )


def driver_season_summary(results, pace, drivers):
    season = results.groupBy("year", "driver_id").agg(
        F.countDistinct("race_id").alias("races"),
        F.sum("points").alias("points"),
        F.sum(F.when(F.col("position_order") == 1, 1).otherwise(0)).alias("wins"),
        F.sum(F.when(F.col("position_order") <= 3, 1).otherwise(0)).alias("podiums"),
        F.sum(F.when(~F.col("finished"), 1).otherwise(0)).alias("non_finishes"),
    )
    season_pace = pace.groupBy("year", "driver_id").agg(
        F.avg("pace_delta_pct").alias("avg_pace_delta_pct"),
        F.avg("pace_rank").alias("avg_pace_rank"),
    )
    w = Window.partitionBy("year").orderBy(F.desc("points"))
    return (
        season.join(season_pace, ["year", "driver_id"], "left")
        .withColumn("points_rank", F.rank().over(w))
        .join(F.broadcast(drivers.select("driver_id", "driver_code", "driver_name")), "driver_id", "left")
    )


def race_results(results, drivers, constructors, races, circuits):
    """One row per driver per race with names, for SQL questions and the RAG corpus."""
    return (
        results.drop("year", "circuit_id", "result_id", "status_id")
        .join(F.broadcast(races), "race_id")
        .join(F.broadcast(circuits.select("circuit_id", "circuit_name", "country")), "circuit_id")
        .join(F.broadcast(drivers.select("driver_id", "driver_code", "driver_name")), "driver_id")
        .join(F.broadcast(constructors.select("constructor_id", "constructor_name")), "constructor_id")
        .select("race_id", "year", "round", "race_name", "race_date", "circuit_id", "circuit_name", "country",
                "driver_id", "driver_code", "driver_name", "constructor_id", "constructor_name", "grid",
                "finish_position", "position_order", "points", "laps_completed", "race_time_ms", "status")
    )


def main():
    spark = get_spark("f1-03-build-gold")

    laps = spark.read.parquet(config.silver("lap_times"))
    races = spark.read.parquet(config.silver("dim_races"))
    circuits = spark.read.parquet(config.silver("dim_circuits"))
    drivers = spark.read.parquet(config.silver("dim_drivers"))
    constructors = spark.read.parquet(config.silver("dim_constructors"))
    results = spark.read.parquet(config.silver("fact_results"))
    pit_stops = spark.read.parquet(config.silver("fact_pit_stops"))

    report = {}

    def write(name, df):
        # Gold tables are small summaries: one file each.
        df.coalesce(1).write.mode("overwrite").parquet(config.gold(name))
        rows = spark.read.parquet(config.gold(name)).count()
        report[name] = {"rows": rows}
        print(f"[gold] {name}: {rows:,} rows")

    pace = driver_race_pace(laps, drivers, constructors, races, circuits)
    write("driver_race_pace", pace)
    pace = spark.read.parquet(config.gold("driver_race_pace"))

    stints = stint_degradation(laps, drivers, constructors, races, circuits)
    write("stint_degradation", stints)
    stints = spark.read.parquet(config.gold("stint_degradation"))

    write("circuit_degradation", circuit_degradation(stints))
    write("pit_stop_summary", pit_stop_summary(pit_stops, results, constructors))
    write("strategy_by_circuit", strategy_by_circuit(results, pit_stops, circuits))
    write("driver_season_summary", driver_season_summary(results, pace, drivers))

    write("race_results", race_results(results, drivers, constructors, races, circuits))

    save_json("gold_report", report)
    spark.stop()


if __name__ == "__main__":
    main()
