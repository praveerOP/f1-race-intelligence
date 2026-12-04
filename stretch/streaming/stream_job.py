"""STRETCH GOAL: Spark Structured Streaming consumer for the live lap feed.

What:  Reads topic f1.laps and keeps a rolling pace table per driver
       (5 minute event time windows sliding every minute), plus a live count
       of messages per Kafka partition.
How:   Each Kafka partition becomes one Spark input partition, so the 6
       partitions are read by 6 tasks in parallel. withWatermark tells Spark
       how late data may arrive, so old window state can be dropped and the
       windowed results can be appended to Parquet.
When:  Start it, then start producer.py in a second terminal:
         SPARK_PACKAGES=org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8 \
           bash scripts/submit.sh stretch/streaming/stream_job.py --timeout 600
Output: console tables, lake/stream/pace_windows (Parquet)
"""
import argparse

from pyspark.sql import functions as F
from pyspark.sql.types import (IntegerType, LongType, StringType, StructField,
                               StructType)

from f1 import config
from f1.spark_session import get_spark

SCHEMA = StructType([
    StructField("race_id", IntegerType()),
    StructField("driver_id", IntegerType()),
    StructField("driver_code", StringType()),
    StructField("lap", IntegerType()),
    StructField("position", IntegerType()),
    StructField("lap_ms", LongType()),
    StructField("event_time", StringType()),
])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="kafka:9092")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to run")
    args = parser.parse_args()

    spark = get_spark("f1-stream", extra_conf={"spark.sql.shuffle.partitions": "6"})
    out_path = config._join(config.LAKE_PATH, "stream", "pace_windows")
    ckpt = config._join(config.LAKE_PATH, "stream", "_checkpoints")

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", "f1.laps")
        .option("startingOffsets", "earliest")
        .load()
    )
    events = (
        raw.select("partition", F.from_json(F.col("value").cast("string"), SCHEMA).alias("e"))
        .select("partition", "e.*")
        .withColumn("event_time", F.to_timestamp("event_time"))
    )

    pace = (
        events.withWatermark("event_time", "2 minutes")
        .groupBy(F.window("event_time", "5 minutes", "1 minute"), "driver_code")
        .agg(F.avg("lap_ms").alias("avg_lap_ms"), F.count(F.lit(1)).alias("laps"),
             F.min("position").alias("best_position"))
        .select(F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                "driver_code", "avg_lap_ms", "laps", "best_position")
    )

    console = (
        pace.writeStream.outputMode("update").format("console")
        .option("truncate", "false").option("numRows", 40)
        .option("checkpointLocation", ckpt + "/console")
        .trigger(processingTime="10 seconds").start()
    )
    parquet = (
        pace.writeStream.outputMode("append").format("parquet")
        .option("path", out_path)
        .option("checkpointLocation", ckpt + "/parquet")
        .trigger(processingTime="10 seconds").start()
    )
    partitions = (
        events.groupBy("partition")
        .agg(F.count(F.lit(1)).alias("messages"), F.collect_set("driver_code").alias("drivers"))
        .writeStream.outputMode("complete").format("console").option("truncate", "false")
        .option("checkpointLocation", ckpt + "/partitions")
        .trigger(processingTime="10 seconds").start()
    )

    spark.streams.awaitAnyTermination(args.timeout)
    for q in (console, parquet, partitions):
        q.stop()
    spark.stop()


if __name__ == "__main__":
    main()
