"""Stage 1: raw CSV  ->  bronze Parquet.

What:  Reads every Kaggle CSV, casts the needed columns by name, adds ingestion
       metadata and writes a typed Parquet copy to lake/bronze/<table>.
How:   Distributed CSV scan (one task per file split), cast with Spark SQL,
       parsed data is cached and reused for the write and the quality counters.
When:  First job of the pipeline. Rerun whenever new CSVs are downloaded.
Output: lake/bronze/*, results/bronze_report.json
"""
import os
import sys

from pyspark.sql import functions as F

from f1 import config
from f1.metrics import save_json
from f1.schemas import TABLES
from f1.spark_session import get_spark


def read_raw_csv(spark, table):
    return (
        spark.read
        .option("header", "true")
        .option("nullValue", "\\N")
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(config.raw(table))
    )


def main():
    spark = get_spark("f1-01-ingest-bronze")
    report = {}

    for table, columns in TABLES.items():
        raw_df = read_raw_csv(spark, table)
        missing = [c for c in columns if c not in raw_df.columns]
        if missing:
            print(f"[bronze] ERROR {table}.csv is missing columns {missing}. "
                  f"Found: {raw_df.columns}")
            sys.exit(1)

        # Cast by name. Keep the raw string next to the typed value so we can
        # count cast failures (value present but not parseable).
        typed_cols = [F.col(c).cast(t).alias(c) for c, t in columns.items()]
        fail_flags = [
            F.when(F.col(c).isNotNull() & F.col(c).cast(t).isNull(), 1).otherwise(0).alias(f"_bad_{c}")
            for c, t in columns.items() if t != "string"
        ]
        # Cached so the CSV is parsed once and reused by the write and the
        # data quality aggregation.
        # input_file_name() must be taken directly after the file scan.
        staged = raw_df.select(
            *typed_cols, *fail_flags, F.input_file_name().alias("_source_file")
        ).cache()

        bronze_df = (
            staged.select(*columns.keys(), "_source_file")
            .withColumn("_ingested_at", F.current_timestamp())
        )
        bronze_df.write.mode("overwrite").parquet(config.bronze(table))

        # Data quality counters from the cached staged data.
        bad_cols = [c for c in staged.columns if c.startswith("_bad_")]
        agg_exprs = [F.count(F.lit(1)).alias("rows")] + [F.sum(c).alias(c) for c in bad_cols]
        dq = staged.agg(*agg_exprs).collect()[0].asDict()
        staged.unpersist()

        raw_size = None
        raw_path = config.raw(table)
        if not raw_path.startswith("s3a://") and os.path.exists(raw_path):
            raw_size = os.path.getsize(raw_path)

        report[table] = {
            "rows": dq.pop("rows"),
            "cast_failures": {k.replace("_bad_", ""): int(v or 0) for k, v in dq.items()},
            "raw_csv_bytes": raw_size,
        }
        print(f"[bronze] {table}: {report[table]['rows']:,} rows")

    save_json("bronze_report", report)
    spark.stop()


if __name__ == "__main__":
    main()
