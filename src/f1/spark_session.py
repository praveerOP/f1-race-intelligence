"""One place to build the SparkSession so every job uses the same settings."""
import os

from pyspark.sql import SparkSession

from f1 import config


def get_spark(app_name, extra_conf=None):
    """Create (or reuse) a SparkSession.

    The master URL is NOT set here. It comes from spark-submit
    (spark://spark-master:7077 on the Docker cluster). If you run a job with
    plain `python jobs/...py` PySpark falls back to local[*].
    """
    conf = {
        # Default number of partitions after a shuffle. 2 x total cores is a
        # sensible start for a 4 core cluster. Experiment E3 tunes this.
        "spark.sql.shuffle.partitions": os.environ.get("SHUFFLE_PARTITIONS", "16"),
        # Adaptive Query Execution: coalesces small shuffle partitions,
        # switches join strategy at runtime and splits skewed partitions.
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.skewJoin.enabled": "true",
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.sql.parquet.compression.codec": "snappy",
        "spark.sql.files.maxRecordsPerFile": "2000000",
        "spark.sql.warehouse.dir": config.WAREHOUSE_PATH,
        "spark.sql.session.timeZone": "UTC",
    }

    if config.LAKE_PATH.startswith("s3a://"):
        # hadoop-aws is added with --packages by scripts/submit.sh
        conf.update({
            "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
            "spark.hadoop.fs.s3a.aws.credentials.provider":
                "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
            "spark.hadoop.fs.s3a.fast.upload": "true",
        })

    if extra_conf:
        conf.update(extra_conf)

    builder = SparkSession.builder.appName(app_name)
    for key, value in conf.items():
        builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
