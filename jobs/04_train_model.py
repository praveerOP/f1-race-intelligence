"""Stage 4: distributed ML with Spark MLlib.

What:  Trains a Gradient Boosted Trees model that predicts a lap's pace
       (percent slower or faster than the race reference lap) from tyre age
       (lap_in_stint), stint number, race progress, grid slot, season,
       circuit and team. It also produces predicted degradation curves.
How:   MLlib trains on the partitioned DataFrame. Each boosting round
       computes split statistics on every partition in parallel and merges
       them on the driver (tree aggregate). The train/test split is by
       season (train <= 2022, test >= 2023) so there is no leakage across
       races. Optional --tune runs TrainValidationSplit with parallelism=2,
       which trains two candidate models at the same time on the cluster.
When:  After 02_build_silver.py (does not need gold).
Output: lake/models/lap_pace_gbt, lake/gold/ml_test_predictions,
        lake/gold/ml_deg_curves, results/ml_metrics.json
"""
import argparse

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import functions as F

from f1 import config
from f1.metrics import save_json
from f1.spark_session import get_spark

NUMERIC_FEATURES = ["lap_in_stint", "stint", "lap_frac", "grid", "year"]
CATEGORICAL_FEATURES = ["circuit_key", "constructor_key"]
LABEL = "label"


def load_dataset(spark):
    laps = spark.read.parquet(config.silver("lap_times"))
    return (
        laps.where("is_clean AND has_pit_data AND stint IS NOT NULL")
        .where(F.col("constructor_id").isNotNull() & F.col("grid").isNotNull())
        .select(
            "race_id", "driver_id", "lap",
            F.col("pace_delta_pct").alias(LABEL),
            F.col("lap_in_stint").cast("double").alias("lap_in_stint"),
            F.col("stint").cast("double").alias("stint"),
            F.col("lap_frac").cast("double").alias("lap_frac"),
            F.col("grid").cast("double").alias("grid"),
            F.col("year").cast("double").alias("year"),
            F.col("circuit_id").cast("string").alias("circuit_key"),
            F.col("constructor_id").cast("string").alias("constructor_key"),
        )
        .where(F.col(LABEL).isNotNull())
    )


def build_pipeline(max_iter, max_depth):
    indexer = StringIndexer(
        inputCols=CATEGORICAL_FEATURES,
        outputCols=[c + "_idx" for c in CATEGORICAL_FEATURES],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES + [c + "_idx" for c in CATEGORICAL_FEATURES],
        outputCol="features",
        handleInvalid="skip",
    )
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol=LABEL,
        maxIter=max_iter,
        maxDepth=max_depth,
        maxBins=128,          # must be >= number of circuits / teams
        subsamplingRate=0.8,
        stepSize=0.1,
        seed=42,
    )
    return Pipeline(stages=[indexer, assembler, gbt]), gbt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=40)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--tune", action="store_true", help="grid search with TrainValidationSplit")
    args = parser.parse_args()

    spark = get_spark("f1-04-train-model")
    data = load_dataset(spark).cache()

    train = data.where(F.col("year") <= config.TRAIN_LAST_YEAR)
    test = data.where(F.col("year") > config.TRAIN_LAST_YEAR)
    split_kind = f"by season (train <= {config.TRAIN_LAST_YEAR}, test > {config.TRAIN_LAST_YEAR})"
    if test.limit(1).count() == 0 or train.limit(1).count() == 0:
        train, test = data.randomSplit([0.8, 0.2], seed=42)
        split_kind = "random 80/20 (season split had an empty side)"
    train = train.cache()
    test = test.cache()
    n_train, n_test = train.count(), test.count()
    print(f"[ml] train rows {n_train:,}  test rows {n_test:,}  split {split_kind}")

    pipeline, gbt = build_pipeline(args.max_iter, args.max_depth)
    evaluator = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName="rmse")

    if args.tune:
        grid = (
            ParamGridBuilder()
            .addGrid(gbt.maxDepth, [4, 6])
            .addGrid(gbt.maxIter, [30, 60])
            .build()
        )
        tvs = TrainValidationSplit(
            estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
            trainRatio=0.8, parallelism=2, seed=42,
        )
        model = tvs.fit(train).bestModel
    else:
        model = pipeline.fit(train)

    predictions = model.transform(test).cache()
    metrics = {}
    for metric in ("rmse", "mae", "r2"):
        metrics[metric] = round(evaluator.setMetricName(metric).evaluate(predictions), 4)

    # Baseline: always predict the training mean. The model must beat this.
    train_mean = train.agg(F.avg(LABEL)).collect()[0][0]
    baseline = predictions.withColumn("baseline", F.lit(train_mean))
    metrics["baseline_rmse"] = round(
        RegressionEvaluator(labelCol=LABEL, predictionCol="baseline", metricName="rmse").evaluate(baseline), 4
    )

    gbt_model = model.stages[-1]
    feature_names = NUMERIC_FEATURES + [c + "_idx" for c in CATEGORICAL_FEATURES]
    importances = {
        name: round(float(gbt_model.featureImportances[i]), 4)
        for i, name in enumerate(feature_names)
    }

    model.write().overwrite().save(config.models("lap_pace_gbt"))

    (
        predictions.select("race_id", "driver_id", "lap", "year", "lap_in_stint", "stint",
                           LABEL, "prediction")
        .coalesce(1).write.mode("overwrite").parquet(config.gold("ml_test_predictions"))
    )

    # Predicted degradation curves: tyre age 1..30 laps, middle of the race,
    # second stint, grid 10, most common team, for every circuit in the test set.
    top_team = (
        test.groupBy("constructor_key").count().orderBy(F.desc("count")).first()["constructor_key"]
    )
    test_year = test.agg(F.max("year")).collect()[0][0]
    circuits = test.select("circuit_key").distinct()
    curve_input = (
        circuits.crossJoin(spark.range(1, 31).withColumnRenamed("id", "lap_in_stint"))
        .withColumn("lap_in_stint", F.col("lap_in_stint").cast("double"))
        .withColumn("stint", F.lit(2.0))
        .withColumn("lap_frac", F.lit(0.5))
        .withColumn("grid", F.lit(10.0))
        .withColumn("year", F.lit(float(test_year)))
        .withColumn("constructor_key", F.lit(top_team))
    )
    curves = model.transform(curve_input).select(
        F.col("circuit_key").cast("int").alias("circuit_id"),
        "lap_in_stint",
        F.col("prediction").alias("predicted_pace_delta_pct"),
    )
    circuit_names = spark.read.parquet(config.silver("dim_circuits")).select("circuit_id", "circuit_name")
    (
        curves.join(F.broadcast(circuit_names), "circuit_id", "left")
        .coalesce(1).write.mode("overwrite").parquet(config.gold("ml_deg_curves"))
    )

    out = {
        "model": "GBTRegressor",
        "label": "pace_delta_pct (lap time vs race reference, percent)",
        "features": feature_names,
        "split": split_kind,
        "train_rows": n_train,
        "test_rows": n_test,
        "params": {"maxIter": gbt_model.getOrDefault("maxIter"),
                   "maxDepth": gbt_model.getOrDefault("maxDepth"),
                   "tuned": args.tune},
        "metrics": metrics,
        "feature_importances": importances,
        "train_partitions": train.rdd.getNumPartitions(),
    }
    print(f"[ml] {metrics}")
    save_json("ml_metrics", out)
    spark.stop()


if __name__ == "__main__":
    main()
