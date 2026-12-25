"""Stage 7: gold + silver  ->  embedded RAG corpus.

What:  Writes gold/rag_documents: one row per document with text, metadata and
       a 384 dimension embedding. Documents are race results, race analyses,
       driver seasons, circuit profiles and the project's own documentation.
How:   Each race is assembled with groupBy + collect_list, so all rows of a race
       meet on one executor. mapInPandas then renders the text and runs the
       embedding model INSIDE the executors: each task loads the ONNX model once
       and embeds its partition in batches. This is the usual way to scale
       embedding, because the work is CPU heavy and needs no shuffle.
       The model (bge-small-en-v1.5) runs locally. No API key, no data leaves
       the cluster.
When:  After 03_build_gold.py.
Output: lake/gold/rag_documents, results/rag_report.json
"""
import os
import time

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.utils import AnalysisException

from f1 import config
from f1.ai import corpus
from f1.metrics import save_json
from f1.spark_session import get_spark

PROJECT_FILES = ("README.md", "docs/architecture.md", "docs/ai-assistant.md")

DOC_SCHEMA = T.StructType([
    T.StructField("doc_id", T.StringType(), False),
    T.StructField("doc_type", T.StringType(), False),
    T.StructField("title", T.StringType(), False),
    T.StructField("text", T.StringType(), False),
    T.StructField("year", T.IntegerType()),
    T.StructField("race_id", T.IntegerType()),
    T.StructField("circuit_id", T.IntegerType()),
    T.StructField("driver_id", T.IntegerType()),
])


def races_nested(spark):
    """One row per race with its results, pace, stints and stops as arrays."""
    races = spark.read.parquet(config.silver("dim_races"))
    circuits = spark.read.parquet(config.silver("dim_circuits")).select(
        "circuit_id", "circuit_name", "location", "country")
    results = spark.read.parquet(config.gold("race_results"))
    pace = spark.read.parquet(config.gold("driver_race_pace"))
    stints = spark.read.parquet(config.gold("stint_degradation"))
    stops = spark.read.parquet(config.silver("fact_pit_stops"))

    def nest(df, order, cols, name):
        packed = F.sort_array(F.collect_list(F.struct(order, *[c for c in cols if c != order])))
        return df.groupBy("race_id").agg(packed.alias(name))

    return (
        races
        .join(F.broadcast(circuits), "circuit_id")
        .join(nest(results, "position_order",
                   ["driver_id", "driver_name", "constructor_name", "grid", "finish_position", "status"],
                   "results"), "race_id")
        .join(nest(pace.where("clean_laps >= 10"), "pace_rank",
                   ["driver_name", "constructor_name", "pace_delta_pct", "best_lap_ms"], "pace"), "race_id", "left")
        .join(nest(stints, "driver_id",
                   ["driver_name", "deg_ms_per_lap", "clean_laps"], "stints"), "race_id", "left")
        .join(nest(stops.groupBy("race_id", "driver_id").agg(F.count("*").cast("int").alias("n_stops")),
                   "driver_id", ["n_stops"], "stops"), "race_id", "left")
    )


def driver_seasons(spark):
    summary = spark.read.parquet(config.gold("driver_season_summary"))
    results = spark.read.parquet(config.gold("race_results"))
    extra = results.groupBy("driver_id", "year").agg(
        F.collect_set("constructor_name").alias("teams"),
        F.sort_array(F.collect_list(F.when(F.col("finish_position") == 1,
                                           F.struct("round", "race_name")))).alias("won"),
    )
    return summary.join(extra, ["driver_id", "year"]).withColumn("won_races", F.col("won.race_name")).drop("won")


def circuit_profiles(spark):
    """Few rows (one per circuit), assembled on the driver from small aggregates."""
    circuits = spark.read.parquet(config.silver("dim_circuits")).toPandas()
    winners = (spark.read.parquet(config.gold("race_results")).where("finish_position = 1")
               .select("race_id", "driver_id", "circuit_id", "year", "driver_name", "constructor_name").toPandas())
    deg = spark.read.parquet(config.gold("circuit_degradation")).toPandas()
    stops = (spark.read.parquet(config.silver("fact_pit_stops")).groupBy("race_id", "driver_id")
             .agg(F.count("*").alias("n_stops")).toPandas())
    winners = winners.merge(stops, on=["race_id", "driver_id"], how="left")
    rows = []
    for c in circuits.to_dict("records"):
        w = winners[winners["circuit_id"] == c["circuit_id"]].sort_values("year")
        if w.empty:
            continue
        d = deg[deg["circuit_id"] == c["circuit_id"]]
        recent = w.tail(5)
        c.update(
            n_races=int(w["race_id"].nunique()), first_year=int(w["year"].min()), last_year=int(w["year"].max()),
            top_drivers=[(n, int(k)) for n, k in w["driver_name"].value_counts().head(3).items()],
            top_teams=[(n, int(k)) for n, k in w["constructor_name"].value_counts().head(3).items()],
            recent_winners=[(int(y), n) for y, n in zip(recent["year"], recent["driver_name"])][::-1],
            winner_stops=[(int(y), int(n)) for y, n in zip(recent["year"], recent["n_stops"]) if pd.notna(n)][::-1],
            median_deg=float(d["median_deg_ms_per_lap"].median()) if len(d) else None,
            deg_from=int(d["year"].min()) if len(d) else None,
        )
        rows.append(("circuit-%d" % c["circuit_id"], "circuit", f"{c['circuit_name']} circuit profile",
                     corpus.render_circuit(c), None, None, int(c["circuit_id"]), None))
    return rows


def project_docs():
    docs = []
    for path in PROJECT_FILES:
        with open(os.path.join(config.PROJECT_ROOT, path), encoding="utf-8") as fh:
            for i, (heading, body) in enumerate(corpus.split_markdown(fh.read())):
                name = os.path.splitext(os.path.basename(path))[0].lower()
                docs.append((f"project-{name}-{i:03d}", "project", heading,
                             f"Project documentation, {heading}.\n{body}", None, None, None, None))
    return docs


def render_races(batches):
    for batch in batches:
        docs = []
        for r in batch.to_dict("records"):
            race = {k: ([dict(x) for x in v] if k in ("results", "pace", "stints", "stops") and v is not None else v)
                    for k, v in r.items()}
            title = corpus.race_title(race)
            base = (int(race["year"]), int(race["race_id"]), int(race["circuit_id"]), None)
            docs.append((f"race-{race['race_id']}-result", "race_result", f"{title}: result",
                         corpus.render_race_result(race), *base))
            analysis = corpus.render_race_analysis(race)
            if analysis:
                docs.append((f"race-{race['race_id']}-analysis", "race_analysis", f"{title}: analysis", analysis, *base))
        yield pd.DataFrame(docs, columns=DOC_SCHEMA.names)


def render_seasons(batches):
    for batch in batches:
        docs = [(f"season-{s['driver_id']}-{s['year']}", "driver_season", f"{s['driver_name']} {s['year']} season",
                 corpus.render_driver_season({**s, "teams": sorted(s["teams"]), "won_races": list(s["won_races"])}),
                 int(s["year"]), None, None, int(s["driver_id"])) for s in batch.to_dict("records")]
        yield pd.DataFrame(docs, columns=DOC_SCHEMA.names)


def embed(batches):
    """Runs in each executor. The model is loaded once per task, not once per row."""
    import numpy as np
    from fastembed import TextEmbedding

    model = TextEmbedding(corpus.EMBED_MODEL, threads=1)
    for batch in batches:
        vectors = np.stack(list(model.embed(batch["text"].tolist(), batch_size=64)))
        # float16 halves the size on disk. Cosine ranking does not change in practice.
        batch["embedding"] = [v.astype("float16").tobytes() for v in vectors]
        yield batch


def previous_embeddings(spark):
    """(text, embedding) of the last run, or empty. Checkpointed because the job
    overwrites the table it reads from."""
    try:
        old = spark.read.parquet(config.gold("rag_documents")).select("text", "embedding")
    except AnalysisException:
        return spark.createDataFrame([], "text string, embedding binary")
    return old.dropDuplicates(["text"]).localCheckpoint()


def main():
    spark = get_spark("f1-07-rag-corpus")
    # Arrow batches of 256 documents keep executor memory flat.
    spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "256")
    start = time.time()

    race_docs = races_nested(spark).mapInPandas(render_races, DOC_SCHEMA)
    season_docs = driver_seasons(spark).mapInPandas(render_seasons, DOC_SCHEMA)
    small_docs = spark.createDataFrame(circuit_profiles(spark) + project_docs(), DOC_SCHEMA)
    docs = race_docs.unionByName(season_docs).unionByName(small_docs)

    docs = docs.localCheckpoint()
    schema = T.StructType(DOC_SCHEMA.fields + [T.StructField("embedding", T.BinaryType(), False)])

    # Incremental indexing: a document whose text did not change keeps its vector.
    known = previous_embeddings(spark)
    reused = docs.join(known, "text").select(*schema.names)
    new = docs.join(known, "text", "left_anti").select(*DOC_SCHEMA.names)
    n_new = new.count()

    # Embedding dominates the run time, so spread rows evenly over all cores.
    cores = spark.sparkContext.defaultParallelism
    embedded = new.repartition(cores * 2).mapInPandas(embed, schema).unionByName(reused)
    # repartition(1), not coalesce(1): coalesce is a narrow step and would pull the
    # embedding stage into a single task.
    embedded.repartition(1).sortWithinPartitions("doc_id").write.mode("overwrite").parquet(config.gold("rag_documents"))

    out = spark.read.parquet(config.gold("rag_documents"))
    counts = {r["doc_type"]: r["count"] for r in out.groupBy("doc_type").count().collect()}
    report = {"documents": sum(counts.values()), "embedded_this_run": n_new, "by_type": counts, "model": corpus.EMBED_MODEL,
              "dimensions": corpus.EMBED_DIM, "cores": cores, "seconds": round(time.time() - start, 1)}
    save_json("rag_report", report)
    print(f"[rag] {report}")
    spark.stop()


if __name__ == "__main__":
    main()
