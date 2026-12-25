# Course notes

Scope changes after the proposal feedback, and the team's work plan.

## What changed after the professor's feedback

The feedback said the first proposal was overscoped and that the project is graded on data distribution techniques, not on generative AI. So the scope is now split into a small core and optional stretch goals.

| Area | Original proposal | Now |
|---|---|---|
| Data distribution experiments | not planned | **Core.** 7 controlled experiments plus a scaling study, all measured |
| Spark batch processing | one of many parts | **Core.** bronze, silver, gold pipeline on a 2 worker cluster |
| Data lake | S3 + Parquet | **Core.** Parquet lake, partitioned by season. Local shared folder by default, S3 by changing one variable |
| Machine learning | two models | **Core.** one Spark MLlib GBT model (lap pace and tyre degradation) |
| Dashboard | React or Streamlit | Light. small Streamlit app to present results |
| Kafka + Structured Streaming | core | **Stretch.** code included, run only if time permits |
| RAG, vector DB, LLM, query routing | core | **Stretch.** Built after the course project, see `docs/ai-assistant.md` |
| Multiple data sources (OpenF1 telemetry) | core | Dropped. one clean, well known dataset instead |

Revised objectives (can be pasted into the updated proposal):

1. Build a Parquet data lake (bronze, silver, gold) for F1 race data with Spark.
2. Partition and lay out the data so that common queries read as little data as possible.
3. Compute race pace, tyre degradation, pit stop and strategy analytics with distributed aggregations and joins.
4. Train one distributed ML model (Spark MLlib) for lap pace and tyre degradation.
5. Measure the effect of partition pruning, join strategy, shuffle partition count, skew handling, map side combining, caching and bucketing.
6. Measure strong and weak scalability on 1, 2 and 4 executor cores.
7. Stretch: live lap replay through Kafka with Spark Structured Streaming. RAG assistant only if everything else is done.

## Five day plan and team split

Suggested split, change it as the team prefers.

| Day | Mohit | Adwait | Praveer |
|---|---|---|---|
| 1 | Docker cluster up, `make smoke` passes on all 3 laptops | Kaggle download, bronze and silver on real data, check counts | Read gold and ML code, check silver columns for ML |
| 2 | Scaling study runs, tune worker memory if needed | Gold tables, sanity check numbers (known races, known fast teams) | ML model, compare with baseline, try `--tune` |
| 3 | Kafka stretch only if Days 1 and 2 are done | Experiments E1 to E4, read plans, note findings | Experiments E5 to E7 |
| 4 | Figures, dashboard screenshots | Report: design and experiments sections | Report: ML section and dashboard |
| 5 | Final full rerun on one machine, record versions | Slides | Slides, rehearsal |
