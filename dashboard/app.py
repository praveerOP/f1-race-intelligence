"""Streamlit dashboard over the gold tables and the experiment results.

What:  Interactive pages for race pace, tyre degradation, pit stops, strategy,
       the ML model and the data distribution experiments.
How:   Reads the small gold Parquet tables with pandas/pyarrow. The lap chart
       reads silver lap_times with a partition filter on year, so pyarrow only
       opens the year=<year> folder (the same partition pruning idea as E1).
When:  After the pipeline has run.  make dashboard  ->  http://localhost:8501
"""
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# snapshot/ holds a committed copy of the gold tables and results (made with
# scripts/make_snapshot.sh) so the dashboard can be hosted without Spark, e.g.
# on Streamlit Community Cloud. A local pipeline run always takes precedence.
SNAPSHOT = os.path.join(ROOT, "snapshot")
_LOCAL_LAKE = os.environ.get("LAKE_PATH", os.path.join(ROOT, "data", "lake"))
_LOCAL_RESULTS = os.path.join(ROOT, "results")
LAKE = _LOCAL_LAKE if os.path.isdir(os.path.join(_LOCAL_LAKE, "gold")) else os.path.join(SNAPSHOT, "lake")
RESULTS = (_LOCAL_RESULTS if os.path.exists(os.path.join(_LOCAL_RESULTS, "bronze_report.json"))
           else os.path.join(SNAPSHOT, "results"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="F1 Race Intelligence", layout="wide")


@st.cache_data
def gold(name):
    path = os.path.join(LAKE, "gold", name)
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data
def race_laps(year, race_id):
    path = os.path.join(LAKE, "silver", "lap_times")
    # The hosted snapshot only carries recent seasons of the lap table.
    if not os.path.isdir(os.path.join(path, f"year={int(year)}")):
        return pd.DataFrame(columns=["race_id", "driver_id", "lap", "lap_ms", "stint", "is_clean"])
    df = pd.read_parquet(
        path,
        columns=["race_id", "driver_id", "lap", "lap_ms", "stint", "is_clean"],
        filters=[("year", "=", int(year))],
    )
    return df[df["race_id"] == race_id]


def results_json(name):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def label_drivers(df):
    """Old drivers have no 3 letter code, fall back to the full name."""
    df = df.copy()
    df["driver_code"] = df["driver_code"].fillna(df["driver_name"])
    return df


def missing(what):
    st.info(f"{what} not found yet. Run the pipeline first (see README).")


def page_overview():
    st.title("F1 Race Intelligence")
    st.write("A distributed F1 analytics pipeline on Apache Spark. Raw Ergast CSVs are "
             "ingested into a bronze, silver and gold Parquet data lake, analysed with "
             "distributed aggregations, used to train a Spark MLlib model, and used to "
             "measure data distribution techniques.")
    cols = st.columns(3)
    for col, name in zip(cols, ("bronze_report", "silver_report", "gold_report")):
        rep = results_json(name)
        with col:
            st.subheader(name.replace("_report", "").title())
            if rep:
                st.dataframe(pd.DataFrame(
                    [{"table": t, "rows": v.get("rows")} for t, v in rep.items()]
                ), hide_index=True)
            else:
                st.caption("not run yet")
    silver = results_json("silver_report")
    if silver and "lap_times" in silver:
        st.subheader("lap_times rows per year partition")
        per_year = pd.Series(silver["lap_times"]["rows_per_year"]).rename("rows")
        st.bar_chart(per_year)


def page_pace():
    pace = gold("driver_race_pace")
    if pace.empty:
        return missing("gold/driver_race_pace")
    st.title("Race pace")
    year = st.selectbox("Season", sorted(pace["year"].unique(), reverse=True))
    races = pace[pace["year"] == year][["race_id", "round", "race_name"]].drop_duplicates().sort_values("round")
    race_name = st.selectbox("Race", races["race_name"].tolist())
    race_id = races[races["race_name"] == race_name]["race_id"].iloc[0]
    df = label_drivers(pace[pace["race_id"] == race_id].sort_values("pace_rank"))
    st.caption("Median clean lap relative to the race reference lap (negative is faster).")
    st.bar_chart(df.set_index("driver_code")["pace_delta_pct"])
    st.dataframe(df[["pace_rank", "driver_name", "constructor_name", "clean_laps",
                     "median_lap_ms", "best_lap_ms", "pace_delta_pct"]], hide_index=True)


def page_degradation():
    stints = gold("stint_degradation")
    circ = gold("circuit_degradation")
    if stints.empty:
        return missing("gold/stint_degradation")
    st.title("Tyre degradation")
    year = st.selectbox("Season", sorted(stints["year"].unique(), reverse=True))
    races = stints[stints["year"] == year][["race_id", "round", "race_name"]].drop_duplicates().sort_values("round")
    race_name = st.selectbox("Race", races["race_name"].tolist())
    race_id = races[races["race_name"] == race_name]["race_id"].iloc[0]
    df = label_drivers(stints[stints["race_id"] == race_id]).sort_values(["driver_code", "stint"])
    st.caption("Slope of fuel corrected lap time against tyre age (ms per lap).")
    st.dataframe(df[["driver_name", "constructor_name", "stint", "first_clean_lap",
                     "last_clean_lap", "clean_laps", "deg_ms_per_lap"]], hide_index=True)

    drivers = df[["driver_id", "driver_code"]].drop_duplicates()
    pick = st.multiselect("Lap chart drivers", drivers["driver_code"].tolist(),
                          default=drivers["driver_code"].tolist()[:3])
    laps = race_laps(year, race_id)
    if laps.empty:
        st.caption("Lap-by-lap chart is not included for this season in the hosted demo.")
    else:
        laps = laps[laps["is_clean"]].merge(drivers, on="driver_id")
        laps = laps[laps["driver_code"].isin(pick)]
    if not laps.empty and "driver_code" in laps:
        st.line_chart(laps.pivot_table(index="lap", columns="driver_code", values="lap_ms"))

    if not circ.empty:
        st.subheader("Median degradation by circuit")
        c = circ[circ["year"] == year].sort_values("median_deg_ms_per_lap", ascending=False)
        st.bar_chart(c.set_index("circuit_name")["median_deg_ms_per_lap"])


def page_pits():
    pits = gold("pit_stop_summary")
    if pits.empty:
        return missing("gold/pit_stop_summary")
    st.title("Pit stops")
    st.caption("Pit lane time (entry to exit), not stationary time.")
    year = st.selectbox("Season", sorted(pits["year"].unique(), reverse=True))
    df = pits[pits["year"] == year].sort_values("median_pit_ms")
    st.bar_chart(df.set_index("constructor_name")["median_pit_ms"] / 1000)
    st.dataframe(df[["constructor_name", "stops", "median_pit_ms", "p90_pit_ms", "fastest_pit_ms"]],
                 hide_index=True)


def page_strategy():
    strat = gold("strategy_by_circuit")
    if strat.empty:
        return missing("gold/strategy_by_circuit")
    st.title("Strategy by circuit")
    circuit = st.selectbox("Circuit", sorted(strat["circuit_name"].dropna().unique()))
    df = strat[strat["circuit_name"] == circuit].copy()
    df["gain_x_drivers"] = df["avg_positions_gained"].fillna(0) * df["drivers"]
    df["finish_x_drivers"] = df["avg_finish"] * df["drivers"]
    agg = df.groupby("n_stops").agg(
        drivers=("drivers", "sum"), wins=("wins", "sum"),
        gain=("gain_x_drivers", "sum"), finish=("finish_x_drivers", "sum"),
    )
    agg["avg_positions_gained"] = agg["gain"] / agg["drivers"]
    agg["avg_finish"] = agg["finish"] / agg["drivers"]
    st.dataframe(agg[["drivers", "wins", "avg_positions_gained", "avg_finish"]])
    st.bar_chart(agg["avg_positions_gained"])


def page_ml():
    metrics = results_json("ml_metrics")
    if not metrics:
        return missing("results/ml_metrics.json")
    st.title("Lap pace model (Spark MLlib GBT)")
    m = metrics["metrics"]
    cols = st.columns(4)
    cols[0].metric("Test RMSE (pct)", m["rmse"])
    cols[1].metric("Baseline RMSE", m["baseline_rmse"])
    cols[2].metric("MAE", m["mae"])
    cols[3].metric("R2", m["r2"])
    st.caption(f"Split: {metrics['split']}. Train rows {metrics['train_rows']:,}, "
               f"test rows {metrics['test_rows']:,}.")
    st.bar_chart(pd.Series(metrics["feature_importances"]).sort_values(ascending=False))
    curves = gold("ml_deg_curves")
    if not curves.empty:
        st.subheader("Predicted pace vs tyre age")
        pick = st.multiselect("Circuits", sorted(curves["circuit_name"].dropna().unique()),
                              default=sorted(curves["circuit_name"].dropna().unique())[:4])
        c = curves[curves["circuit_name"].isin(pick)]
        st.line_chart(c.pivot_table(index="lap_in_stint", columns="circuit_name",
                                    values="predicted_pace_delta_pct"))


def page_experiments():
    st.title("Data distribution experiments")
    exp = results_json("experiments")
    if not exp:
        return missing("results/experiments.json")
    st.json(exp.get("cluster", {}), expanded=False)
    for key, e in sorted(exp.get("experiments", {}).items()):
        st.subheader(f"{key}: {e['name'].replace('_', ' ')}")
        if e.get("question"):
            st.caption(e["question"])
        rows = []
        for v in e.get("variants", []):
            rows.append({
                "variant": v["name"],
                "seconds (median)": v.get("seconds_median"),
                "input MB": round(v.get("input_bytes", 0) / 1e6, 2),
                "shuffle write MB": round(v.get("shuffle_write_bytes", 0) / 1e6, 2),
                "tasks": v.get("tasks"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        fig_dir = os.path.join(RESULTS, "figures")
        if os.path.isdir(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                if f.startswith(key.lower() + "_"):
                    st.image(os.path.join(fig_dir, f))
    scaling = os.path.join(RESULTS, "scaling.csv")
    if os.path.exists(scaling):
        st.subheader("Scalability")
        df = pd.read_csv(scaling)
        st.dataframe(df, hide_index=True)
        for f in ("scaling_strong.png", "scaling_data_size.png"):
            p = os.path.join(RESULTS, "figures", f)
            if os.path.exists(p):
                st.image(p)


def page_assistant():
    import assistant  # loaded on demand: the other pages do not need the AI libraries
    assistant.page(results_json)


PAGES = {
    "Overview": page_overview,
    "Ask the race engineer": page_assistant,
    "Race pace": page_pace,
    "Tyre degradation": page_degradation,
    "Pit stops": page_pits,
    "Strategy": page_strategy,
    "ML model": page_ml,
    "Distribution experiments": page_experiments,
}

choice = st.sidebar.radio("Page", list(PAGES))
PAGES[choice]()
