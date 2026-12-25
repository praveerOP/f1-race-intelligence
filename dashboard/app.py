"""Streamlit dashboard: ask questions, look at races, see how the pipeline performs.

What:  Five pages. Ask (RAG assistant), Races, Teams, Performance, About.
How:   Reads the small gold Parquet tables with pandas. The lap chart reads
       silver lap_times with a partition filter on year, so only one season
       folder is opened (the same partition pruning idea as E1).
       Colours and font are set in .streamlit/config.toml.
When:  After the pipeline has run.  make dashboard  ->  http://localhost:8501
"""
import json
import os
import sys

import altair as alt
import pandas as pd
import streamlit as st

ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# snapshot/ holds a committed copy of the gold tables and results (made with
# scripts/make_snapshot.sh) so the dashboard can be hosted without Spark, e.g.
# on Streamlit Community Cloud. A local pipeline run always takes precedence.
SNAPSHOT = os.path.join(ROOT, "snapshot")
_LOCAL_LAKE = os.environ.get("LAKE_PATH", os.path.join(ROOT, "data", "lake"))
_LOCAL_RESULTS = os.path.join(ROOT, "results")
LAKE = _LOCAL_LAKE if os.path.isdir(os.path.join(_LOCAL_LAKE, "gold")) else os.path.join(SNAPSHOT, "lake")
RESULTS = (_LOCAL_RESULTS if os.path.exists(os.path.join(_LOCAL_RESULTS, "bronze_report.json"))
           else os.path.join(SNAPSHOT, "results"))

RED, GREY, TEXT = "#E10600", "#5C5C68", "#C8C8D0"
# Close to each team's livery. Teams not listed are drawn in grey.
TEAMS = {
    "Ferrari": "#E8002D", "Mercedes": "#27F4D2", "Red Bull": "#3671C6", "McLaren": "#FF8000",
    "Aston Martin": "#229971", "Alpine F1 Team": "#0093CC", "Williams": "#64C4FF", "RB F1 Team": "#6692FF",
    "Haas F1 Team": "#B6BABD", "Sauber": "#52E252", "Audi": "#D8D8DC", "Cadillac": "#C9A95C",
    "AlphaTauri": "#5E8FAA", "Alfa Romeo": "#C92D4B", "Renault": "#FFF500", "Racing Point": "#F596C8",
    "Force India": "#F596C8", "Toro Rosso": "#469BFF", "Lotus F1": "#C8A24B", "Brawn": "#D6F03C",
    "Team Lotus": "#C8A24B", "Benetton": "#2DB7E0", "Jordan": "#F7D117", "BMW Sauber": "#8FB4E0", "Honda": "#D9D9D9",
    "Caterham": "#0B7A3B", "Marussia": "#A3283A", "Manor Marussia": "#A3283A",
}

st.set_page_config(page_title="F1 Race Intelligence", page_icon="🏁", layout="centered")


# ------------------------------------------------------------------------ data
@st.cache_data
def gold(name):
    path = os.path.join(LAKE, "gold", name)
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data
def race_laps(year, race_id):
    path = os.path.join(LAKE, "silver", "lap_times")
    columns = ["race_id", "driver_id", "lap", "lap_ms", "is_clean"]
    # The hosted snapshot only carries recent seasons of the lap table.
    if not os.path.isdir(os.path.join(path, f"year={int(year)}")):
        return pd.DataFrame(columns=columns)
    df = pd.read_parquet(path, columns=columns, filters=[("year", "=", int(year))])
    return df[(df["race_id"] == race_id) & df["is_clean"]]


def results_json(name):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------- helpers
def missing():
    st.info("No data yet. Run the pipeline first (see README).")


def team_color(name):
    return TEAMS.get(name, GREY)


def bars(labels, values, title, colors, fmt=".2f"):
    """Horizontal bars in the given order, with the value written next to each bar."""
    df = pd.DataFrame({"label": list(labels), "value": list(values), "color": list(colors)})
    df["end"] = df["value"].clip(lower=0)  # labels of negative bars start at the zero line
    y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=260, labelPadding=8))
    hidden = alt.Axis(grid=False, labels=False, ticks=False, domain=False)
    tip = [alt.Tooltip("label", title=" "), alt.Tooltip("value", format=fmt, title=title)]
    bar = alt.Chart(df).mark_bar(size=14).encode(
        y=y, x=alt.X("value:Q", title=None, axis=hidden), color=alt.Color("color:N", scale=None), tooltip=tip)
    text = alt.Chart(df).mark_text(align="left", dx=6, color=TEXT).encode(y=y, x="end:Q", text=alt.Text("value:Q", format=fmt))
    st.altair_chart((bar + text).properties(height=alt.Step(26)), width="stretch")


def pick_race(df):
    """Season and race selectors side by side. Returns (year, race_id)."""
    left, right = st.columns([1, 3])
    year = left.selectbox("Season", sorted(df["year"].unique(), reverse=True))
    races = df[df["year"] == year][["race_id", "round", "race_name"]].drop_duplicates().sort_values("round")
    names = dict(zip(races["race_id"], races["race_name"]))
    return year, right.selectbox("Race", list(names), format_func=names.get)


def podium(race_id):
    results = gold("race_results")
    if results.empty:
        return
    top = results[(results["race_id"] == race_id) & (results["finish_position"] <= 3)].sort_values("finish_position")
    if top.empty:
        return
    for col, r in zip(st.columns(len(top)), top.itertuples()):
        with col.container(border=True):
            st.caption(f"P{int(r.finish_position)}")
            st.markdown(f"**{r.driver_name}**  \n{r.constructor_name}")


# ----------------------------------------------------------------------- pages
def page_ask():
    import assistant  # loaded on demand: the other pages do not need the AI libraries
    assistant.page()


def page_races():
    st.title("Races")
    pace, stints = gold("driver_race_pace"), gold("stint_degradation")
    if pace.empty:
        return missing()
    year, race_id = pick_race(pace)
    podium(race_id)
    pace_tab, tyre_tab, lap_tab = st.tabs(["Pace", "Tyres", "Laps"])

    race = pace[pace["race_id"] == race_id].sort_values("pace_rank")
    teams = dict(zip(race["driver_id"], race["constructor_name"]))
    with pace_tab:
        st.caption("Median clean lap against the race median, in percent. Lower is faster.")
        bars(race["driver_name"], race["pace_delta_pct"], "% against the race median",
             race["constructor_name"].map(team_color), "+.2f")

    with tyre_tab:
        s = stints[stints["race_id"] == race_id] if not stints.empty else stints
        if s.empty:
            st.caption("Tyre data starts in 2011.")
        else:
            st.caption("Time lost per lap as the tyres age, in milliseconds, corrected for fuel.")
            s = s.assign(weighted=s["deg_ms_per_lap"] * s["clean_laps"])
            s = s.groupby(["driver_id", "driver_name"], as_index=False)[["weighted", "clean_laps"]].sum()
            s = s.assign(loss=s["weighted"] / s["clean_laps"]).sort_values("loss")
            bars(s["driver_name"], s["loss"], "ms per lap", s["driver_id"].map(teams).map(team_color), ".0f")

    with lap_tab:
        laps = race_laps(year, race_id)
        if laps.empty:
            st.caption("Lap times are not included for this season in the hosted demo.")
        else:
            names = dict(zip(race["driver_id"], race["driver_name"]))
            pick = st.multiselect("Drivers", list(names), default=list(names)[:3], format_func=names.get)
            laps = laps[laps["driver_id"].isin(pick)]
            laps = laps.assign(driver=laps["driver_id"].map(names), seconds=laps["lap_ms"] / 1000)
            # Team mates share a colour, so the second one of a team gets a dashed line.
            order = [names[d] for d in pick]
            seen, dashes = set(), []
            for d in pick:
                dashes.append([5, 3] if teams[d] in seen else [1, 0])
                seen.add(teams[d])
            st.altair_chart(alt.Chart(laps).mark_line(strokeWidth=2).encode(
                x=alt.X("lap:Q", title="Lap", axis=alt.Axis(grid=False)),
                y=alt.Y("seconds:Q", title="Lap time (s)", scale=alt.Scale(zero=False)),
                color=alt.Color("driver:N", title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=order, range=[team_color(teams[d]) for d in pick])),
                strokeDash=alt.StrokeDash("driver:N", title=None, scale=alt.Scale(domain=order, range=dashes)),
                tooltip=["driver", "lap", alt.Tooltip("seconds", format=".3f")]), width="stretch")


def page_teams():
    st.title("Teams")
    pits, strategy = gold("pit_stop_summary"), gold("strategy_by_circuit")
    if pits.empty:
        return missing()
    pit_tab, strategy_tab = st.tabs(["Pit stops", "Strategy"])
    with pit_tab:
        year = st.selectbox("Season", sorted(pits["year"].unique(), reverse=True))
        st.caption("Median time in the pit lane, entry to exit, in seconds.")
        df = pits[pits["year"] == year].sort_values("median_pit_ms")
        bars(df["constructor_name"], df["median_pit_ms"] / 1000, "seconds",
             df["constructor_name"].map(team_color), ".1f")
    with strategy_tab:
        circuit = st.selectbox("Circuit", sorted(strategy["circuit_name"].dropna().unique()))
        df = strategy[strategy["circuit_name"] == circuit]
        df = df.assign(gain=df["avg_positions_gained"].fillna(0) * df["drivers"])
        agg = df.groupby("n_stops").agg(drivers=("drivers", "sum"), wins=("wins", "sum"), gain=("gain", "sum"))
        agg["gain"] /= agg["drivers"]
        st.caption(f"Results by number of pit stops, {df['year'].min()} to {df['year'].max()}.")
        st.dataframe(agg.reset_index(), hide_index=True, column_config={
            "n_stops": "Stops", "drivers": "Drivers", "wins": "Wins",
            "gain": st.column_config.NumberColumn("Places gained on average", format="%+.1f")})


EXPERIMENTS = {
    # key: (short name, what the bars show, field, divide by, names of the variants)
    "E1": ("Partition pruning", "MB read for one season", "input_bytes", 1e6, ["Partitioned by season", "Flat files"]),
    "E2": ("Join strategy", "MB shuffled", "shuffle_write_bytes", 1e6, ["Broadcast", "Sort merge", "Shuffle hash"]),
    "E3": ("Shuffle partitions", "Seconds", "seconds_median", 1, None),
    "E5": ("Combiners", "MB shuffled", "shuffle_write_bytes", 1e6,
           ["groupByKey", "reduceByKey", "aggregateByKey", "DataFrame"]),
    "E6": ("Caching", "Seconds for three queries", "seconds_median", 1, ["No cache", "Build the cache", "Cached"]),
    "E7": ("Bucketing", "MB shuffled in a join", "shuffle_write_bytes", 1e6, ["Not bucketed", "Bucketed"]),
}


def page_performance():
    st.title("Performance")
    exp, scaling, model = results_json("experiments"), os.path.join(RESULTS, "scaling.csv"), results_json("ml_metrics")
    if not exp:
        return missing()
    spark_tab, scale_tab, search_tab, model_tab = st.tabs(["Spark", "Scaling", "Search quality", "Pace model"])

    with spark_tab:
        done = [k for k in EXPERIMENTS if k in exp["experiments"]]
        key = st.pills("Experiment", done, default=done[0], format_func=lambda k: EXPERIMENTS[k][0],
                       label_visibility="collapsed") or done[0]
        _, title, field, unit, names = EXPERIMENTS[key]
        variants = exp["experiments"][key]["variants"]
        names = names or [v["name"].rsplit("_", 1)[-1] for v in variants]
        values = [v.get(field, 0) / unit for v in variants]
        best = min(range(len(values)), key=values.__getitem__)
        st.caption(f"{title}. Less is better.")
        bars(names, values, title, [RED if i == best else GREY for i in range(len(values))])

    with scale_tab:
        if os.path.exists(scaling):
            df = pd.read_csv(scaling).drop_duplicates(["scale", "cores"], keep="last")
            df["data"] = (df["rows"] / 1e6).map("{:.1f}M rows".format)
            st.caption("Seconds for the core workload. More cores only pay off when there is enough data.")
            st.altair_chart(alt.Chart(df).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("cores:O", title="Cores", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("seconds_median:Q", title="Seconds"),
                color=alt.Color("data:N", title=None, sort=list(df.sort_values("rows")["data"].unique()),
                                legend=alt.Legend(orient="top"), scale=alt.Scale(range=[GREY, "#A9A9B4", RED])),
                tooltip=["data", "cores", "seconds_median"]), width="stretch")

    with search_tab:
        report = results_json("rag_eval")
        if report:
            names = {"bm25": "Keywords", "dense": "Vectors", "hybrid": "Hybrid", "hybrid + rerank": "Hybrid + reranker"}
            scores = {names.get(k, k): v["test"] for k, v in report["configs"].items()}
            n = next(iter(scores.values()))["n"]
            st.caption(f"How often the first result is a right one, in percent, on {n} held-out questions.")
            values = [100 * s["hit@1"] for s in scores.values()]
            bars(scores, values, "% right first result", [RED if v == max(values) else GREY for v in values], ".0f")

    with model_tab:
        if model:
            m = model["metrics"]
            a, b, c = st.columns(3)
            a.metric("Model error (RMSE)", f"{m['rmse']:.2f}%")
            b.metric("Baseline error", f"{m['baseline_rmse']:.2f}%")
            c.metric("R²", f"{m['r2']:.2f}")
            verdict = "beats" if m["rmse"] < m["baseline_rmse"] else "does not beat"
            st.caption(f"The Spark MLlib model {verdict} a simple average on unseen seasons. "
                       "Tyre compound, traffic and weather are not in the data.")


def page_about():
    st.title("About")
    st.write("Formula 1 data, processed on an Apache Spark cluster into a Parquet data lake, "
             "with a search and SQL assistant on top.")
    silver, rag, results = results_json("silver_report"), results_json("rag_report"), gold("race_results")
    if silver and not results.empty:
        cols = st.columns(4)
        cols[0].metric("Laps", f"{silver['lap_times']['rows'] / 1000:,.0f}K")
        cols[1].metric("Races", f"{results['race_id'].nunique():,}")
        cols[2].metric("Seasons", results["year"].nunique())
        cols[3].metric("Documents", f"{rag['documents']:,}" if rag else "0")
    st.markdown("[Code on GitHub](https://github.com/praveerOP/f1-race-intelligence)  \n"
                "[How the assistant works](https://github.com/praveerOP/f1-race-intelligence/blob/main/docs/ai-assistant.md)")
    st.caption("Data: Ergast Formula 1 tables, CC0. An unofficial student project, not associated with Formula 1.")


PAGES = {"Ask": page_ask, "Races": page_races, "Teams": page_teams,
         "Performance": page_performance, "About": page_about}

st.sidebar.markdown("### 🏁 F1 Race Intelligence")
PAGES[st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")]()
