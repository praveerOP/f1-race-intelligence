"""Turn structured race data into short documents for retrieval.

Everything here is plain Python (no Spark), so the same functions run inside
Spark executors (jobs/07_build_rag_corpus.py) and in unit tests.

Design choices
* One document per idea, not per fixed number of tokens. A race gives a
  "result" document and, when lap data exists, an "analysis" document.
* Every document starts with a title that names the race, year and circuit.
  A chunk taken out of context still says what it is about.
* Text is generated from tables, so each number can be traced to a source row.
"""
import math
import re

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

POINTS_NOTE = ("Points are the sum of Grand Prix points in this dataset. Sprint points and "
               "historic dropped-score rules are not applied, so this is not the official championship order.")


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _num(value, digits=0):
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _lap(ms):
    minutes, rest = divmod(int(ms), 60000)
    return f"{minutes}:{rest / 1000:06.3f}"


def _grid(grid):
    return "from the pit lane or without a grid slot" if _missing(grid) or grid < 1 else f"from P{int(grid)}"


def race_title(race):
    return f"{race['year']} {race['race_name']} (round {race['round']}, {race['race_date']})"


def render_race_result(race):
    """race: dict with race fields and `results`, a list ordered by finishing position."""
    results = race["results"]
    lines = [f"{race_title(race)} at {race['circuit_name']}, {race['location']}, {race['country']}: race result."]
    classified = [r for r in results if not _missing(r["finish_position"])]
    if classified:
        win = classified[0]
        lines.append(f"Winner: {win['driver_name']} for {win['constructor_name']}, started {_grid(win['grid'])}.")
        lines.append("Top 10: " + "; ".join(
            f"{int(r['finish_position'])}. {r['driver_name']} ({r['constructor_name']}, started {_grid(r['grid'])})"
            for r in classified[:10]) + ".")
        moved = [r for r in classified if not _missing(r["grid"]) and r["grid"] >= 1]
        if moved:
            best = max(moved, key=lambda r: r["grid"] - r["finish_position"])
            gain = int(best["grid"] - best["finish_position"])
            if gain > 0:
                lines.append(f"Biggest climb: {best['driver_name']} gained {gain} places "
                             f"(P{int(best['grid'])} to P{int(best['finish_position'])}).")
    out = [r for r in results if _missing(r["finish_position"])]
    if out:
        lines.append("Not classified: " + "; ".join(f"{r['driver_name']} ({r['status']})" for r in out[:12]) + ".")
    return " ".join(lines)


def render_race_analysis(race):
    """Pace, tyre and pit stop summary. Returns None when there is no lap data."""
    if not race.get("pace"):
        return None
    lines = [f"{race_title(race)} at {race['circuit_name']}: race pace, tyre degradation and pit stop analysis."]
    pace = race["pace"]
    lines.append("Fastest race pace (median clean lap against the race median): " + "; ".join(
        f"{p['driver_name']} ({p['constructor_name']}) {p['pace_delta_pct']:+.2f}%" for p in pace[:5]) + ".")
    best = min(pace, key=lambda p: p["best_lap_ms"])
    lines.append(f"Fastest clean lap: {best['driver_name']} {_lap(best['best_lap_ms'])}.")
    if race.get("stints"):
        slopes = sorted(s["deg_ms_per_lap"] for s in race["stints"])
        lines.append(f"Tyre degradation: median {_num(slopes[len(slopes) // 2])} ms lost per lap over {len(slopes)} stints.")
        long_stint = max(race["stints"], key=lambda s: s["clean_laps"])
        lines.append(f"Longest clean stint: {long_stint['driver_name']} with {long_stint['clean_laps']} laps.")
    if race.get("stops"):
        counts = {}
        for s in race["stops"]:
            counts[s["n_stops"]] = counts.get(s["n_stops"], 0) + 1
        lines.append("Pit stops per driver: " + ", ".join(
            f"{n} stop{'s' if n != 1 else ''}: {c} drivers" for n, c in sorted(counts.items())) + ".")
        winner = next((r for r in race["results"] if r["finish_position"] == 1), None)
        won = next((s for s in race["stops"] if winner and s["driver_id"] == winner["driver_id"]), None)
        if won:
            lines.append(f"The winner {winner['driver_name']} stopped {won['n_stops']} "
                         f"time{'s' if won['n_stops'] != 1 else ''}.")
    return " ".join(lines)


def render_driver_season(s):
    lines = [f"{s['driver_name']} {s['year']} Formula 1 season with {', '.join(s['teams'])}."]
    lines.append(f"{s['races']} races, {_num(s['points'], 2)} points (ranked {s['points_rank']} by points), "
                 f"{s['wins']} wins, {s['podiums']} podiums, {s['non_finishes']} non-finishes.")
    if s.get("won_races"):
        lines.append("Won: " + ", ".join(s["won_races"]) + ".")
    if not _missing(s.get("avg_pace_delta_pct")):
        lines.append(f"Average race pace {s['avg_pace_delta_pct']:+.2f}% against the race median.")
    lines.append(POINTS_NOTE)
    return " ".join(lines)


def render_circuit(c):
    lines = [f"{c['circuit_name']} in {c['location']}, {c['country']}: circuit profile."]
    lines.append(f"{c['n_races']} world championship races from {c['first_year']} to {c['last_year']}.")
    lines.append("Most wins, drivers: " + ", ".join(f"{n} ({k})" for n, k in c["top_drivers"]) + ".")
    lines.append("Most wins, teams: " + ", ".join(f"{n} ({k})" for n, k in c["top_teams"]) + ".")
    lines.append("Recent winners: " + ", ".join(f"{y} {n}" for y, n in c["recent_winners"]) + ".")
    if not _missing(c.get("median_deg")):
        lines.append(f"Typical tyre degradation since {c['deg_from']}: {_num(c['median_deg'])} ms lost per lap.")
    if c.get("winner_stops"):
        lines.append("Pit stops made by recent winners: " + ", ".join(f"{y}: {n}" for y, n in c["winner_stops"]) + ".")
    return " ".join(lines)


def split_markdown(text, max_chars=1400):
    """Split a markdown file into (heading path, body) chunks. Used for project docs."""
    chunks, path, body, in_code = [], [], [], False

    def flush():
        content = re.sub(r"\n{2,}", "\n", "\n".join(body)).strip()
        body.clear()
        while content:
            cut = content if len(content) <= max_chars else content[:max_chars].rsplit("\n", 1)[0] or content[:max_chars]
            chunks.append((" > ".join(path), cut.strip()))
            content = content[len(cut):].strip()

    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"^(#{1,4}) (.+)", line)
        if heading:
            flush()
            level = len(heading.group(1))
            path = path[:level - 1] + [heading.group(2).strip()]
        elif not line.startswith(("![", "[![")):
            body.append(line)
    flush()
    return [(p, c) for p, c in chunks if len(c) > 80]
