"""Read-only SQL over the gold tables, safe to hand to a language model.

The model writes the SQL, so the query is untrusted input. Protection does not
rely on spotting bad words in the text:
* tables are copied into an in-memory DuckDB, so nothing on disk can change
* external access is switched off and the configuration is locked, so a query
  cannot read files, reach the network or load extensions
* the parser must report exactly one SELECT statement, and it runs inside a
  read-only transaction
* rows, memory and run time are capped
"""
import os
import threading

import duckdb

from f1.ai.paths import gold_dir

MAX_ROWS = 50
TIMEOUT_S = 5
TABLES = {
    "race_results": "One row per driver per race, 1950 on. finish_position is NULL when not classified, "
                    "grid 0 means pit lane start. status explains retirements.",
    "driver_race_pace": "Race pace per driver per race, where lap data exists (1982 on). pace_delta_pct is the median "
                        "clean lap against the race median, negative is faster. pace_rank 1 is fastest.",
    "stint_degradation": "Tyre degradation per stint (2011 on). deg_ms_per_lap is time lost per lap, fuel corrected.",
    "circuit_degradation": "Median tyre degradation per circuit and season (2011 on).",
    "pit_stop_summary": "Pit lane time per team and season in ms (entry to exit, not stationary time).",
    "strategy_by_circuit": "Results by number of pit stops, per circuit and season.",
    "driver_season_summary": "Season totals per driver. points exclude sprints and dropped-score rules, so points_rank "
                             "is not always the official championship position.",
}


class SqlError(ValueError):
    """The query was rejected or failed. The message is written for the model."""


class GoldDatabase:
    def __init__(self, directory=None):
        directory = directory or gold_dir()
        self.con = duckdb.connect(":memory:")
        for name in TABLES:
            pattern = os.path.join(directory, name, "*.parquet").replace("'", "''")
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{pattern}')")
        self.con.execute("SET memory_limit='256MB'")
        self.con.execute("SET threads=2")
        self.con.execute("SET enable_external_access=false")
        self.con.execute("SET lock_configuration=true")

    def schema(self):
        lines = []
        for name, note in TABLES.items():
            cols = self.con.cursor().execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position", [name]).fetchall()
            lines.append(f"{name}({', '.join(f'{c} {t}' for c, t in cols)})\n  {note}")
        return "\n".join(lines)

    def query(self, sql):
        """Run one SELECT. Returns (columns, rows, truncated)."""
        try:
            statements = duckdb.extract_statements(sql)
        except duckdb.Error as exc:
            raise SqlError(f"SQL syntax error: {exc}") from exc
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise SqlError("Only a single SELECT statement is allowed.")
        cursor = self.con.cursor()
        timer = threading.Timer(TIMEOUT_S, cursor.interrupt)
        timer.start()
        try:
            # "WITH x AS (DELETE ...) SELECT" parses as a SELECT, so the statement
            # type alone is not enough. A read-only transaction refuses the write.
            cursor.execute("BEGIN TRANSACTION READ ONLY")
            cursor.execute(statements[0])
            rows = cursor.fetchmany(MAX_ROWS + 1)
            return [d[0] for d in cursor.description], rows[:MAX_ROWS], len(rows) > MAX_ROWS
        except duckdb.InterruptException as exc:
            raise SqlError(f"Query took longer than {TIMEOUT_S} seconds. Make it simpler.") from exc
        except duckdb.Error as exc:
            raise SqlError(f"Query failed: {exc}") from exc
        finally:
            timer.cancel()
            cursor.close()
