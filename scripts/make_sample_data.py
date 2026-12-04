"""Generate a small SYNTHETIC dataset with exactly the Kaggle/Ergast CSV layout.

Use it only to smoke test the pipeline end to end in a couple of minutes
before the real Kaggle download is in place. Numbers are made up but follow
realistic patterns (tyre degradation, fuel burn, pit in/out laps, safety cars,
retirements) so every job produces non empty output.

Standard library only:  python3 scripts/make_sample_data.py --out data/sample_raw
"""
import argparse
import csv
import os
import random

NULL = "\\N"

CIRCUITS = [
    (1, "albert_park", "Albert Park Grand Prix Circuit", "Melbourne", "Australia", -37.8497, 144.968, 82000, 58, 90),
    (6, "monaco", "Circuit de Monaco", "Monte-Carlo", "Monaco", 43.7347, 7.42056, 76000, 78, 40),
    (9, "silverstone", "Silverstone Circuit", "Silverstone", "UK", 52.0786, -1.01694, 91000, 52, 110),
    (11, "hungaroring", "Hungaroring", "Budapest", "Hungary", 47.5789, 19.2486, 80000, 70, 85),
    (14, "monza", "Autodromo Nazionale di Monza", "Monza", "Italy", 45.6156, 9.28111, 83000, 53, 60),
    (22, "suzuka", "Suzuka Circuit", "Suzuka", "Japan", 34.8431, 136.541, 93000, 53, 120),
]
CONSTRUCTORS = [
    (1, "mclaren", "McLaren", "British", 0.0),
    (6, "ferrari", "Ferrari", "Italian", 0.25),
    (9, "red_bull", "Red Bull", "Austrian", -0.15),
    (131, "mercedes", "Mercedes", "German", 0.1),
    (117, "aston_martin", "Aston Martin", "British", 0.7),
    (214, "alpine", "Alpine F1 Team", "French", 0.9),
]
DRIVERS = [
    (1, "hamilton", 44, "HAM", "Lewis", "Hamilton", "1985-01-07", "British", 131),
    (847, "russell", 63, "RUS", "George", "Russell", "1998-02-15", "British", 131),
    (830, "max_verstappen", 33, "VER", "Max", "Verstappen", "1997-09-30", "Dutch", 9),
    (815, "perez", 11, "PER", "Sergio", "Pérez", "1990-01-26", "Mexican", 9),
    (844, "leclerc", 16, "LEC", "Charles", "Leclerc", "1997-10-16", "Monegasque", 6),
    (832, "sainz", 55, "SAI", "Carlos", "Sainz", "1994-09-01", "Spanish", 6),
    (846, "norris", 4, "NOR", "Lando", "Norris", "1999-11-13", "British", 1),
    (857, "piastri", 81, "PIA", "Oscar", "Piastri", "2001-04-06", "Australian", 1),
    (4, "alonso", 14, "ALO", "Fernando", "Alonso", "1981-07-29", "Spanish", 117),
    (840, "stroll", 18, "STR", "Lance", "Stroll", "1998-10-29", "Canadian", 117),
    (842, "gasly", 10, "GAS", "Pierre", "Gasly", "1996-02-07", "French", 214),
    (839, "ocon", 31, "OCO", "Esteban", "Ocon", "1996-09-17", "French", 214),
]
SKILL = {d[0]: random.Random(d[0]).uniform(-0.3, 0.3) for d in DRIVERS}
STATUS = [(1, "Finished"), (5, "Engine"), (4, "Collision"), (11, "+1 Lap"), (12, "+2 Laps")]
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]


def fmt_lap(ms):
    minutes, rest = divmod(ms, 60000)
    return f"{minutes}:{rest / 1000:06.3f}"


def write(out, name, header, rows):
    with open(os.path.join(out, f"{name}.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sample_raw")
    parser.add_argument("--years", default="2019-2024")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    y0, y1 = (int(x) for x in args.years.split("-"))

    write(args.out, "circuits",
          ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt", "url"],
          [(c[0], c[1], c[2], c[3], c[4], c[5], c[6], NULL, f"http://en.wikipedia.org/wiki/{c[1]}")
           for c in CIRCUITS])
    write(args.out, "constructors",
          ["constructorId", "constructorRef", "name", "nationality", "url"],
          [(c[0], c[1], c[2], c[3], f"http://en.wikipedia.org/wiki/{c[1]}") for c in CONSTRUCTORS])
    write(args.out, "drivers",
          ["driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality", "url"],
          [(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], f"http://en.wikipedia.org/wiki/{d[1]}")
           for d in DRIVERS])
    write(args.out, "status", ["statusId", "status"], STATUS)

    team_pace = {c[0]: c[4] for c in CONSTRUCTORS}
    races, results, laps_rows, pits = [], [], [], []
    race_id, result_id = 1000, 50000

    for year in range(y0, y1 + 1):
        for rnd, circ in enumerate(CIRCUITS, start=1):
            cid, cref, _, _, _, _, _, base_ms, n_laps, deg_ms = circ
            race_id += 1
            races.append((race_id, year, rnd, cid, f"{cref.replace('_', ' ').title()} Grand Prix",
                          f"{year}-{3 + rnd:02d}-15", "14:00:00", NULL, NULL, NULL, NULL, NULL,
                          NULL, NULL, NULL, NULL, NULL, NULL))
            sc_laps = set()
            if rng.random() < 0.4:
                start = rng.randint(5, n_laps - 8)
                sc_laps = set(range(start, start + rng.randint(2, 5)))

            grid_order = sorted(DRIVERS, key=lambda d: team_pace[d[8]] + SKILL[d[0]] + rng.gauss(0, 0.25))
            totals = {}
            for grid, d in enumerate(grid_order, start=1):
                did, team = d[0], d[8]
                n_stops = rng.choice([1, 1, 2, 2, 2, 3])
                pit_laps = sorted(rng.sample(range(8, n_laps - 5), n_stops))
                retire_lap = rng.randint(10, n_laps - 1) if rng.random() < 0.08 else None
                last_lap = retire_lap or n_laps
                total, stint_start = 0, 1
                for lap in range(1, last_lap + 1):
                    tyre_age = lap - stint_start + 1
                    ms = base_ms * (1 + (team_pace[team] + SKILL[did]) / 100)
                    ms += deg_ms * tyre_age + 0.6 * tyre_age ** 2   # tyre degradation
                    ms -= 55 * (lap - 1)                             # fuel burn
                    ms += rng.gauss(0, 250)
                    if lap == 1:
                        ms += 4500 + grid * 150
                    if lap in sc_laps:
                        ms *= 1.4
                    if lap in pit_laps:
                        ms += 2500
                    if lap - 1 in pit_laps:
                        ms += 19000
                    ms = int(ms)
                    total += ms
                    laps_rows.append((race_id, did, lap, 0, fmt_lap(ms), ms))
                    if lap in pit_laps:
                        stint_start = lap + 1
                for stop, pl in enumerate(pit_laps, start=1):
                    if pl <= last_lap:
                        dur = int(rng.gauss(22500, 1200)) if rng.random() > 0.03 else 41000
                        pits.append((race_id, did, stop, pl, f"{14 + pl // 4}:{pl % 60:02d}:11",
                                     f"{dur / 1000:.3f}", dur))
                totals[did] = (retire_lap is None, last_lap, total, grid, team, d[2])

            ranked = sorted(totals.items(), key=lambda kv: (not kv[1][0], -kv[1][1], kv[1][2]))
            # lap positions are not needed by the pipeline, keep 0 except final order
            for pos, (did, (finished, laps_done, total, grid, team, number)) in enumerate(ranked, start=1):
                result_id += 1
                status = 1 if finished else rng.choice([4, 5])
                results.append((
                    result_id, race_id, did, team, number, grid,
                    pos if finished else NULL, pos if finished else "R", pos,
                    POINTS[pos - 1] if finished and pos <= 10 else 0, laps_done,
                    NULL, total if finished else NULL, NULL, NULL, NULL, NULL, status,
                ))

    write(args.out, "races",
          ["raceId", "year", "round", "circuitId", "name", "date", "time", "url", "fp1_date",
           "fp1_time", "fp2_date", "fp2_time", "fp3_date", "fp3_time", "quali_date", "quali_time",
           "sprint_date", "sprint_time"], races)
    write(args.out, "results",
          ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position",
           "positionText", "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap",
           "rank", "fastestLapTime", "fastestLapSpeed", "statusId"], results)
    write(args.out, "lap_times", ["raceId", "driverId", "lap", "position", "time", "milliseconds"],
          laps_rows)
    write(args.out, "pit_stops", ["raceId", "driverId", "stop", "lap", "time", "duration", "milliseconds"],
          pits)
    print(f"Sample data in {args.out}: {len(races)} races, {len(laps_rows):,} laps, "
          f"{len(pits):,} pit stops, {len(results):,} results")


if __name__ == "__main__":
    main()
