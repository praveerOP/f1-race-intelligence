"""STRETCH GOAL: replay one historical race into Kafka as a live lap feed.

What:  Reads one race from silver lap_times and publishes every lap as a JSON
       event to topic f1.laps, in the order the laps were completed, at
       --speed times real time.
How:   The topic has 6 partitions. Each message is keyed by driver_id, so
       Kafka's default partitioner sends all laps of one driver to the same
       partition. That keeps per driver order and lets 6 consumers (Spark
       tasks) read in parallel. At the end we print how many messages landed
       in each partition.
When:  After 02_build_silver.py, with the streaming profile running:
         docker compose --profile streaming up -d kafka
         docker compose exec spark-master python3 /opt/project/stretch/streaming/producer.py --year 2023 --round 1
"""
import argparse
import collections
import json
import time

import pandas as pd
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

from f1 import config

TOPIC = "f1.laps"


def ensure_topic(bootstrap, partitions):
    admin = KafkaAdminClient(bootstrap_servers=bootstrap, client_id="f1-admin")
    try:
        admin.create_topics([NewTopic(name=TOPIC, num_partitions=partitions, replication_factor=1)])
        print(f"created topic {TOPIC} with {partitions} partitions")
    except TopicAlreadyExistsError:
        print(f"topic {TOPIC} already exists")
    finally:
        admin.close()


def load_race(year, rnd):
    races = pd.read_parquet(config.silver("dim_races"))
    race = races[(races["year"] == year) & (races["round"] == rnd)]
    if race.empty:
        raise SystemExit(f"No race for year={year} round={rnd}")
    race = race.iloc[0]
    drivers = pd.read_parquet(config.silver("dim_drivers"), columns=["driver_id", "driver_code", "driver_name"])
    laps = pd.read_parquet(
        config.silver("lap_times"),
        columns=["race_id", "driver_id", "lap", "position", "lap_ms"],
        filters=[("year", "=", year)],   # reads only the year=<year> folder
    )
    laps = laps[laps["race_id"] == race["race_id"]].sort_values(["driver_id", "lap"])
    laps["cum_ms"] = laps.groupby("driver_id")["lap_ms"].cumsum()
    start = pd.Timestamp(race["race_date"]) + pd.Timedelta(hours=14)
    laps["event_time"] = start + pd.to_timedelta(laps["cum_ms"], unit="ms")
    laps = laps.merge(drivers, on="driver_id", how="left").sort_values("event_time")
    return race, laps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--speed", type=float, default=30.0, help="x real time")
    parser.add_argument("--bootstrap", default="kafka:9092")
    parser.add_argument("--partitions", type=int, default=6)
    args = parser.parse_args()

    race, laps = load_race(args.year, args.round)
    print(f"Replaying {race['race_name']} {args.year}: {len(laps):,} laps at {args.speed}x")

    ensure_topic(args.bootstrap, args.partitions)
    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=20,
    )

    futures = []
    prev = None
    for row in laps.itertuples(index=False):
        if prev is not None:
            gap = (row.event_time - prev).total_seconds() / args.speed
            if gap > 0:
                time.sleep(min(gap, 5.0))
        prev = row.event_time
        event = {
            "race_id": int(row.race_id),
            "driver_id": int(row.driver_id),
            "driver_code": row.driver_code if isinstance(row.driver_code, str) else str(row.driver_id),
            "lap": int(row.lap),
            "position": int(row.position) if pd.notna(row.position) else None,
            "lap_ms": int(row.lap_ms),
            "event_time": row.event_time.isoformat(),
        }
        futures.append(producer.send(TOPIC, key=str(row.driver_id), value=event))

    producer.flush()
    per_partition = collections.Counter(f.get(timeout=30).partition for f in futures)
    print("messages per partition:", dict(sorted(per_partition.items())))
    producer.close()


if __name__ == "__main__":
    main()
