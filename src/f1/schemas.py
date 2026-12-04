"""Column contracts for the Kaggle F1 CSV files.

The CSVs are read with header=true and every column as string. We then select
the columns we need BY NAME and cast them. This is robust to column order and
to extra columns that newer dataset versions add, and it avoids the extra full
pass over the data that inferSchema would cost.

Dataset: Kaggle "Formula 1 World Championship (1950 - 2024)" by Vopani
(rohanrao/formula-1-world-championship-1950-2020), compiled from Ergast.
Missing values are written as \\N.
"""

TABLES = {
    "circuits": {
        "circuitId": "int", "circuitRef": "string", "name": "string",
        "location": "string", "country": "string", "lat": "double", "lng": "double",
    },
    "constructors": {
        "constructorId": "int", "constructorRef": "string", "name": "string",
        "nationality": "string",
    },
    "drivers": {
        "driverId": "int", "driverRef": "string", "number": "int", "code": "string",
        "forename": "string", "surname": "string", "dob": "date", "nationality": "string",
    },
    "races": {
        "raceId": "int", "year": "int", "round": "int", "circuitId": "int",
        "name": "string", "date": "date",
    },
    "status": {
        "statusId": "int", "status": "string",
    },
    "results": {
        "resultId": "int", "raceId": "int", "driverId": "int", "constructorId": "int",
        "grid": "int", "position": "int", "positionOrder": "int", "points": "double",
        "laps": "int", "milliseconds": "long", "statusId": "int",
    },
    "lap_times": {
        "raceId": "int", "driverId": "int", "lap": "int", "position": "int",
        "milliseconds": "long",
    },
    "pit_stops": {
        "raceId": "int", "driverId": "int", "stop": "int", "lap": "int",
        "milliseconds": "long",
    },
}

# Approximate size class, used to explain join strategy choices in the README.
FACT_TABLES = {"lap_times", "pit_stops", "results"}
DIMENSION_TABLES = {"circuits", "constructors", "drivers", "races", "status"}
