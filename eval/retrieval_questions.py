"""Golden set for retrieval: questions a fan or a reviewer would type.

Relevance is a rule over document metadata, not a hand-picked id, so the set
survives a rebuild of the corpus. `winner` is optional ground truth used only
to check the label itself against the results table (see tests/test_ai.py).

kind   race          a specific race named by year and place
       nickname      event described without its official name or year
       season        a driver's season
       circuit       a circuit's history
       project       how this project works
split  dev is for tuning, test is reported and never tuned on
"""


def race(year, name, *types):
    return {"year": year, "race": name, "types": types or ("race_result",)}


def season(driver, year):
    return {"driver": driver, "year": year, "types": ("driver_season",)}


def circuit(name):
    return {"circuit": name, "types": ("circuit",)}


def project(*words):
    return {"contains": words, "types": ("project",)}


A, R = "race_analysis", "race_result"
_Q = [
    # question, kind, relevance rule, winner (optional)
    ("Who won the 2021 Abu Dhabi Grand Prix?", "race", race(2021, "Abu Dhabi"), "Max Verstappen"),
    ("2008 Brazilian GP result", "race", race(2008, "Brazilian"), "Felipe Massa"),
    ("How many pit stops did the winner make at Monaco in 2022?", "race", race(2022, "Monaco", A), "Sergio Pérez"),
    ("who retired from the 2012 belgian grand prix", "race", race(2012, "Belgian"), "Jenson Button"),
    ("Finishing order at Silverstone in 2019", "race", race(2019, "British"), "Lewis Hamilton"),
    ("Race pace ranking at Suzuka 2023", "race", race(2023, "Japanese", A), "Max Verstappen"),
    ("Tyre degradation at the 2024 Bahrain race", "race", race(2024, "Bahrain", A), "Max Verstappen"),
    ("Who gained the most places in the 2011 Canadian Grand Prix?", "race", race(2011, "Canadian"), "Jenson Button"),
    ("Montreal 2011 winner", "race", race(2011, "Canadian"), "Jenson Button"),
    ("Which drivers crashed out at Spa in 1998?", "race", race(1998, "Belgian"), "Damon Hill"),
    ("Who was on the podium in Hungary 2006?", "race", race(2006, "Hungarian"), "Jenson Button"),
    ("Longest stint at Monza in 2020", "race", race(2020, "Italian", A), "Pierre Gasly"),
    ("Monza 2020 result", "race", race(2020, "Italian"), "Pierre Gasly"),
    ("Interlagos 2024 where did the winner start", "race", race(2024, "São Paulo"), "Max Verstappen"),
    ("Las Vegas 2023 result", "race", race(2023, "Las Vegas"), "Max Verstappen"),
    ("who won in singapore 2023", "race", race(2023, "Singapore"), "Carlos Sainz"),
    ("How did the 1950 British Grand Prix finish?", "race", race(1950, "British"), "Nino Farina"),
    ("Fastest race pace at Zandvoort 2021", "race", race(2021, "Dutch", A), "Max Verstappen"),
    ("What was the strategy split in the 2023 Qatar race?", "race", race(2023, "Qatar", A), "Max Verstappen"),
    ("Imola 2005 classification", "race", race(2005, "San Marino"), "Fernando Alonso"),
    ("Who finished second at the Nurburgring in 1999?", "race", race(1999, "European"), "Johnny Herbert"),
    ("Donington 1993 result", "race", race(1993, "European"), "Ayrton Senna"),

    ("The race where Pastor Maldonado won", "nickname", race(2012, "Spanish"), "Pastor Maldonado"),
    ("Olivier Panis's only victory", "nickname", race(1996, "Monaco"), "Olivier Panis"),
    ("Robert Kubica's win for BMW Sauber", "nickname", race(2008, "Canadian"), "Robert Kubica"),
    ("Sebastian Vettel's first win with Toro Rosso in the rain", "nickname", race(2008, "Italian"), "Sebastian Vettel"),
    ("Daniel Ricciardo's victory for McLaren", "nickname", race(2021, "Italian"), "Daniel Ricciardo"),
    ("Esteban Ocon wins for Alpine", "nickname", race(2021, "Hungarian"), "Esteban Ocon"),
    ("George Russell's first Grand Prix win in Brazil", "nickname", race(2022, "São Paulo"), "George Russell"),
    ("Tuscan race at Mugello", "nickname", race(2020, "Tuscan"), "Lewis Hamilton"),
    ("The Indianapolis race where only six cars started", "nickname", race(2005, "United States"), "Michael Schumacher"),
    ("Giancarlo Fisichella winning for Jordan", "nickname", race(2003, "Brazilian"), "Giancarlo Fisichella"),
    ("The Sakhir race that Sergio Perez won for Racing Point", "nickname", race(2020, "Sakhir"), "Sergio Pérez"),
    ("Jarno Trulli's only win", "nickname", race(2004, "Monaco"), "Jarno Trulli"),
    ("Heikki Kovalainen victory in Budapest", "nickname", race(2008, "Hungarian"), "Heikki Kovalainen"),
    ("Mark Webber's maiden win in Germany", "nickname", race(2009, "German"), "Mark Webber"),

    ("How was Lewis Hamilton's 2020 season?", "season", season("Lewis Hamilton", 2020)),
    ("Michael Schumacher 2004 wins and points", "season", season("Michael Schumacher", 2004)),
    ("How many races did Verstappen win in 2023?", "season", season("Max Verstappen", 2023)),
    ("Which team did Fernando Alonso drive for in 2007?", "season", season("Fernando Alonso", 2007)),
    ("Ayrton Senna in 1988", "season", season("Ayrton Senna", 1988)),
    ("Kimi Raikkonen 2007 season summary", "season", season("Kimi Räikkönen", 2007)),
    ("Checo Perez 2023 podiums", "season", season("Sergio Pérez", 2023)),
    ("How many points did Leclerc score in 2022?", "season", season("Charles Leclerc", 2022)),
    ("Jenson Button's year with Brawn GP in 2009", "season", season("Jenson Button", 2009)),
    ("Nico Rosberg 2016 results", "season", season("Nico Rosberg", 2016)),
    ("Niki Lauda in 1975", "season", season("Niki Lauda", 1975)),
    ("Juan Manuel Fangio 1957 season", "season", season("Juan Fangio", 1957)),
    ("How often did Nigel Mansell win in 1992?", "season", season("Nigel Mansell", 1992)),
    ("Oscar Piastri rookie year 2023", "season", season("Oscar Piastri", 2023)),

    ("Who has won most often at Monaco?", "circuit", circuit("Circuit de Monaco")),
    ("Most successful team at Monza", "circuit", circuit("Monza")),
    ("Typical tyre wear at Suzuka", "circuit", circuit("Suzuka")),
    ("History of races at Silverstone", "circuit", circuit("Silverstone")),
    ("Recent winners in Bahrain", "circuit", circuit("Bahrain")),
    ("Which drivers dominate the Hungaroring?", "circuit", circuit("Hungaroring")),
    ("How many Grands Prix has Spa hosted?", "circuit", circuit("Spa-Francorchamps")),
    ("Who wins most at the track in Montreal?", "circuit", circuit("Gilles Villeneuve")),
    ("Interlagos circuit record", "circuit", circuit("José Carlos Pace")),
    ("Profile of the Red Bull Ring", "circuit", circuit("Red Bull Ring")),

    ("How does the project remove safety car laps?", "project", project("107")),
    ("Why use a broadcast join instead of sort merge?", "project", project("roadcast")),
    ("What did the bucketing experiment show?", "project", project("ucketing")),
    ("How is fuel load corrected?", "project", project("fuel")),
    ("How do I start the Spark cluster?", "project", project("make up")),
    ("Can the data lake live on S3?", "project", project("s3a://")),
    ("What are the known limitations of the data?", "project", project("yre compound")),
    ("How is data skew handled with salting?", "project", project("alt")),
]

QUESTIONS = [
    {"id": f"q{i:02d}", "question": q[0], "kind": q[1], "rule": q[2], "winner": q[3] if len(q) > 3 else None,
     # Every third question goes to dev. Fixed by position, so the split never depends on results.
     "split": "dev" if i % 3 == 0 else "test"}
    for i, q in enumerate(_Q)
]


def relevant(docs, rule):
    """Ids of the documents that answer a question."""
    d = docs[docs["doc_type"].isin(rule["types"])]
    if "year" in rule:
        d = d[d["year"] == rule["year"]]
    for key in ("race", "driver", "circuit"):
        if key in rule:
            d = d[d["title"].str.contains(rule[key], regex=False)]
    for word in rule.get("contains", ()):
        d = d[d["text"].str.contains(word, regex=False)]
    return set(d["doc_id"])
