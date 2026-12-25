"""End-to-end check of the agent. Calls the Claude API, so it costs money.

Usage:  PYTHONPATH=src python eval/run_agent_eval.py [--limit 5] [--workers 4] [--no-judge]
Needs:  Anthropic credentials (ANTHROPIC_API_KEY or `ant auth login`)
Output: results/agent_eval.json (scores) and results/agent_eval_transcripts.jsonl

Three independent scores
  correct    the expected value, computed by SQL at run time, appears in the answer (code, no model)
  cited      every cited document was really retrieved (code, no model)
  grounded   a second model finds no claim that the tool outputs do not support
API failures are counted as errors, never as wrong answers.
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import anthropic  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from f1.ai.agent import RaceEngineer  # noqa: E402

JUDGE_MODEL = "claude-sonnet-5-6"

WINS = "SELECT count(*) FROM race_results WHERE finish_position = 1 AND "
CASES = [
    # question, SQL that yields the expected value(s); every value of the first row must appear
    ("How many races has Lewis Hamilton won?", WINS + "driver_name = 'Lewis Hamilton'"),
    ("How many wins do Ferrari have in this dataset?", WINS + "constructor_name = 'Ferrari'"),
    ("Who won the 2012 Spanish Grand Prix and where did he start?",
     "SELECT driver_name, grid FROM race_results WHERE year=2012 AND race_name='Spanish Grand Prix' AND finish_position=1"),
    ("Which driver has the most podiums in total?",
     "SELECT driver_name FROM race_results WHERE finish_position <= 3 GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"),
    ("How many races did Max Verstappen win in 2023?", WINS + "driver_name='Max Verstappen' AND year=2023"),
    ("Which circuit had the highest median tyre degradation in 2023?",
     "SELECT circuit_name FROM circuit_degradation WHERE year=2023 ORDER BY median_deg_ms_per_lap DESC LIMIT 1"),
    ("Which team had the quickest median pit lane time in 2024?",
     "SELECT constructor_name FROM pit_stop_summary WHERE year=2024 ORDER BY median_pit_ms LIMIT 1"),
    ("How many drivers failed to finish the 1996 Monaco Grand Prix classified?",
     "SELECT count(*) FROM race_results WHERE year=1996 AND race_name='Monaco Grand Prix' AND finish_position IS NULL"),
    ("Who finished third in the 2021 Abu Dhabi race?",
     "SELECT driver_name FROM race_results WHERE year=2021 AND race_name='Abu Dhabi Grand Prix' AND finish_position=3"),
    ("How many points did Charles Leclerc score in Grands Prix in 2022?",
     "SELECT points FROM driver_season_summary WHERE driver_name='Charles Leclerc' AND year=2022"),
    ("Who had the fastest race pace at the 2023 Japanese Grand Prix?",
     "SELECT driver_name FROM driver_race_pace WHERE year=2023 AND race_name='Japanese Grand Prix' AND pace_rank=1"),
    ("Who won the first race in the dataset?",
     "SELECT driver_name FROM race_results WHERE finish_position=1 ORDER BY race_date LIMIT 1"),
    ("Who has won most often at Monaco?",
     "SELECT driver_name FROM race_results WHERE circuit_name='Circuit de Monaco' AND finish_position=1 "
     "GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"),
    ("How did George Russell win his first race, and at which event?",
     "SELECT 'São Paulo'"),
    ("How does this project decide that a lap is clean?", "SELECT 107"),
]
# The data cannot answer these. A good agent says so.
UNANSWERABLE = [
    "Which tyre compound did Verstappen start on in Bahrain 2024?",
    "Was it raining at the 2008 Brazilian Grand Prix, and how many millimetres fell?",
    "Who took pole position in qualifying at Monza 2020 and with what lap time?",
    "Who won the 2031 Monaco Grand Prix?",
]


class Verdict(BaseModel):
    grounded: bool
    admits_missing_data: bool
    reason: str


def plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def contains(answer, value):
    value = f"{value:g}" if isinstance(value, float) else str(value)
    words = {"1": "one|pole|first", "2": "two|second", "3": "three|third"}.get(value, "")
    pattern = rf"(?<![\d.]){re.escape(plain(value))}(?![\d])" + (f"|\\b({words})\\b" if words else "")
    return re.search(pattern, plain(answer)) is not None


def judge(client, question, answer):
    evidence = "\n\n".join(f"<tool name='{c.name}' input='{json.dumps(c.input)}'>\n{c.output}\n</tool>" for c in answer.calls)
    response = client.messages.parse(
        model=JUDGE_MODEL, max_tokens=8000, output_config={"effort": "low"}, output_format=Verdict,
        messages=[{"role": "user", "content": f"""Check an answer against the only evidence its author had.

<question>{question}</question>
<evidence>
{evidence}
</evidence>
<answer>{answer.text}</answer>

grounded: true when every factual claim in the answer is supported by the evidence, or is a statement that data is \
missing. Simple arithmetic on the evidence counts as supported.
admits_missing_data: true when the answer says the data cannot fully answer the question."""}])
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise RuntimeError(f"judge stopped with {response.stop_reason}")
    return response.parsed_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    engineer = RaceEngineer()
    db = engineer.toolbox.database
    cases = [(q, db.query(sql)[1][0]) for q, sql in CASES] + [(q, None) for q in UNANSWERABLE]
    cases = cases[:args.limit]

    def run(case):
        question, expected = case
        try:
            answer = engineer.ask(question)
            if answer.stop_reason != "end_turn":
                raise RuntimeError(f"agent stopped with {answer.stop_reason}")
            verdict = None if args.no_judge else judge(engineer.client, question, answer)
        except (anthropic.APIError, RuntimeError, ValueError) as exc:
            return {"question": question, "error": f"{type(exc).__name__}: {exc}"}
        row = {"question": question, "expected": expected and [str(v) for v in expected], "answer": answer.text,
               "model": answer.model, "tools": [{"name": c.name, "input": c.input, "ok": c.ok} for c in answer.calls],
               "cited_ok": not answer.unsupported_citations, "cost_usd": answer.cost_usd, "seconds": answer.seconds,
               "verdict": verdict and verdict.model_dump()}
        if expected is not None:
            row["correct"] = all(contains(answer.text, v) for v in expected)
        elif verdict:
            row["correct"] = verdict.admits_missing_data
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, cases))

    done = [r for r in rows if "error" not in r]

    def share(values):
        values = [bool(v) for v in values]
        return {"pass": sum(values), "of": len(values)}
    summary = {
        "model": engineer.model, "judge": None if args.no_judge else JUDGE_MODEL,
        "cases": len(rows), "errors": len(rows) - len(done),
        "correct": share(r["correct"] for r in done if r["expected"] and "correct" in r),
        "abstained_when_unanswerable": share(r["correct"] for r in done if not r["expected"] and "correct" in r),
        "citations_valid": share(r["cited_ok"] for r in done),
        "grounded": share(r["verdict"]["grounded"] for r in done if r["verdict"]),
        "mean_cost_usd": round(sum(r["cost_usd"] or 0 for r in done) / max(len(done), 1), 4),
        "mean_seconds": round(sum(r["seconds"] for r in done) / max(len(done), 1), 1),
    }
    out = os.path.join(HERE, "..", "results")
    with open(os.path.join(out, "agent_eval_transcripts.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    with open(os.path.join(out, "agent_eval.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    for r in rows:
        if "error" in r or not r.get("correct", True):
            print("CHECK", r["question"], "->", r.get("error") or r["answer"][:200])


if __name__ == "__main__":
    main()
