"""Score each retrieval mode on the golden set. No API key, runs in seconds.

Usage:  PYTHONPATH=src python eval/run_retrieval_eval.py [--min-recall 0.8]
Output: results/rag_eval.json

Metrics on the test split: hit@1 and hit@5 (is a relevant document in the top 1
or 5), MRR@10 (how high the first relevant one ranks). 95% intervals come from
resampling the questions, which matters with a set this small.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]

from retrieval_questions import QUESTIONS, relevant  # noqa: E402

from f1.ai.retrieval import Retriever  # noqa: E402

CONFIGS = {
    "bm25": dict(mode="bm25"),
    "dense": dict(mode="dense"),
    "hybrid": dict(mode="hybrid"),
    "hybrid + rerank": dict(mode="rerank"),
}


def interval(values, seed=7, n=2000):
    values = np.asarray(values, dtype=float)
    means = np.random.default_rng(seed).choice(values, (n, len(values))).mean(axis=1)
    return [round(float(x), 3) for x in np.percentile(means, [2.5, 97.5])]


def summarise(ranks):
    hit1 = [r == 1 for r in ranks]
    hit5 = [0 < r <= 5 for r in ranks]
    rr = [1 / r if r else 0.0 for r in ranks]
    return {"n": len(ranks), "hit@1": round(float(np.mean(hit1)), 3), "hit@5": round(float(np.mean(hit5)), 3),
            "hit@5_ci95": interval(hit5), "mrr@10": round(float(np.mean(rr)), 3), "mrr@10_ci95": interval(rr)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-recall", type=float, default=None, help="fail when the best mode's test hit@5 is lower")
    parser.add_argument("--verbose", action="store_true", help="list the misses on the dev split")
    args = parser.parse_args()

    retriever = Retriever()
    retriever.search("warm up")  # model loading is not part of the latency
    gold = {q["id"]: relevant(retriever.docs, q["rule"]) for q in QUESTIONS}
    empty = [q["question"] for q in QUESTIONS if not gold[q["id"]]]
    if empty:
        sys.exit(f"No relevant document exists for: {empty}")

    report = {"documents": len(retriever.docs), "questions": len(QUESTIONS), "configs": {}}
    for name, options in CONFIGS.items():
        ranks, times = {}, []
        for q in QUESTIONS:
            start = time.perf_counter()
            hits = retriever.search(q["question"], k=10, **options)
            times.append((time.perf_counter() - start) * 1000)
            ranks[q["id"]] = next((i for i, h in enumerate(hits, 1) if h.doc_id in gold[q["id"]]), 0)
            if args.verbose and q["split"] == "dev" and not 0 < ranks[q["id"]] <= 5:
                print(f"  dev miss [{name}] {q['question']} -> {[h.doc_id for h in hits[:3]]}")

        def pick(**want):
            return [ranks[q["id"]] for q in QUESTIONS if all(q[k] == v for k, v in want.items())]
        report["configs"][name] = {
            "test": summarise(pick(split="test")), "dev": summarise(pick(split="dev")),
            "test_hit@5_by_kind": {k: round(float(np.mean([0 < r <= 5 for r in pick(split="test", kind=k)])), 3)
                                   for k in dict.fromkeys(q["kind"] for q in QUESTIONS)},
            "latency_ms_p50": round(float(np.median(times)), 1),
        }
        t = report["configs"][name]["test"]
        print(f"{name:34} hit@1 {t['hit@1']:.2f}  hit@5 {t['hit@5']:.2f}  MRR@10 {t['mrr@10']:.2f}  "
              f"dev hit@5 {report['configs'][name]['dev']['hit@5']:.2f}  p50 {report['configs'][name]['latency_ms_p50']} ms")

    out = os.path.join(HERE, "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "rag_eval.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    best = max(c["test"]["hit@5"] for c in report["configs"].values())
    if args.min_recall is not None and best < args.min_recall:
        sys.exit(f"hit@5 {best} is below the required {args.min_recall}")


if __name__ == "__main__":
    main()
