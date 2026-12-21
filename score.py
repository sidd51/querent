"""Score a saved run with execution accuracy and print the results table.

    .venv/bin/python score.py runs/baseline_gemini_dev.jsonl

Writes runs/<name>.scored.jsonl (each question's status) so failures can be studied later.
No LLM calls: only the saved SQL is executed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from querent.bird import load_questions
from querent.scorer import GoldResults, score_one


def pct(xs):
    return f"{100 * sum(xs) / len(xs):5.1f}% ({sum(xs)}/{len(xs)})" if xs else "   -"


def main(path: str):
    run = [json.loads(line) for line in open(path)]
    questions = {q["question_id"]: q for q in load_questions()}
    gold = GoldResults()

    scored = []
    for row in run:
        s = score_one(questions[row["question_id"]], row["sql"], gold)
        scored.append({**row, **s})
    out = Path(path).with_suffix(".scored.jsonl")
    with open(out, "w") as fh:
        for r in scored:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "raw"}) + "\n")

    by_diff = defaultdict(list)
    for r in scored:
        by_diff[r["difficulty"]].append(r["correct"])
    print(f"\n{Path(path).name}")
    for d in ("simple", "moderate", "challenging"):
        print(f"  {d:<12} {pct(by_diff[d])}")
    print(f"  {'OVERALL':<12} {pct([r['correct'] for r in scored])}")
    print("  outcomes:", dict(Counter(r["status"] for r in scored)))
    tokens = [r["prompt_tokens"] + r["output_tokens"] for r in scored if r.get("prompt_tokens") is not None]
    calls = [r.get("llm_calls", 1) for r in scored]          # baseline runs have no llm_calls: always 1
    if tokens:
        print(f"  LLM calls / question: {sum(calls) / len(calls):.1f}   tokens / question: {sum(tokens) / len(tokens):,.0f}")
    print(f"  details -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
