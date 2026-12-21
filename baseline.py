"""Baseline: ONE LLM call per question, using BIRD's official fixed prompt (schema + question -> SQL).

This is the number Querent's agents must beat. Because the prompt is BIRD's own, our baseline can be
compared with the baseline table BIRD publishes for other models.

    .venv/bin/python baseline.py --model gemini              # 150 dev questions
    .venv/bin/python baseline.py --model groq --sleep 30     # slower, for Groq's 8,000 tokens/minute
    .venv/bin/python baseline.py --model gemini --set full   # all 500 (only at the end)

Every answer is appended to runs/baseline_<model>_<set>.jsonl straight away. Re-running the same
command skips questions already answered, so a crash or a rate limit never wastes finished work,
and scoring later costs no LLM calls.
"""
from __future__ import annotations

import argparse
import json
import time

from querent.bird import ROOT, dev_set, load_questions
from querent.llm import call_llm
from querent.scorer import extract_sql

RUNS = ROOT / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gemini", "groq"], required=True)
    ap.add_argument("--set", choices=["dev", "full"], default="dev")
    ap.add_argument("--limit", type=int, help="only the first N questions (for a quick test)")
    ap.add_argument("--sleep", type=float, default=0, help="seconds to wait between calls")
    a = ap.parse_args()

    questions = load_questions()
    if a.set == "dev":
        questions = dev_set(questions)
    if a.limit:
        questions = questions[: a.limit]

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"baseline_{a.model}_{a.set}.jsonl"
    done = {json.loads(line)["question_id"] for line in open(out)} if out.exists() else set()
    todo = [q for q in questions if q["question_id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go -> {out.name}")

    for i, q in enumerate(todo, 1):
        try:
            r = call_llm(a.model, q["prompt"])
        except Exception as e:                     # e.g. daily quota used up: stop, keep what we have
            print(f"stopped at question {q['question_id']}: {type(e).__name__}: {str(e)[:200]}")
            break
        row = {
            "question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
            "model": a.model, "sql": extract_sql(r["text"]), "raw": r["text"],
            "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"], "seconds": r["seconds"],
        }
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i}/{len(todo)}] q{q['question_id']} {r['seconds']}s {r['prompt_tokens']}+{r['output_tokens']} tokens")
        time.sleep(a.sleep)


if __name__ == "__main__":
    main()
