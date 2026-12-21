"""Run the Querent graph on BIRD questions and save one line per question, like baseline.py.

    .venv/bin/python run_querent.py --model gemini --limit 5     # quick check
    .venv/bin/python run_querent.py --model gemini               # 150 dev questions
    .venv/bin/python score.py runs/querent_gemini_dev.jsonl

Resumable: re-running skips questions already saved, so a rate limit never wastes finished work.
"""
from __future__ import annotations

import argparse
import json
import time

from querent.bird import ROOT, db_path, dev_set, load_questions
from querent.graph import build_graph
from querent.schema import load_schema

RUNS = ROOT / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gemini", "groq"], required=True)
    ap.add_argument("--set", choices=["dev", "full"], default="dev")
    ap.add_argument("--limit", type=int, help="only the first N questions (for a quick test)")
    ap.add_argument("--sleep", type=float, default=0, help="seconds to wait between questions")
    ap.add_argument("--tag", default="querent", help="run name prefix, e.g. 'querent' or 'ablation_no_checker'")
    a = ap.parse_args()

    questions = load_questions()
    if a.set == "dev":
        questions = dev_set(questions)
    if a.limit:
        questions = questions[: a.limit]

    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{a.tag}_{a.model}_{a.set}.jsonl"
    done = {json.loads(line)["question_id"] for line in open(out)} if out.exists() else set()
    todo = [q for q in questions if q["question_id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go -> {out.name}")

    graph = build_graph()
    schemas = {}
    for i, q in enumerate(todo, 1):
        if q["db_id"] not in schemas:
            schemas[q["db_id"]] = load_schema(db_path(q["db_id"]), q["db_id"])
        start = time.monotonic()
        try:
            s = graph.invoke({
                "question_id": q["question_id"], "db_id": q["db_id"], "db_file": str(db_path(q["db_id"])),
                "question": q["question"], "evidence": q.get("evidence", ""), "model": a.model,
                "bird_prompt": q["prompt"], "schema": schemas[q["db_id"]],
                "llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0,
            })
        except Exception as e:                     # e.g. daily quota used up: stop, keep what we have
            print(f"stopped at question {q['question_id']}: {type(e).__name__}: {str(e)[:200]}")
            break
        row = {
            "question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"], "model": a.model,
            "sql": s["result"].final_sql, "method": s["result"].method,
            "llm_calls": s["llm_calls"], "prompt_tokens": s["prompt_tokens"], "output_tokens": s["output_tokens"],
            "seconds": round(time.monotonic() - start, 2),
            "candidates": [c.model_dump() for c in s["generation"].candidates],
            "tentative_schema": s["selection"].tentative_schema,
        }
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        statuses = ",".join(c.status for c in s["generation"].candidates)
        print(f"[{i}/{len(todo)}] q{q['question_id']} {row['seconds']}s calls={row['llm_calls']} [{statuses}]")
        time.sleep(a.sleep)


if __name__ == "__main__":
    main()
