"""Execution accuracy (EX): the official BIRD metric, written from its definition.

A predicted query is correct if running it returns the same SET of rows as running the gold query.
  * row order is ignored   (a set has no order)
  * duplicate rows are ignored (a set keeps one copy)
  * column order and extra columns DO matter (each row is compared as a whole tuple)
  * values must match exactly (1.0 vs 1.00001 is wrong; BIRD's "strict EX")
No LLM judge anywhere: only code.
"""
from __future__ import annotations

import pickle
import re
import sqlite3

from .bird import ROOT, db_path
from .sqlexec import QueryTimeout, run_sql

GOLD_CACHE = ROOT / "data" / "gold_results.pkl"


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply. BIRD's prompt asks for a ```sql code block; we take the LAST one.

    We look for the last "```sql" and keep the text after it, up to the next ``` (or the end of the reply).
    Matching fences in pairs breaks when a reply has an odd number of ``` (e.g. an empty ``` ``` block
    earlier on), which wrongly turned 3 real answers into "no SQL" in the first Gemini run.
    """
    text = text or ""
    starts = [m.end() for m in re.finditer(r"```sql", text, re.I)]
    if not starts:                                   # model forgot the word "sql": use the last ``` block
        blocks = re.findall(r"```\s*(.*?)```", text, re.S)
        return blocks[-1].strip() if blocks else ""
    body = text[starts[-1]:]
    end = body.find("```")
    return (body if end == -1 else body[:end]).strip()


class GoldResults:
    """Gold answers never change, so we run each gold query once and save the rows to disk."""

    def __init__(self):
        self.cache = pickle.load(open(GOLD_CACHE, "rb")) if GOLD_CACHE.exists() else {}

    def get(self, q: dict) -> list[tuple]:
        qid = q["question_id"]
        if qid not in self.cache:
            self.cache[qid] = run_sql(db_path(q["db_id"]), q["SQL"], timeout_s=120)
            pickle.dump(self.cache, open(GOLD_CACHE, "wb"))
        return self.cache[qid]


def score_one(q: dict, predicted_sql: str, gold: GoldResults) -> dict:
    """Return {"correct": 0/1, "status": why}. The status is what we read when studying failures."""
    if not predicted_sql:
        return {"correct": 0, "status": "no_sql"}          # the model gave no SQL block
    try:
        pred_rows = run_sql(db_path(q["db_id"]), predicted_sql)
    except QueryTimeout:
        return {"correct": 0, "status": "timeout"}
    except (sqlite3.Error, ValueError) as e:
        return {"correct": 0, "status": "sql_error", "error": str(e)[:200]}
    gold_rows = gold.get(q)
    if set(pred_rows) == set(gold_rows):
        return {"correct": 1, "status": "correct"}
    return {"correct": 0, "status": "wrong_result", "pred_rows": len(pred_rows), "gold_rows": len(gold_rows)}
