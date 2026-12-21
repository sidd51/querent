"""Load BIRD Mini-Dev (2026 update, SQLite version) and pick the dev set.

Files we use (downloaded by download_bird.sh, never committed: the data is CC BY-SA 4.0):
  data/bird/data/mini_dev_sqlite.jsonl                 500 questions with gold SQL
  data/bird/baseline_inference/mini_dev_sqlite.jsonl   the same 500 + BIRD's official fixed prompt
  data/dev_databases/<db_id>/<db_id>.sqlite             the 11 databases
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIRD = ROOT / "data" / "bird"
DB_DIR = ROOT / "data" / "dev_databases"


def load_questions() -> list[dict]:
    """All 500 questions. Each one: question_id, db_id, question, evidence, SQL (gold), difficulty, prompt."""
    path = BIRD / "baseline_inference" / "mini_dev_sqlite.jsonl"
    return [json.loads(line) for line in open(path)]


def db_path(db_id: str) -> Path:
    return DB_DIR / db_id / f"{db_id}.sqlite"


def dev_set(questions: list[dict], size: int = 150, seed: int = 42) -> list[dict]:
    """A fixed 150-question subset we build against (the full 500 are run only at the end).

    Picked per database in proportion to its share of the 500, so every database is represented
    the same way as in the full benchmark. The fixed seed means it is the same 150 every time.
    """
    by_db = defaultdict(list)
    for q in questions:
        by_db[q["db_id"]].append(q)
    rng = random.Random(seed)
    picked = []
    for db_id in sorted(by_db):
        group = by_db[db_id]
        n = round(size * len(group) / len(questions))
        picked += rng.sample(group, n)
    return sorted(picked, key=lambda q: q["question_id"])
