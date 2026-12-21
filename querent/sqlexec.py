"""Run one SQL query on a SQLite database: read-only, with a time limit.

This is used by the scorer now, and later it becomes the last step of the safety layer.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class QueryTimeout(Exception):
    pass


def run_sql(db: Path, sql: str, timeout_s: float = 30.0) -> list[tuple]:
    """Return all result rows as a list of tuples. Raises sqlite3.Error on bad SQL, QueryTimeout if too slow."""
    # mode=ro opens the file read-only: even a DELETE written by an LLM cannot change it.
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    # SQLite calls this function every 10,000 internal steps; returning True stops the query.
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    # Some BIRD text columns hold bytes that are not valid UTF-8; keep them instead of crashing.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise QueryTimeout(f"query took longer than {timeout_s}s") from e
        raise
    finally:
        conn.close()
