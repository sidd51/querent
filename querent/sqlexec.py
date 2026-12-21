"""Run one SQL query on a SQLite database: read-only, with a time limit.

This is used by the scorer now, and later it becomes the last step of the safety layer.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class QueryTimeout(Exception):
    pass


def run_sql(db: Path, sql: str, timeout_s: float = 30.0, max_rows: int | None = None) -> list[tuple]:
    """Return result rows as a list of tuples. Raises sqlite3.Error on bad SQL, QueryTimeout if too slow.

    max_rows=None returns every row (the scorer needs all of them). With max_rows=N it fetches at most
    N+1 rows, so the caller can tell "exactly N rows" apart from "more than N, cut off".
    """
    # mode=ro opens the file read-only: even a DELETE written by an LLM cannot change it.
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    # SQLite calls this function every 10,000 internal steps; returning True stops the query.
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    # Some BIRD text columns hold bytes that are not valid UTF-8; keep them instead of crashing.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        cur = conn.execute(sql)
        return cur.fetchall() if max_rows is None else cur.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise QueryTimeout(f"query took longer than {timeout_s}s") from e
        raise
    finally:
        conn.close()
