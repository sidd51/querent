"""Safety layer: code, never an LLM, decides which SQL may run.

Every query an agent writes passes through `run_safe`, which has four locks:
  1. check_sql   parse with sqlglot; allow exactly ONE read-only query (SELECT / UNION / ...).
  2. read-only   the database file is opened with mode=ro (in sqlexec.run_sql), a second, independent lock.
  3. limits      at most `max_rows` rows are fetched, and a time limit stops slow queries.
  4. privacy     blocked columns (password hashes, tokens) are refused; masked columns (email, phone)
                 come back as '***'. BIRD uses an empty policy, so benchmark answers are unchanged.

If sqlglot cannot parse a query, it is refused: when in doubt, fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from .sqlexec import QueryTimeout, run_sql


class UnsafeSQL(Exception):
    """The query was refused before it reached the database."""


class UnparsableSQL(UnsafeSQL):
    """Refused because it could not be parsed. Usually a plain syntax error (e.g. a column name with a
    space but no quotes), not an attack, so the Candidate Generator treats it as an error to fix."""


@dataclass(frozen=True)
class Policy:
    """What one database allows. Column names are compared in lower case."""
    blocked_columns: frozenset[str] = frozenset()   # never readable at all
    masked_columns: frozenset[str] = frozenset()    # readable, but values are replaced by '***'
    max_rows: int = 1000
    timeout_s: float = 30.0


BIRD_POLICY = Policy()   # benchmark databases: no private data rules, so scores are not affected

# Anything that writes, changes the schema or touches files. Checked on EVERY node of the tree,
# so a write hidden inside a subquery or a CTE is caught too.
WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Drop, exp.Create, exp.Alter, exp.TruncateTable,
    exp.Attach, exp.Detach, exp.Pragma, exp.Command, exp.Transaction, exp.Commit, exp.Rollback,
)
# SQLite functions that can load code or read/write files.
BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}

MASK = "***"


@dataclass
class SafeResult:
    rows: list[tuple]
    truncated: bool          # True if the query had more than max_rows rows and we cut it off


def check_sql(sql: str, policy: Policy = BIRD_POLICY) -> exp.Expression:
    """Return the parsed query if it is allowed; otherwise raise UnsafeSQL saying why."""
    try:
        trees = [t for t in sqlglot.parse(sql, read="sqlite") if t is not None]
    except ParseError as e:
        raise UnparsableSQL(f"could not parse the SQL: {str(e)[:120]}") from e

    if len(trees) != 1:
        raise UnsafeSQL(f"expected exactly one statement, got {len(trees)}")
    tree = trees[0]

    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise UnsafeSQL(f"only SELECT queries are allowed, got {type(tree).__name__}")
    if tree.args.get("into"):
        raise UnsafeSQL("SELECT ... INTO is not allowed")

    for node in tree.walk():
        if isinstance(node, WRITE_NODES):
            raise UnsafeSQL(f"{type(node).__name__} is not allowed")
        if isinstance(node, exp.Anonymous) and node.name.lower() in BLOCKED_FUNCTIONS:
            raise UnsafeSQL(f"function {node.name}() is not allowed")
        if isinstance(node, exp.Column) and node.name.lower() in policy.blocked_columns:
            raise UnsafeSQL(f"column {node.name} is blocked")

    # SELECT * would read blocked or masked columns without naming them, so when a database has
    # privacy rules we require the columns to be listed. COUNT(*) is fine: it is not a projection.
    if policy.blocked_columns or policy.masked_columns:
        for select in tree.find_all(exp.Select):
            for proj in select.expressions:
                if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
                    raise UnsafeSQL("SELECT * is not allowed on this database; list the columns")
    return tree


def _projection_lists(node: exp.Expression) -> list[list[exp.Expression]]:
    """The output columns of a query. A UNION has one list per side; their positions line up."""
    if isinstance(node, exp.SetOperation):
        return _projection_lists(node.left) + _projection_lists(node.right)
    if isinstance(node, exp.Subquery):
        return _projection_lists(node.this)
    return [node.expressions]


def masked_positions(tree: exp.Expression, policy: Policy) -> set[int]:
    """Which output columns (by position) must be masked.

    A column is masked if its expression uses a masked column, also through functions and aliases:
    `lower(email) AS e` is masked, and so is `e` when an outer query selects it from that subquery/CTE.
    We spread the masked names through aliases until nothing changes.
    """
    if not policy.masked_columns:
        return set()
    masked = set(policy.masked_columns)
    changed = True
    while changed:
        changed = False
        for select in tree.find_all(exp.Select):
            for proj in select.expressions:
                if any(c.name.lower() in masked for c in proj.find_all(exp.Column)):
                    name = proj.alias_or_name.lower()
                    if name and name not in masked:
                        masked.add(name)
                        changed = True

    positions = set()
    for projections in _projection_lists(tree):
        for i, proj in enumerate(projections):
            if any(c.name.lower() in masked for c in proj.find_all(exp.Column)):
                positions.add(i)
    return positions


def run_safe(db: Path, sql: str, policy: Policy = BIRD_POLICY) -> SafeResult:
    """Check the query, run it read-only with limits, and mask private columns.

    Raises UnsafeSQL if refused, sqlite3.Error if the SQL is wrong, QueryTimeout if too slow.
    The error messages are short and plain on purpose: the Writer agent reads them to fix its SQL.
    """
    tree = check_sql(sql, policy)
    rows = run_sql(db, sql, timeout_s=policy.timeout_s, max_rows=policy.max_rows)
    truncated = len(rows) > policy.max_rows
    rows = rows[: policy.max_rows]

    hide = masked_positions(tree, policy)
    if hide:
        rows = [tuple(MASK if i in hide else v for i, v in enumerate(r)) for r in rows]
    return SafeResult(rows=rows, truncated=truncated)


__all__ = ["Policy", "BIRD_POLICY", "UnsafeSQL", "UnparsableSQL", "SafeResult", "check_sql", "masked_positions",
           "run_safe", "QueryTimeout"]
