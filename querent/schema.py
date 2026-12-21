"""Read a database's schema (tables, columns, keys) and turn any part of it into prompt text.

This is Querent's own code reading the database, not agent SQL, so it does not go through the
safety layer (which refuses PRAGMA). The connection is still read-only.

CHESS passes a "tentative schema" from agent to agent: the Schema Selector shrinks it, and the
Candidate Generator writes SQL against what is left. `DatabaseSchema.subset` makes that shrunk copy.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from pydantic import BaseModel


class Column(BaseModel):
    name: str
    type: str
    primary_key: bool = False


class ForeignKey(BaseModel):
    table: str
    column: str
    ref_table: str
    ref_column: str


class Table(BaseModel):
    name: str
    columns: list[Column]


class DatabaseSchema(BaseModel):
    db_id: str
    tables: dict[str, Table]
    foreign_keys: list[ForeignKey] = []

    def subset(self, keep: dict[str, list[str]]) -> "DatabaseSchema":
        """A copy with only the given tables and columns. Unknown names are ignored, never invented."""
        tables = {}
        for t_name, cols in keep.items():
            table = self.tables.get(t_name)
            if table is None:
                continue
            wanted = {c.lower() for c in cols}
            tables[t_name] = Table(name=t_name, columns=[c for c in table.columns if c.name.lower() in wanted])
        fks = [fk for fk in self.foreign_keys if fk.table in tables and fk.ref_table in tables]
        return DatabaseSchema(db_id=self.db_id, tables=tables, foreign_keys=fks)

    def everything(self) -> dict[str, list[str]]:
        """The full schema in the same {table: [columns]} shape the Schema Selector returns."""
        return {t.name: [c.name for c in t.columns] for t in self.tables.values()}

    def to_prompt(self) -> str:
        """Plain CREATE TABLE text, the format LLMs read best. Names are quoted ("County Name")."""
        parts = []
        for t in self.tables.values():
            lines = [f'  "{c.name}" {c.type}{" PRIMARY KEY" if c.primary_key else ""}' for c in t.columns]
            for fk in self.foreign_keys:
                if fk.table == t.name:
                    lines.append(f'  FOREIGN KEY ("{fk.column}") REFERENCES "{fk.ref_table}"("{fk.ref_column}")')
            parts.append(f'CREATE TABLE "{t.name}" (\n' + ",\n".join(lines) + "\n);")
        return "\n\n".join(parts)


def load_schema(db_file: Path, db_id: str) -> DatabaseSchema:
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables, fks = {}, []
        for name in names:
            # table_info rows: (cid, name, type, notnull, default, pk)
            cols = [Column(name=r[1], type=r[2] or "", primary_key=r[5] > 0)
                    for r in conn.execute(f'PRAGMA table_info("{name}")')]
            tables[name] = Table(name=name, columns=cols)
            # foreign_key_list rows: (id, seq, ref_table, from_col, to_col, ...)
            for r in conn.execute(f'PRAGMA foreign_key_list("{name}")'):
                if r[4] is not None:                     # to_col can be NULL ("REFERENCES other_table")
                    fks.append(ForeignKey(table=name, column=r[3], ref_table=r[2], ref_column=r[4]))
        return DatabaseSchema(db_id=db_id, tables=tables, foreign_keys=fks)
    finally:
        conn.close()
