"""What each agent returns, and the shared state that carries it through the graph.

The four agents follow CHESS (Talaei et al.), in its order:
  1. Information Retriever  -> RetrievalOutput       keywords + matching DB values + column descriptions
  2. Schema Selector        -> SchemaSelectionOutput the "tentative schema": only the tables/columns needed
  3. Candidate Generator    -> GenerationOutput      SQL candidates, each run (safely) and revised on error
  4. Unit Tester            -> UnitTesterOutput      the chosen SQL, and how it was chosen

Every agent output is a Pydantic model, so a malformed LLM answer fails loudly instead of
silently flowing into the next agent.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from .schema import DatabaseSchema


class RetrievalOutput(BaseModel):
    """CHESS Information Retriever: what in the database is this question about?"""
    keywords: list[str] = []                                  # from the question and the BIRD hint
    similar_values: dict[str, list[str]] = {}                 # "table.column" -> real values found in the DB
    column_descriptions: dict[str, str] = {}                  # "table.column" -> text from database_description/


class SchemaSelectionOutput(BaseModel):
    """CHESS Schema Selector: the tentative schema, as {table: [columns]}."""
    tentative_schema: dict[str, list[str]]


class Candidate(BaseModel):
    """One SQL candidate from the Candidate Generator, after it has been run through the safety layer."""
    sql: str
    status: Literal["ok", "empty", "sql_error", "unsafe", "timeout", "no_sql"]
    error: str | None = None                                  # the message the revise step reads
    rows: list[tuple] = Field(default=[], exclude=True)       # kept in memory for the Unit Tester's vote,
    n_rows: int = 0                                           # never written to run files
    revisions: int = 0                                        # how many times it was fixed after an error


class GenerationOutput(BaseModel):
    candidates: list[Candidate]


class UnitTesterOutput(BaseModel):
    """CHESS Unit Tester: the final SQL. Querent first tries a code vote; unit tests only if that fails."""
    final_sql: str
    method: Literal["vote", "unit_tests", "single", "fallback"]
    unit_tests: list[str] = []


class QuerentState(TypedDict, total=False):
    # input
    question_id: int
    db_id: str
    db_file: str                       # path to the SQLite file
    question: str
    evidence: str                      # BIRD's hint, e.g. "eligible free rate = Free Meal Count / Enrollment"
    model: str                         # "gemini" or "groq"
    bird_prompt: str                   # BIRD's fixed prompt; used only by the placeholder Candidate Generator
    schema: DatabaseSchema

    # one slot per agent, filled in CHESS order
    retrieval: RetrievalOutput
    selection: SchemaSelectionOutput
    generation: GenerationOutput
    result: UnitTesterOutput

    # cost counters: each agent returns what it used, and LangGraph adds the numbers up
    llm_calls: Annotated[int, operator.add]
    prompt_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
