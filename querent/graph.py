"""The Querent graph: CHESS's four agents in CHESS's order.

    START -> information_retriever -> schema_selector -> candidate_generator -> unit_tester -> END

SKELETON: every agent is a placeholder that does the simplest correct thing, so the whole graph runs
end to end before any agent is real. With these placeholders Querent behaves like the one-call
baseline (same BIRD prompt, one LLM call), which is a useful sanity check. Each agent is replaced
in later parts; the wiring, the safety layer and the cost counters stay.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .llm import call_llm
from .safety import BIRD_POLICY, Policy, QueryTimeout, UnparsableSQL, UnsafeSQL, run_safe
from .scorer import extract_sql
from .state import (Candidate, GenerationOutput, QuerentState, RetrievalOutput, SchemaSelectionOutput,
                    UnitTesterOutput)


def execute(db_file: str, sql: str, policy: Policy = BIRD_POLICY) -> Candidate:
    """Run one candidate through the safety layer and record what happened.

    The status and error text are what CHESS's revise step needs: a crash, a refusal or an empty
    result is fed back to the LLM so it can fix the query.
    """
    if not sql:
        return Candidate(sql="", status="no_sql", error="the model returned no SQL")
    try:
        r = run_safe(Path(db_file), sql, policy)
    except UnparsableSQL as e:                  # syntax error: never run, but it is a mistake to fix
        return Candidate(sql=sql, status="sql_error", error=str(e))
    except UnsafeSQL as e:
        return Candidate(sql=sql, status="unsafe", error=str(e))
    except QueryTimeout as e:
        return Candidate(sql=sql, status="timeout", error=str(e))
    except (sqlite3.Error, ValueError) as e:
        return Candidate(sql=sql, status="sql_error", error=str(e)[:300])
    if not r.rows:
        return Candidate(sql=sql, status="empty", error="the query returned no rows")
    return Candidate(sql=sql, status="ok", rows=r.rows, n_rows=len(r.rows))


def _tokens(r: dict) -> dict:
    """Cost of one LLM call, in the shape the state's counters add up (None counts as 0)."""
    return {"llm_calls": 1, "prompt_tokens": r["prompt_tokens"] or 0, "output_tokens": r["output_tokens"] or 0}


# --- 1. Information Retriever (CHESS) ---------------------------------------------------------------
def information_retriever(state: QuerentState) -> dict:
    """PLACEHOLDER. Part 3: extract keywords (LLM), find matching values (fuzzy) and columns (embeddings)."""
    return {"retrieval": RetrievalOutput()}


# --- 2. Schema Selector (CHESS) ---------------------------------------------------------------------
def schema_selector(state: QuerentState) -> dict:
    """PLACEHOLDER: keeps the whole schema. Part 3: keep only the tables and columns the question needs."""
    return {"selection": SchemaSelectionOutput(tentative_schema=state["schema"].everything())}


# --- 3. Candidate Generator (CHESS) -----------------------------------------------------------------
def candidate_generator(state: QuerentState) -> dict:
    """PLACEHOLDER: one candidate from BIRD's fixed prompt, exactly like the baseline.

    Part 2: several candidates written against the tentative schema, each revised on error.
    """
    r = call_llm(state["model"], state["bird_prompt"])
    cand = execute(state["db_file"], extract_sql(r["text"]))
    return {"generation": GenerationOutput(candidates=[cand]), **_tokens(r)}


# --- 4. Unit Tester (CHESS) -------------------------------------------------------------------------
def unit_tester(state: QuerentState) -> dict:
    """PLACEHOLDER: picks the first candidate that ran. Part 2: code vote first, then unit tests."""
    cands = state["generation"].candidates
    ran = [c for c in cands if c.status in ("ok", "empty")]
    if len(cands) == 1:
        return {"result": UnitTesterOutput(final_sql=cands[0].sql, method="single")}
    best = ran[0] if ran else cands[0]
    return {"result": UnitTesterOutput(final_sql=best.sql, method="fallback")}


def build_graph():
    g = StateGraph(QuerentState)
    g.add_node("information_retriever", information_retriever)
    g.add_node("schema_selector", schema_selector)
    g.add_node("candidate_generator", candidate_generator)
    g.add_node("unit_tester", unit_tester)
    g.add_edge(START, "information_retriever")
    g.add_edge("information_retriever", "schema_selector")
    g.add_edge("schema_selector", "candidate_generator")
    g.add_edge("candidate_generator", "unit_tester")
    g.add_edge("unit_tester", END)
    return g.compile()
