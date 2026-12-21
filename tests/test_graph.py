"""The graph skeleton runs end to end, with a fake LLM (no API calls, no BIRD data needed)."""
import sqlite3

import pytest

import querent.graph as graph_module
from querent.graph import build_graph
from querent.schema import load_schema


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, city TEXT)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id))")
    conn.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Pune"), (2, "Mumbai")])
    conn.commit()
    conn.close()
    return path


def fake_llm(reply):
    def call(model, prompt, max_tokens=4096):
        return {"text": reply, "prompt_tokens": 100, "output_tokens": 20, "seconds": 0.0}
    return call


def run(db, monkeypatch, reply):
    monkeypatch.setattr(graph_module, "call_llm", fake_llm(reply))
    return build_graph().invoke({
        "question_id": 1, "db_id": "shop", "db_file": str(db), "question": "How many customers?",
        "evidence": "", "model": "gemini", "bird_prompt": "...", "schema": load_schema(db, "shop"),
        "llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0,
    })


def test_graph_runs_in_chess_order_and_counts_cost(db, monkeypatch):
    s = run(db, monkeypatch, "```sql\nSELECT COUNT(*) FROM customers\n```")
    assert s["selection"].tentative_schema == {"customers": ["id", "city"], "orders": ["id", "customer_id"]}
    cand = s["generation"].candidates[0]
    assert cand.status == "ok" and cand.rows == [(2,)]
    assert s["result"].final_sql == "SELECT COUNT(*) FROM customers"
    assert (s["llm_calls"], s["prompt_tokens"], s["output_tokens"]) == (1, 100, 20)


def test_unsafe_candidate_is_caught_inside_the_graph(db, monkeypatch):
    s = run(db, monkeypatch, "```sql\nDELETE FROM customers\n```")
    cand = s["generation"].candidates[0]
    assert cand.status == "unsafe" and "Delete" in cand.error
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone() == (2,)


def test_syntax_error_is_an_error_to_fix_not_an_attack(db, monkeypatch):
    # The real Gemini mistake from BIRD question 6: a column name like `Percent (%) Eligible`, not quoted.
    s = run(db, monkeypatch, "```sql\nSELECT T1.Percent (%) Eligible FROM customers AS T1\n```")
    cand = s["generation"].candidates[0]
    assert cand.status == "sql_error" and "parse" in cand.error


def test_graph_shape():
    nodes = list(build_graph().get_graph().nodes)
    assert nodes == ["__start__", "information_retriever", "schema_selector",
                     "candidate_generator", "unit_tester", "__end__"]
