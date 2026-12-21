# Querent

**Ask your database in plain English and get a correct, checked answer.**

Querent is a multi-agent text-to-SQL system, built on free LLMs and measured on the
[BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) benchmark (2026 update).

> 🚧 **Work in progress.** Done: benchmark harness, one-call baselines, safety layer, and the LangGraph skeleton
> (CHESS's four agents wired end to end as placeholders). Next: the real Candidate Generator and Unit Tester.

## Plan

Four agents in LangGraph, each fixing one way a single LLM call goes wrong:

| Agent | Job |
|---|---|
| **Finder** | Finds the real values and columns a question refers to ("Pune" → `'PUNE '`) |
| **Narrower** | Keeps only the tables and columns that are needed |
| **Writer** | Writes several SQL candidates, runs each safely and fixes errors |
| **Checker** | Picks the right candidate: a code vote first, unit tests if the candidates disagree |

Every query passes a code-only **safety layer** first: exactly one `SELECT`, a read-only connection, a row limit
and a time limit, and personal-data columns hidden.

## Results so far

Execution accuracy on a fixed 150-question dev set (seed 42, proportional across BIRD's 11 databases),
using BIRD's official fixed prompt for the baseline:

| Model | System | Accuracy | LLM calls / question |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | One LLM call | **39.3%** (59/150) | 1 |
| GPT-OSS 120B (Groq) | One LLM call | **37.3%** (56/150) | 1 |
| Both | **Querent agents** | in progress | — |

**Safety:** 0 of 21 SQL attacks got through (writes, stacked statements, ATTACH/PRAGMA/VACUUM INTO,
`load_extension`, blocked and masked columns, huge and endless queries). All 500 BIRD gold queries pass the
safety check unchanged. Run `.venv/bin/python -m pytest tests/ -v`.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./download_bird.sh                                   # BIRD data (CC BY-SA 4.0), not committed
echo 'GEMINI_API_KEY=...' > .env                     # and/or GROQ_API_KEY=...
.venv/bin/python baseline.py --model gemini          # one-call baseline, resumable
.venv/bin/python score.py runs/baseline_gemini_dev.jsonl
.venv/bin/python run_querent.py --model gemini --limit 5   # the agent graph
```

## Credits

- Inspired by CHESS (Talaei et al., *CHESS: Contextual Harnessing for Efficient SQL Synthesis*). All code is original.
- Benchmark: BIRD Mini-Dev, 2026 update (Li et al., NeurIPS 2023), CC BY-SA 4.0.
