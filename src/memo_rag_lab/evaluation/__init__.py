"""Phase 4 evaluation: running the systems over the questions, judging, and statistics.

- ``systems``    System A (RAG), System B (MeMo) and the closed-book baseline behind one interface
- ``baselines``  the closed-book answerer (Sonnet with no corpus)
- ``runner``     sequential runs with warm models, resumable ``answers.jsonl``, run snapshots
- ``judge``      DeepEval metrics on a Claude judge through ``llm.py``, plus a per-fact judge
- ``numeric``    deterministic, scale-aware figure matching (a cross-check on the judge)
- ``stats``      bootstrap confidence intervals and score tables
"""
