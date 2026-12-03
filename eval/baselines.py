"""Closed-book baseline on its own: Sonnet with no corpus, over the eval questions.

    uv run python eval/baselines.py --dry-run
    uv run python eval/baselines.py

The same as ``eval/run_eval.py --systems closed_book``: the closed-book answerer lives in
``memo_rag_lab.evaluation.baselines`` and runs through the shared runner, so its answers land in
the same answers.jsonl format and are judged by eval/judge.py like the systems'. The optional
full-context baseline (the whole corpus in the 1M window) is not built yet.
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--systems"]
    sys.argv = [
        sys.argv[0].replace("baselines.py", "run_eval.py"),
        "--systems",
        "closed_book",
        *args,
    ]
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).with_name("run_eval.py")), run_name="__main__")
