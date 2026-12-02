# memo-rag-lab

A benchmark that compares a production-grade Hybrid RAG pipeline with MeMo ("Memory as a Model",
arXiv:2605.15156) on real SEC 10-K filings, measuring accuracy, hallucination, cost, latency and
update agility.

Work in progress. Findings, the list of deviations from the paper, limitations and full
reproduction steps land here in Phase 5.

## Setup (Windows 11, NVIDIA GPU)

```powershell
uv self update
uv python install 3.12
uv sync
copy .env.example .env   # then add ANTHROPIC_API_KEY, or use `ant auth login`

uv run python scripts/smoke_gpu.py
uv run python scripts/smoke_api.py
```

Without uv: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132`
(the CUDA build of PyTorch is not on PyPI for Windows).
