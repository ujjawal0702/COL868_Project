# COL868 Project — Evaluating ColBERTv2 for Multi-Hop Retrieval

**Course:** COL868 — Special Topics in Database Systems, IIT Delhi  
**Topic:** Benchmarking multi-hop retrieval models on the MultiHop-RAG dataset

---

## Project Overview

This project evaluates the multi-hop retrieval capabilities of four models:

| Model | Type | Location |
|-------|------|----------|
| BM25 | Sparse Lexical | `baselines/` |
| ANCE | Dense Bi-Encoder | `baselines/` |
| SPLADE | Learned Sparse | `baselines/` |
| ColBERTv2 | Late Interaction | Root / partner's code |

The benchmark is **MultiHop-RAG** — a dataset of 2,255 queries over 609 news articles, where each query requires retrieving 2–4 pieces of evidence to be answered.

---

## Repository Structure

```
COL868_Project/
├── baselines/               ← BM25, ANCE, SPLADE evaluation code (this project)
│   ├── bm25_evaluation.py
│   ├── run_evaluation.py    (ANCE)
│   ├── splade_evaluation.py
│   ├── retrieval_evaluate.py
│   ├── setup.sh
│   ├── run_all.sh
│   └── README.md            ← Setup and run instructions for baselines
├── report.tex               ← Full project report (LaTeX)
├── MultiHop-RAG.pdf         ← MultiHop-RAG paper (reference)
└── colbert.pdf              ← ColBERTv2 paper (reference)
```

---

## Quick Start (Baselines)

See **[baselines/README.md](baselines/README.md)** for full setup and run instructions.

```bash
cd baselines
python3 -m venv venv
source venv/bin/activate
pip install torch transformers sentence-transformers faiss-cpu rank-bm25 scipy huggingface-hub numpy tqdm

# Download dataset
python3 -c "
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs('data', exist_ok=True)
for f in ['corpus.json', 'MultiHopRAG.json']:
    p = hf_hub_download(repo_id='yixuantt/MultiHopRAG', filename=f, repo_type='dataset')
    shutil.copy(p, f'data/{f}')
"

# Run all baselines
bash run_all.sh
```

---

## Summary Results

| Model | MRR@10 | Hits@10 | Chain Recall@10 | Latency (ms) |
|-------|--------|---------|-----------------|--------------|
| BM25 | 0.4800 | 0.7725 | 0.1637 | 3.93 |
| ANCE | 0.3522 | 0.6905 | 0.1016 | 11.03 |
| SPLADE | 0.5576 | 0.9073 | 0.2435 | 6.24 |
| ColBERTv2 (ANN) | 0.6740 | 0.9450 | 0.3233 | 140.2 |

---

## Dataset

**MultiHop-RAG** — automatically downloaded from HuggingFace:
- `yixuantt/MultiHopRAG` (corpus.json + MultiHopRAG.json)
- 609 news articles, 2,255 test queries
- Query types: comparison, inference, temporal
- Hop counts: 2-hop (1,079), 3-hop (778), 4-hop (398)

---

## Report

The full report (`report.tex`) covers:
- Methodology for all four models
- Quantitative comparison across all metrics
- Multi-hop specific analysis (Chain Recall, Partial Recall)
- Efficiency comparison (latency, index size, indexing time)
- Detailed failure analysis (by query type, hop count, missing hop distribution)
- Analysis of ColBERTv2 ANN vs. Exhaustive MaxSim

Compile with:
```bash
pdflatex report.tex && pdflatex report.tex
```

---

## References

1. Tang & Yang, "MultiHop-RAG: Benchmarking RAG for Multi-Hop Queries," COLM 2024.
2. Santhanam et al., "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction," NAACL 2022.
