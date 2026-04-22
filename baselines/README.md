# COL868 Project — Multi-Hop Retrieval Evaluation (Baselines)

This folder contains the evaluation code for three retrieval baselines run on the **MultiHop-RAG** benchmark:

| Model | Type | Script |
|-------|------|--------|
| BM25 | Sparse Lexical | `bm25_evaluation.py` |
| ANCE | Dense Bi-Encoder | `run_evaluation.py` |
| SPLADE | Learned Sparse | `splade_evaluation.py` |

---

## Setup

### 1. Create and activate a Python virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install torch transformers sentence-transformers faiss-cpu rank-bm25 scipy huggingface-hub numpy tqdm
```

Or use the setup script:

```bash
bash setup.sh
```

### 3. Download the MultiHop-RAG dataset

```bash
python3 - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil, os

os.makedirs("data", exist_ok=True)
for filename in ["corpus.json", "MultiHopRAG.json"]:
    path = hf_hub_download(
        repo_id="yixuantt/MultiHopRAG",
        filename=filename,
        repo_type="dataset"
    )
    shutil.copy(path, f"data/{filename}")
    print(f"Downloaded {filename}")
EOF
```

---

## Running the Evaluations

### BM25

```bash
python3 bm25_evaluation.py
```

- Runs in ~2 minutes on CPU.
- Output: `output/results_bm25.json`, `output/bm25_retrieval_test.json`

### ANCE (Dense Retrieval)

```bash
# On GPU (recommended)
python3 run_evaluation.py --model rocket --device cuda

# On CPU
python3 run_evaluation.py --model rocket --device cpu
```

- Output: `output/results_rocket.json`, `output/rocket_retrieval_test.json`

### SPLADE (Learned Sparse Retrieval)

```bash
# On GPU (recommended, requires >=4GB VRAM)
python3 splade_evaluation.py --device cuda --batch_size 32

# On CPU (slow, ~15 min)
python3 splade_evaluation.py --device cpu --batch_size 8
```

- Output: `output/results_splade.json`, `output/splade_retrieval_test.json`

---

## Verifying Results Against the Paper

Use the official evaluation script from the MultiHop-RAG authors:

```bash
python3 retrieval_evaluate.py --file output/bm25_retrieval_test.json
python3 retrieval_evaluate.py --file output/rocket_retrieval_test.json
python3 retrieval_evaluate.py --file output/splade_retrieval_test.json
```

### Expected Results (on MultiHop-RAG test set, 2255 queries)

| Model | Hits@10 | Hits@4 | MAP@10 | MRR@10 |
|-------|---------|--------|--------|--------|
| BM25 | 0.7725 | 0.6035 | 0.2788 | 0.4800 |
| ANCE | 0.6905 | 0.4785 | 0.1790 | 0.3522 |
| SPLADE | 0.9073 | 0.7410 | 0.3235 | 0.5576 |

These match the numbers reported in the MultiHop-RAG paper (Table 2).

---

## Output Format

Each evaluation script produces two files:

### `results_<model>.json`
Contains full metrics including:
- Standard IR: MRR@10, MAP@10, Hits@4, Hits@10, NDCG@10, Recall@50, Recall@1000
- Multi-hop metrics: Chain\_Recall@{10,50,1000}, Partial\_Recall@{10,50}, Success@5
- Efficiency: query latency (ms), index size (MB), indexing time (s)
- Failure analysis: by query type (comparison/inference/temporal), by hop count (2/3/4), missing hop distribution

### `<model>_retrieval_test.json`
Top-1000 retrieval results per query in the format expected by `retrieval_evaluate.py`.

---

## Hardware Requirements

| Model | Min RAM | GPU VRAM | Approx Time |
|-------|---------|----------|-------------|
| BM25 | 4 GB | Not needed | ~2 min |
| ANCE | 8 GB | 4 GB (optional) | ~10 min GPU / ~2h CPU |
| SPLADE | 8 GB | 4 GB (optional) | ~12 min GPU / ~1h CPU |

---

## File Descriptions

| File | Description |
|------|-------------|
| `bm25_evaluation.py` | BM25 indexing, retrieval, and full metric computation |
| `run_evaluation.py` | ANCE dense retrieval evaluation pipeline |
| `splade_evaluation.py` | SPLADE sparse neural retrieval evaluation pipeline |
| `retrieval_evaluate.py` | Official MultiHop-RAG evaluation script (from paper authors) |
| `setup.sh` | Automated dependency installation script |
| `run_all.sh` | Runs all three baselines sequentially |
