# COL868 Project — Multi-Hop Retrieval Evaluation

This project evaluates **retrieval models on the MultiHop-RAG benchmark**, with a focus on:

* Comparing **baseline retrievers** (BM25, ANCE, SPLADE)
* Evaluating **ColBERTv2**
* Studying the impact of **approximate vs exact retrieval**

---

## 📌 Overview

We implement and compare the following retrieval systems:

### 🔹 Baselines

| Model  | Type             |
| ------ | ---------------- |
| BM25   | Sparse lexical   |
| ANCE   | Dense bi-encoder |
| SPLADE | Learned sparse   |

### 🔹 ColBERTv2 Pipelines

1. **ColBERTv2 (ANN)** – default approximate retrieval
2. **ColBERTv2 (Large ANN)** – near-exhaustive search
3. **Exact MaxSim Retrieval** – no approximation

---

## 📊 Evaluation Metrics

All models are evaluated using:

### Standard IR Metrics

* MRR@10, MAP@10, NDCG@10
* Hits@4, Hits@10
* Recall@50, Recall@1000

### Multi-Hop Metrics

* Chain Recall@{10,50,1000}
* Partial Recall@{10,50}
* Success@5

### Efficiency Metrics

* Indexing time
* Index size
* Query latency

### Failure Analysis

* By query type (comparison / inference / temporal)
* By hop count (2-hop / 3-hop / 4-hop)
* Missing hop distribution
* Rank and score analysis

---

## ⚙️ Setup Instructions

### 1. Create environment

```bash
python3 -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

---

### 2. Install dependencies

```bash
pip install torch transformers sentence-transformers pandas numpy tqdm
pip install faiss-cpu rank-bm25 scipy colbert-ai huggingface_hub
```

AND run:

```bash
bash setup.sh
```

---

### 3. Download Dataset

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

## 📂 Project Structure

```
# Baselines
bm25_evaluation.py
run_evaluation.py              # ANCE
splade_evaluation.py

# ColBERTv2
build_index.py
eval.py                        # default ANN
colbertv2_large_ann.py
exact_colbert.py

# Utilities
retrieval_evaluate.py
setup.sh
run_all.sh
```

---

# 🚀 Running the Experiments

---

## 🔹 PART 1: Baseline Models

### BM25

```bash
python3 bm25_evaluation.py
```

Output:

```
output/results_bm25.json
output/bm25_retrieval_test.json
```

---

### ANCE (Dense Retrieval)

```bash
# GPU (recommended)
python3 run_evaluation.py --model rocket --device cuda

# CPU
python3 run_evaluation.py --model rocket --device cpu
```

---

### SPLADE

```bash
# GPU
python3 splade_evaluation.py --device cuda --batch_size 32

# CPU
python3 splade_evaluation.py --device cpu --batch_size 8
```

---

## 🔹 PART 2: ColBERTv2

---

### Step 1: Build Index

```bash
python build_index.py
```

This will:

* chunk corpus into passages
* build ColBERTv2 index
* save:

  * `collection.tsv`
  * `pid_to_doc.json`
  * `index_metrics.json`

---

### Step 2: Default ColBERT (ANN)

```bash
python eval.py
```

Output:

```
colbert_results.json
```

---

### Step 3: Large ANN (near-exhaustive)

```bash
python colbertv2_large_ann.py
```

Output:

```
colbert_large_results.json
```

---

### Step 4: Exact MaxSim (No ANN)

```bash
python exact_colbert.py
```

⚠️ **Warning:**

* Very slow (20–60 minutes)
* CPU-intensive
* Requires ~8–16 GB RAM

Output:

```
colbert_exact_results.json
```

---

## 📊 Evaluating Retrieval Outputs

Use the official script:

```bash
python3 retrieval_evaluate.py --file output/bm25_retrieval_test.json
python3 retrieval_evaluate.py --file output/rocket_retrieval_test.json
python3 retrieval_evaluate.py --file output/splade_retrieval_test.json
```

---

## 📈 Expected Baseline Results

| Model  | Hits@10 | Hits@4 | MAP@10 | MRR@10 |
| ------ | ------- | ------ | ------ | ------ |
| BM25   | 0.7725  | 0.6035 | 0.2788 | 0.4800 |
| ANCE   | 0.6905  | 0.4785 | 0.1790 | 0.3522 |
| SPLADE | 0.9073  | 0.7410 | 0.3235 | 0.5576 |

---

## 📄 Output Format

FOr baselines, each script generates:

### `results_<model>.json`

Contains:

* IR metrics
* multi-hop metrics
* efficiency metrics
* failure analysis

### `<model>_retrieval_test.json`

Top-1000 retrieved passages per query.

For Part 2, three output json files - colbert_results, colbert_exact_results, colbert_large_results - are generated.

---

## ⚠️ Important Notes

### 1. Dataset

* Loaded from HuggingFace: `yixuantt/MultiHopRAG`
* Requires internet

---

### 2. Exact Retrieval

* Very slow (brute-force MaxSim)
* Recommended only for experimentation

---

### 3. Reproducibility

Results are deterministic given:

* same dataset
* same ColBERT checkpoint

---

## 💻 Hardware Requirements

| Model        | RAM   | GPU         | Time        |
| ------------ | ----- | ----------- | ----------- |
| BM25         | 4 GB  | No          | ~2 min      |
| ANCE         | 8 GB  | Optional    | ~10 min GPU |
| SPLADE       | 8 GB  | Optional    | ~12 min GPU |
| ColBERT ANN  | 8 GB  | Optional    | ~10 min     |
| Exact MaxSim | 16 GB | Recommended | ~30–60 min  |

---

## 🧠 Key Insights

* ColBERTv2 ANN achieves near-optimal performance
* Exact retrieval yields only marginal gains
* Multi-hop retrieval remains challenging due to reasoning limitations

---
